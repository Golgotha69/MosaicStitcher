"""Tile preparation, pairwise registration and global optimisation.

Conventions
-----------
* Every tile has a 3x3 transform T (tile pixel coords, full resolution -> mosaic frame).
* A pairwise Edge(i, j, M) stores M (3x3) mapping tile-j coords -> tile-i coords,
  so that T_j = T_i @ M.
* Registration runs on downscaled copies ("working scale" s, identical for all tiles
  of a folder) and results are expressed back in full-resolution pixels.
"""
import math
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .io_utils import luminance, read_image, to_uint8

THUMB_SIDE = 480


# --------------------------------------------------------------------------- tiles
@dataclass
class Tile:
    idx: int
    path: str
    name: str
    h: int
    w: int
    nch: int
    dtype: object
    gray: np.ndarray = None      # CLAHE-enhanced uint8 at working scale
    thumb: np.ndarray = None     # float32 raw intensities at thumb scale (HxW[xC])
    kp: np.ndarray = None        # (N,2) keypoints, full-res coords
    desc: np.ndarray = None      # (N,128) float32
    mean_lum: float = 0.0
    lum_pcts: np.ndarray = None   # luminance 0.5 / 50 / 99.5 percentiles
    chan_hi: np.ndarray = None    # per-channel 99.5 percentile

    @property
    def center(self):
        return np.array([(self.w - 1) / 2.0, (self.h - 1) / 2.0])


@dataclass
class Edge:
    i: int
    j: int
    M: np.ndarray                 # 3x3, j coords -> i coords (full res)
    P: np.ndarray                 # (k,2) points in tile i
    Q: np.ndarray                 # (k,2) corresponding points in tile j
    weight: float
    method: str = "features"
    ncc: float = 0.0
    inliers: int = 0


@dataclass
class Settings:
    model: str = "translation"    # or "rigid"
    work_px: int = 1400
    n_features: int = 4000
    ratio: float = 0.8
    min_inliers: int = 8
    ncc_min: float = 0.25
    threads: int = max(1, (os.cpu_count() or 2))


def common_scales(paths_shapes, work_px):
    maxdim = max(max(h, w) for h, w in paths_shapes)
    s = min(1.0, work_px / maxdim)
    st = min(1.0, THUMB_SIDE / maxdim)
    return s, st


def probe_shape(path):
    img = read_image(path)
    return img.shape[:2]


def prepare_tile(idx, path, s, st, settings):
    img = read_image(path)
    h, w = img.shape[:2]
    nch = 1 if img.ndim == 2 else img.shape[2]
    f = img.astype(np.float32)
    small = cv2.resize(f, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else f
    thumb = cv2.resize(f, (max(8, round(w * st)), max(8, round(h * st))), interpolation=cv2.INTER_AREA) if st < 1 else f.copy()
    lum = luminance(small)
    g8 = to_uint8(lum, 0.5, 99.8)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    g8 = clahe.apply(g8)

    sift = cv2.SIFT_create(nfeatures=settings.n_features, contrastThreshold=0.02)
    kps, desc = sift.detectAndCompute(g8, None)
    if desc is None or len(kps) == 0:
        kp = np.zeros((0, 2), np.float32)
        desc = np.zeros((0, 128), np.float32)
    else:
        kp = np.array([k.pt for k in kps], np.float32)
        kp = (kp + 0.5) / s - 0.5
        desc = desc.astype(np.float32)

    tl = luminance(thumb)
    t = Tile(idx=idx, path=path, name=os.path.basename(path), h=h, w=w, nch=nch, dtype=img.dtype,
             gray=g8, thumb=thumb, kp=kp, desc=desc)
    t.mean_lum = float(tl.mean())
    t.lum_pcts = np.percentile(tl, [0.5, 50, 99.5])
    if thumb.ndim == 3:
        t.chan_hi = np.percentile(thumb.reshape(-1, thumb.shape[2]), 99.5, axis=0)
    else:
        t.chan_hi = np.array([np.percentile(thumb, 99.5)])
    return t


class HighpassCache:
    """Band-passed working-scale images (computed on demand, LRU)."""

    def __init__(self, tiles, size=64):
        self.tiles = tiles
        self.cache = OrderedDict()
        self.size = size
        self.lock = threading.Lock()

    def get(self, k):
        with self.lock:
            if k in self.cache:
                self.cache.move_to_end(k)
                return self.cache[k]
        g = self.tiles[k].gray.astype(np.float32)
        hp = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 10.0)
        with self.lock:
            self.cache[k] = hp
            while len(self.cache) > self.size:
                self.cache.popitem(last=False)
        return hp


# ------------------------------------------------------------------ small helpers
def mat_t(dx, dy):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float)


def to3(M2):
    M = np.eye(3)
    M[:2] = M2
    return M


def apply(M, pts):
    return pts @ M[:2, :2].T + M[:2, 2]


def tile_corners(t):
    return np.array([[0, 0], [t.w, 0], [t.w, t.h], [0, t.h]], float) - 0.5


def small_matrix(M, s):
    """Full-res j->i transform expressed in working-scale pixel coordinates."""
    S = np.diag([s, s, 1.0])
    return S @ M @ np.linalg.inv(S)


def ncc_masked(a, b, mask):
    n = int(mask.sum())
    if n < 64:
        return -1.0, n
    av = a[mask]
    bv = b[mask]
    av = av - av.mean()
    bv = bv - bv.mean()
    den = math.sqrt(float((av * av).sum()) * float((bv * bv).sum()))
    if den <= 1e-9:
        return -1.0, n
    return float((av * bv).sum() / den), n


def overlap_ncc(hp_i, hp_j, M_small):
    """NCC of the overlap when tile j is placed by M_small (j->i, working scale)."""
    hi, wi = hp_i.shape
    hj, wj = hp_j.shape
    A = M_small[:2]
    warped = cv2.warpAffine(hp_j, A, (wi, hi), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    m = cv2.warpAffine(np.ones((hj, wj), np.uint8), A, (wi, hi), flags=cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT)
    m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
    c, n = ncc_masked(hp_i, warped, m)
    frac = n / float(min(hi * wi, hj * wj))
    return c, frac


def ncc_translation(a, b, dx, dy, min_px=200):
    """NCC between a and b when b's origin sits at integer (dx,dy) in a's frame."""
    ha, wa = a.shape
    hb, wb = b.shape
    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(wa, dx + wb), min(ha, dy + hb)
    if x1 - x0 < 4 or y1 - y0 < 4 or (x1 - x0) * (y1 - y0) < min_px:
        return -1.0, 0
    av = a[y0:y1, x0:x1].ravel()
    bv = b[y0 - dy:y1 - dy, x0 - dx:x1 - dx].ravel()
    av = av - av.mean()
    bv = bv - bv.mean()
    den = math.sqrt(float(av @ av) * float(bv @ bv))
    if den <= 1e-9:
        return -1.0, 0
    return float(av @ bv) / den, av.size


# -------------------------------------------------------------- feature matching
def knn_matches(ti, tj, ratio):
    if len(ti.desc) < 4 or len(tj.desc) < 4:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    raw = flann.knnMatch(ti.desc, tj.desc, k=2)
    qi, ti_ = [], []
    for m in raw:
        if len(m) == 2 and m[0].distance < ratio * m[1].distance:
            qi.append(m[0].queryIdx)
            ti_.append(m[0].trainIdx)
    if not qi:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    return ti.kp[qi], tj.kp[ti_]


def vote_translation(P, Q, tol, prior=None, radius=None):
    """Robust translation (origin of j in i's frame) by consensus voting."""
    d = P - Q
    if prior is not None:
        keep = np.linalg.norm(d - prior, axis=1) < radius
        d, P, Q = d[keep], P[keep], Q[keep]
    if len(d) < 3:
        return None, 0, None
    if len(d) > 600:
        cand = d[np.random.default_rng(0).choice(len(d), 600, replace=False)]
    else:
        cand = d
    dist = np.linalg.norm(cand[:, None, :] - d[None, :, :], axis=2)
    counts = (dist < tol).sum(1)
    best = cand[np.argmax(counts)]
    inl = np.linalg.norm(d - best, axis=1) < tol
    for _ in range(3):
        best = np.median(d[inl], axis=0)
        inl = np.linalg.norm(d - best, axis=1) < tol
    return best, int(inl.sum()), inl


def estimate_pair(ti, tj, P, Q, settings, s, hp, prior=None, radius=None, relaxed=False):
    """Estimate j->i transform from putative matches. Returns Edge or None."""
    tol = max(2.0, 2.5 / s)
    min_inl = 5 if relaxed else settings.min_inliers
    if len(P) < min_inl:
        return None
    if settings.model == "rigid":
        if prior is not None:
            keep = np.linalg.norm((P - Q) - prior, axis=1) < radius
            P, Q = P[keep], Q[keep]
            if len(P) < min_inl:
                return None
        M2, inl = cv2.estimateAffinePartial2D(Q.astype(np.float32), P.astype(np.float32), method=cv2.RANSAC,
                                              ransacReprojThreshold=tol, maxIters=4000, confidence=0.999)
        if M2 is None:
            return None
        inl = inl.ravel().astype(bool)
        sc = math.sqrt(abs(np.linalg.det(M2[:, :2])))
        if not (0.93 < sc < 1.07):
            return None
        # remove scale -> pure rigid
        M2[:, :2] /= sc
        M = to3(M2)
        n_inl = int(inl.sum())
    else:
        d, n_inl, inl = vote_translation(P, Q, tol, prior, radius)
        if d is None:
            return None
        if prior is not None:
            keep = np.linalg.norm((P - Q) - prior, axis=1) < radius
            P, Q = P[keep], Q[keep]
        M = mat_t(d[0], d[1])
    if n_inl < min_inl:
        return None
    Pi, Qi = P[inl], Q[inl]
    c, frac = overlap_ncc(hp.get(ti.idx), hp.get(tj.idx), small_matrix(M, s))
    if frac < 0.004:
        return None
    ncc_thr = 0.15 if relaxed else settings.ncc_min
    strong = n_inl >= (15 if relaxed else 30)
    if c < ncc_thr and not strong:
        return None
    if c < 0.0:
        return None
    if len(Pi) > 40:
        sel = np.linspace(0, len(Pi) - 1, 40).astype(int)
        Pi, Qi = Pi[sel], Qi[sel]
    return Edge(ti.idx, tj.idx, M, Pi.astype(float), Qi.astype(float),
                weight=float(min(n_inl, 200)) * max(c, 0.2), method="features", ncc=c, inliers=n_inl)


def register_pair_features(ti, tj, settings, s, hp):
    P, Q = knn_matches(ti, tj, settings.ratio)
    return estimate_pair(ti, tj, P, Q, settings, s, hp)


def synth_points(ti, tj, M):
    """Pseudo-correspondences over the overlap (for edges without keypoints)."""
    gx, gy = np.meshgrid(np.linspace(0, tj.w - 1, 5), np.linspace(0, tj.h - 1, 5))
    Q = np.stack([gx.ravel(), gy.ravel()], 1)
    P = apply(M, Q)
    inside = (P[:, 0] >= 0) & (P[:, 0] < ti.w) & (P[:, 1] >= 0) & (P[:, 1] < ti.h)
    if inside.sum() >= 3:
        P, Q = P[inside], Q[inside]
    return P, Q


# --------------------------------------------------------- phase-correlation pass
def phase_candidates(hp_i, hp_j, npeaks=6):
    H = max(hp_i.shape[0], hp_j.shape[0])
    W = max(hp_i.shape[1], hp_j.shape[1])
    a = np.zeros((H, W), np.float32)
    b = np.zeros((H, W), np.float32)
    a[:hp_i.shape[0], :hp_i.shape[1]] = hp_i
    b[:hp_j.shape[0], :hp_j.shape[1]] = hp_j
    Fa = np.fft.rfft2(a)
    Fb = np.fft.rfft2(b)
    R = Fa * np.conj(Fb)
    R /= np.abs(R) + 1e-6
    r = np.fft.irfft2(R, s=(H, W)).astype(np.float32)
    r = cv2.GaussianBlur(r, (0, 0), 1.0)
    out = []
    rr = r.copy()
    for _ in range(npeaks):
        py, px = np.unravel_index(np.argmax(rr), rr.shape)
        out.append((py, px))
        y0, y1 = max(0, py - 6), min(H, py + 7)
        x0, x1 = max(0, px - 6), min(W, px + 7)
        rr[y0:y1, x0:x1] = -1e9
    cands = []
    for py, px in out:
        for dy in (py, py - H):
            for dx in (px, px - W):
                cands.append((int(dx), int(dy)))
    return cands


def register_pair_phase(ti, tj, s, hp, min_ncc=0.3, min_frac=0.03):
    a, b = hp.get(ti.idx), hp.get(tj.idx)
    best = None
    for dx, dy in phase_candidates(a, b):
        c, n = ncc_translation(a, b, dx, dy)
        frac = n / float(min(a.size, b.size))
        if frac < min_frac:
            continue
        if best is None or c > best[0]:
            best = (c, dx, dy)
    if best is None or best[0] < min_ncc:
        return None
    c, dx, dy = best
    dx, dy = refine_subpixel(a, b, dx, dy)
    M = mat_t(dx / s, dy / s)
    P, Q = synth_points(ti, tj, M)
    return Edge(ti.idx, tj.idx, M, P, Q, weight=25.0 * c, method="phase", ncc=c, inliers=0)


def refine_subpixel(a, b, dx, dy):
    """Parabolic sub-pixel refinement of an integer NCC optimum."""
    vals = {}
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            vals[(ox, oy)] = ncc_translation(a, b, dx + ox, dy + oy)[0]

    def para(m, c0, p):
        den = m - 2 * c0 + p
        return 0.0 if abs(den) < 1e-9 else float(np.clip(0.5 * (m - p) / den, -0.5, 0.5))

    sx = para(vals[(-1, 0)], vals[(0, 0)], vals[(1, 0)])
    sy = para(vals[(0, -1)], vals[(0, 0)], vals[(0, 1)])
    return dx + sx, dy + sy


def guided_ncc_search(ti, tj, s, hp, d_pred_full, radius_full, min_ncc=0.2):
    """Brute-force NCC search around a (user supplied) predicted offset; coarse-to-fine."""
    a, b = hp.get(ti.idx), hp.get(tj.idx)
    f = 4
    a4 = cv2.resize(a, (a.shape[1] // f, a.shape[0] // f), interpolation=cv2.INTER_AREA)
    b4 = cv2.resize(b, (b.shape[1] // f, b.shape[0] // f), interpolation=cv2.INTER_AREA)
    pdx, pdy = d_pred_full * s / f
    R = int(math.ceil(radius_full * s / f))
    best = (-2, 0, 0)
    for dy in range(int(pdy) - R, int(pdy) + R + 1):
        for dx in range(int(pdx) - R, int(pdx) + R + 1):
            c, n = ncc_translation(a4, b4, dx, dy, min_px=60)
            if c > best[0]:
                best = (c, dx, dy)
    if best[0] < min_ncc - 0.05:
        return None
    _, cx, cy = best
    best = (-2, 0, 0)
    for dy in range(cy * f - f - 2, cy * f + f + 3):
        for dx in range(cx * f - f - 2, cx * f + f + 3):
            c, n = ncc_translation(a, b, dx, dy, min_px=400)
            if c > best[0]:
                best = (c, dx, dy)
    if best[0] < min_ncc:
        return None
    c, dx, dy = best
    dx, dy = refine_subpixel(a, b, dx, dy)
    M = mat_t(dx / s, dy / s)
    P, Q = synth_points(ti, tj, M)
    return Edge(ti.idx, tj.idx, M, P, Q, weight=20.0 * c, method="guided", ncc=c)


# ----------------------------------------------------------------- graph helpers
def components(n, edges, active=None):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in edges:
        a, b = find(e.i), find(e.j)
        if a != b:
            parent[a] = b
    groups = {}
    for k in range(n):
        if active is not None and k not in active:
            continue
        groups.setdefault(find(k), []).append(k)
    comps = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    return comps


def spanning_init(comp, edges, ref):
    """Initial transforms by maximum spanning tree from the reference tile."""
    comp_set = set(comp)
    adj = {k: [] for k in comp}
    for e in edges:
        if e.i in comp_set and e.j in comp_set:
            adj[e.i].append((e.weight, e.j, e.M))
            adj[e.j].append((e.weight, e.i, np.linalg.inv(e.M)))
    T = {ref: np.eye(3)}
    import heapq
    heap = [(-w, ref, k, M) for (w, k, M) in adj[ref]]
    heapq.heapify(heap)
    counter = 0
    while heap and len(T) < len(comp):
        w, a, b, M = heapq.heappop(heap)
        if b in T:
            continue
        T[b] = T[a] @ M
        for (w2, c, M2) in adj[b]:
            if c not in T:
                counter += 1
                heapq.heappush(heap, (-w2, b, c, M2))
    return T


def _params_from_T(T, t, model):
    if model == "rigid":
        th = math.atan2(T[1, 0], T[0, 0])
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        c = t.center
        tr = T[:2, 2] + R @ c - c
        return [th, tr[0], tr[1]]
    return [T[0, 2], T[1, 2]]


def _T_from_params(p, t, model):
    if model == "rigid":
        th, tx, ty = p
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        c = t.center
        T = np.eye(3)
        T[:2, :2] = R
        T[:2, 2] = -R @ c + c + np.array([tx, ty])
        return T
    return mat_t(p[0], p[1])


def solve_component(comp, edges, tiles, model, s, log=None):
    """Global least-squares with iterative outlier-edge rejection.

    Returns (T dict, kept edges)."""
    comp_set = set(comp)
    E = [e for e in edges if e.i in comp_set and e.j in comp_set]
    if len(comp) == 1:
        return {comp[0]: np.eye(3)}, E
    thr = max(3.0, 3.0 / s)
    while True:
        # reference: tile with highest total edge weight
        wsum = {k: 0.0 for k in comp}
        for e in E:
            wsum[e.i] += e.weight
            wsum[e.j] += e.weight
        sub = components(len(tiles), E, active=comp_set)
        if len(sub) > 1:
            # pruning split the component: solve the largest part, caller re-handles others
            comp = sub[0]
            comp_set = set(comp)
            E = [e for e in E if e.i in comp_set and e.j in comp_set]
            if len(comp) == 1:
                return {comp[0]: np.eye(3)}, E
            continue
        ref = max(comp, key=lambda k: wsum[k])
        T0 = spanning_init(comp, E, ref)
        T, resid = _optimize(comp, E, tiles, model, ref, T0)
        worst = int(np.argmax(resid)) if len(resid) else -1
        if worst < 0 or resid[worst] <= thr:
            return T, E
        bad = [k for k, r in enumerate(resid) if r > 6 * thr]
        if not bad:
            bad = [worst]
        if log:
            for k in bad:
                e = E[k]
                log(f"    rejected inconsistent match {tiles[e.i].name} <-> {tiles[e.j].name} "
                    f"(error {resid[k]:.1f}px)")
        E = [e for k, e in enumerate(E) if k not in set(bad)]


def _optimize(comp, E, tiles, model, ref, T0):
    npar = 3 if model == "rigid" else 2
    free = [k for k in comp if k != ref]
    row = {k: n for n, k in enumerate(free)}
    x0 = np.array([_params_from_T(T0[k], tiles[k], model) for k in free], float).ravel()

    Ii, Jj, Pp, Qq, Ww, Eid = [], [], [], [], [], []
    for n, e in enumerate(E):
        k = len(e.P)
        Ii += [e.i] * k
        Jj += [e.j] * k
        Pp.append(e.P)
        Qq.append(e.Q)
        Ww += [math.sqrt(e.weight / k)] * k
        Eid += [n] * k
    Ii = np.array(Ii)
    Jj = np.array(Jj)
    Pp = np.vstack(Pp)
    Qq = np.vstack(Qq)
    Ww = np.array(Ww)
    Eid = np.array(Eid)
    ri = np.array([row.get(k, -1) for k in Ii])
    rj = np.array([row.get(k, -1) for k in Jj])
    centers = np.array([tiles[k].center for k in range(len(tiles))])

    def transform(params, r, k_idx, pts):
        full = np.vstack([params.reshape(-1, npar), np.zeros((1, npar))])
        p = full[r]  # r == -1 -> zero row (reference)
        if model == "rigid":
            c = centers[k_idx]
            th = p[:, 0]
            cs, sn = np.cos(th), np.sin(th)
            v = pts - c
            x = cs * v[:, 0] - sn * v[:, 1] + c[:, 0] + p[:, 1]
            y = sn * v[:, 0] + cs * v[:, 1] + c[:, 1] + p[:, 2]
            return np.stack([x, y], 1)
        return pts + p

    def fun(params):
        Xi = transform(params, ri, Ii, Pp)
        Xj = transform(params, rj, Jj, Qq)
        return ((Xi - Xj) * Ww[:, None]).ravel()

    m = len(Ii)
    if len(x0) == 0:
        return {ref: np.eye(3)}, np.zeros(len(E))
    J = lil_matrix((2 * m, len(x0)), dtype=np.int8)
    for q in range(m):
        for r in (ri[q], rj[q]):
            if r >= 0:
                J[2 * q:2 * q + 2, r * npar:(r + 1) * npar] = 1
    res = least_squares(fun, x0, jac_sparsity=J, loss="soft_l1", f_scale=3.0, method="trf",
                        x_scale="jac", max_nfev=200)
    params = res.x
    T = {ref: np.eye(3)}
    for k in free:
        T[k] = _T_from_params(params[row[k] * npar:(row[k] + 1) * npar], tiles[k], model)
    Xi = transform(params, ri, Ii, Pp)
    Xj = transform(params, rj, Jj, Qq)
    err = np.linalg.norm(Xi - Xj, axis=1)
    resid = np.zeros(len(E))
    for n in range(len(E)):
        resid[n] = math.sqrt(np.mean(err[Eid == n] ** 2))
    return T, resid


# ------------------------------------------------------------------- high level
def all_pairs_features(tiles, settings, s, hp, progress=None, stop=None):
    n = len(tiles)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    edges = []
    done = [0]

    def work(pair):
        if stop is not None and stop():
            return None
        i, j = pair
        return register_pair_features(tiles[i], tiles[j], settings, s, hp)

    with ThreadPoolExecutor(settings.threads) as ex:
        for e in ex.map(work, pairs):
            done[0] += 1
            if e is not None:
                edges.append(e)
            if progress and done[0] % 10 == 0:
                progress(done[0] / max(1, len(pairs)))
    return edges


def tile_bbox(T, t):
    c = apply(T, tile_corners(t))
    return c.min(0), c.max(0)


def boxes_overlap(b1, b2, margin=0.0):
    return not (b1[1][0] + margin < b2[0][0] or b2[1][0] + margin < b1[0][0] or
                b1[1][1] + margin < b2[0][1] or b2[1][1] + margin < b1[0][1])
