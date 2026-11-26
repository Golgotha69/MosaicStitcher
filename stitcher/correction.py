"""Vignetting (flat-field) estimation, exposure gain compensation, background choice."""
import cv2
import numpy as np

from .io_utils import luminance
from .registration import apply, boxes_overlap, tile_bbox


def _poly_terms(x, y, deg):
    return np.stack([x ** a * y ** b for a in range(deg + 1) for b in range(deg + 1 - a)], -1)


def estimate_flatfield(tiles, deg=4, grid=64):
    """Smooth multiplicative shading profile common to all tiles (per channel).

    Uses the median of mean-normalised tiles, fitted with a low-order 2-D polynomial so
    that specimen structure does not leak into the correction. Returns an array
    (grid_h, grid_w, C) normalised to mean 1, or None if shading is negligible."""
    shapes = {t.thumb.shape for t in tiles}
    if len(shapes) != 1 or len(tiles) < 5:
        return None
    th = tiles[0].thumb
    h, w = th.shape[:2]
    gw = grid
    gh = max(8, int(round(grid * h / w)))
    stack = []
    for t in tiles:
        a = cv2.resize(t.thumb, (gw, gh), interpolation=cv2.INTER_AREA)
        if a.ndim == 2:
            a = a[..., None]
        m = a.reshape(-1, a.shape[2]).mean(0)
        if np.any(m <= 1e-6):
            continue
        stack.append(a / m)
    if len(stack) < 5:
        return None
    med = np.median(np.stack(stack), axis=0)  # gh, gw, C
    yy, xx = np.mgrid[0:gh, 0:gw]
    x = (xx.ravel() / (gw - 1)) * 2 - 1
    y = (yy.ravel() / (gh - 1)) * 2 - 1
    A = _poly_terms(x, y, deg)
    flat = np.zeros_like(med)
    for c in range(med.shape[2]):
        v = med[..., c].ravel()
        keep = np.ones_like(v, bool)
        for _ in range(3):
            coef, *_ = np.linalg.lstsq(A[keep], v[keep], rcond=None)
            fit = A @ coef
            r = v - fit
            mad = np.median(np.abs(r[keep])) + 1e-9
            keep = np.abs(r) < 3.0 * 1.4826 * mad
        flat[..., c] = fit.reshape(gh, gw)
    flat = np.clip(flat, 1e-3, None)
    flat /= flat.reshape(-1, flat.shape[2]).mean(0)
    flat = np.clip(flat, 0.25, 4.0)
    span = flat.max() / flat.min()
    if span < 1.03:
        return None
    return flat.astype(np.float32)


def flat_for_shape(flat, h, w, nch):
    if flat is None:
        return None
    f = cv2.resize(flat, (w, h), interpolation=cv2.INTER_CUBIC)
    if f.ndim == 2:
        f = f[..., None]
    if nch == 1:
        f = f[..., :1].mean(-1) if f.shape[-1] > 1 else f[..., 0]
    return f.astype(np.float32)


def corrected_thumb(t, flat):
    th = t.thumb
    if flat is None:
        return th
    f = flat_for_shape(flat, th.shape[0], th.shape[1], t.nch)
    return th / f


def gain_compensation(tiles, T, st, flat, sigma_n=0.05, sigma_g=0.1):
    """Per-tile exposure gains from overlap intensity statistics (luminance)."""
    idx = list(T.keys())
    n = len(idx)
    if n < 2:
        return {k: 1.0 for k in idx}
    pos = {k: q for q, k in enumerate(idx)}
    lum = {k: luminance(corrected_thumb(tiles[k], flat)) for k in idx}
    gmean = np.mean([lum[k].mean() for k in idx]) + 1e-9
    boxes = {k: tile_bbox(T[k], tiles[k]) for k in idx}
    S = np.diag([st, st, 1.0])
    Sinv = np.linalg.inv(S)
    A = np.zeros((n, n))
    b = np.zeros(n)
    alpha = 1.0 / sigma_n ** 2
    beta = 1.0 / sigma_g ** 2
    pairs = 0
    for a in range(n):
        for c in range(a + 1, n):
            i, j = idx[a], idx[c]
            if not boxes_overlap(boxes[i], boxes[j]):
                continue
            M = S @ np.linalg.inv(T[i]) @ T[j] @ Sinv  # j -> i in thumb coords
            li, lj = lum[i], lum[j]
            hi, wi = li.shape
            wj_img = cv2.warpAffine(lj, M[:2], (wi, hi), flags=cv2.INTER_LINEAR)
            mask = cv2.warpAffine(np.ones(lj.shape, np.uint8), M[:2], (wi, hi), flags=cv2.INTER_NEAREST)
            mask = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
            N = int(mask.sum())
            if N < 50:
                continue
            Iij = li[mask].mean() / gmean
            Iji = wj_img[mask].mean() / gmean
            N = N / float(li.size)  # normalise counts
            for (p, q, Ipq, Iqp) in ((a, c, Iij, Iji), (c, a, Iji, Iij)):
                A[p, p] += N * (Ipq * Ipq * alpha + beta)
                A[p, q] -= N * alpha * Ipq * Iqp
                b[p] += N * beta
            pairs += 1
    if pairs == 0:
        return {k: 1.0 for k in idx}
    for p in range(n):
        if A[p, p] == 0:
            A[p, p] = 1.0
            b[p] = 1.0
    g = np.linalg.solve(A, b)
    g = np.clip(g, 0.5, 2.0)
    g /= np.median(g)
    return {k: float(g[pos[k]]) for k in idx}


def auto_background(tiles, dtype_maxval):
    """Brightfield (bright background, dark objects) -> slide colour; fluorescence -> black."""
    p = np.median(np.stack([t.lum_pcts for t in tiles]), axis=0)
    lo, med, hi = p
    bright = (hi - med) < (med - lo)
    if dtype_maxval == 255.0:
        bright = bright and med > 0.3 * 255.0
    if not bright:
        return 0.0
    return np.max(np.stack([t.chan_hi for t in tiles]), axis=0)
