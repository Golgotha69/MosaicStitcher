"""Strip-wise, memory-bounded mosaic rendering with feathered blending."""
import math
from collections import OrderedDict

import cv2
import numpy as np

from .correction import flat_for_shape
from .io_utils import dtype_max, read_image
from .registration import apply, tile_corners

MAX_PIXELS = 2_500_000_000


class TileLoader:
    def __init__(self, tiles, flat, gains, out_scale, nch, power, budget_bytes=1_500_000_000):
        self.nch = nch
        self.power = power
        self.wcache = {}
        self.tiles = tiles
        self.flat = flat
        self.gains = gains
        self.sc = out_scale
        self.cache = OrderedDict()
        self.bytes = 0
        self.budget = budget_bytes
        self.flat_cache = {}

    def get(self, k):
        if k in self.cache:
            self.cache.move_to_end(k)
            return self.cache[k]
        t = self.tiles[k]
        img = read_image(t.path).astype(np.float32)
        if self.flat is not None:
            key = (img.shape[0], img.shape[1], t.nch)
            if key not in self.flat_cache:
                self.flat_cache[key] = flat_for_shape(self.flat, img.shape[0], img.shape[1], t.nch)
            f = self.flat_cache[key]
            img /= f if img.ndim == f.ndim else f[..., None]
        g = self.gains.get(k, 1.0)
        if g != 1.0:
            img *= g
        if self.sc != 1.0:
            img = cv2.resize(img, (max(1, round(t.w * self.sc)), max(1, round(t.h * self.sc))),
                             interpolation=cv2.INTER_AREA)
        if img.ndim == 2:
            img = img[..., None]
        if img.shape[2] < self.nch:
            img = np.repeat(img[..., :1], self.nch, axis=2)
        key = (img.shape[0], img.shape[1])
        if key not in self.wcache:
            self.wcache[key] = feather_weight(img.shape[0], img.shape[1], self.power)
        wgt = self.wcache[key]
        img *= wgt[..., None]  # premultiplied
        item = (img, wgt)
        self.cache[k] = item
        self.bytes += img.nbytes
        while self.bytes > self.budget and len(self.cache) > 1:
            _, old = self.cache.popitem(last=False)
            self.bytes -= old[0].nbytes
        return item


def feather_weight(h, w, power):
    x = np.arange(w, dtype=np.float32)
    y = np.arange(h, dtype=np.float32)
    wx = np.minimum(x + 0.5, w - x - 0.5) / (w / 2.0)
    wy = np.minimum(y + 0.5, h - y - 0.5) / (h / 2.0)
    wgt = np.outer(wy, wx)
    return np.maximum(np.power(np.clip(wgt, 1e-4, 1.0), power), 1e-5).astype(np.float32)


def mosaic_geometry(tiles, T, out_scale):
    keys = list(T.keys())
    pts = np.vstack([apply(T[k], tile_corners(tiles[k])) for k in keys])
    mn = np.floor(pts.min(0))
    mx = np.ceil(pts.max(0))
    W = int(math.ceil((mx[0] - mn[0]) * out_scale))
    H = int(math.ceil((mx[1] - mn[1]) * out_scale))
    G = np.diag([out_scale, out_scale, 1.0]) @ np.array([[1, 0, -mn[0]], [0, 1, -mn[1]], [0, 0, 1.0]])
    return W, H, G


def render_mosaic(tiles, T, flat, gains, out_scale=1.0, blend_power=2.0, background=0.0,
                  strip=1024, progress=None, stop=None):
    keys = list(T.keys())
    W, H, G = mosaic_geometry(tiles, T, out_scale)
    nch = max(tiles[k].nch for k in keys)
    if W * H > MAX_PIXELS:
        raise MemoryError(f"Mosaic would be {W}x{H} px; lower the output scale.")
    dtype = tiles[keys[0]].dtype
    vmax = dtype_max(dtype)
    loader = TileLoader(tiles, flat, gains, out_scale, nch, blend_power)

    # tile -> output pixel transforms (tile image already resized by out_scale)
    A = {}
    bbox = {}
    U = np.diag([1.0 / out_scale, 1.0 / out_scale, 1.0])
    for k in keys:
        A[k] = G @ T[k] @ U
        t = tiles[k]
        tw, th = max(1, round(t.w * out_scale)), max(1, round(t.h * out_scale))
        c = apply(A[k], np.array([[0, 0], [tw, 0], [tw, th], [0, th]], float) - 0.5)
        bbox[k] = (c.min(0), c.max(0), tw, th)

    shape = (H, W, nch) if nch > 1 else (H, W)
    out = np.empty(shape, dtype=dtype)
    bg = np.broadcast_to(np.asarray(background, np.float32), (nch,)).astype(np.float32)
    order = sorted(keys, key=lambda k: bbox[k][0][1])
    for y0 in range(0, H, strip):
        if stop is not None and stop():
            raise InterruptedError
        y1 = min(H, y0 + strip)
        acc = np.zeros((y1 - y0, W, nch), np.float32)
        ws = np.zeros((y1 - y0, W), np.float32)
        for k in order:
            mn, mx, tw, th = bbox[k]
            if mx[1] < y0 - 1 or mn[1] > y1 + 1:
                continue
            bx0 = max(0, int(math.floor(mn[0])) - 1)
            bx1 = min(W, int(math.ceil(mx[0])) + 2)
            by0 = max(y0, int(math.floor(mn[1])) - 1)
            by1 = min(y1, int(math.ceil(mx[1])) + 2)
            if bx1 <= bx0 or by1 <= by0:
                continue
            pre, wgt = loader.get(k)
            M = A[k].copy()
            M[0, 2] -= bx0
            M[1, 2] -= by0
            size = (bx1 - bx0, by1 - by0)
            wp = cv2.warpAffine(pre, M[:2], size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            ww = cv2.warpAffine(wgt, M[:2], size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            if wp.ndim == 2:
                wp = wp[..., None]
            acc[by0 - y0:by1 - y0, bx0:bx1] += wp
            ws[by0 - y0:by1 - y0, bx0:bx1] += ww
        valid = ws > 1e-9
        res = np.empty_like(acc)
        res[:] = bg
        res[valid] = acc[valid] / ws[valid][:, None]
        if vmax is not None:
            np.clip(res, 0, vmax, out=res)
            res = np.rint(res)
        res = res.astype(dtype)
        out[y0:y1] = res if nch > 1 else res[..., 0]
        if progress:
            progress(y1 / H)
    return out
