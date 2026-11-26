"""Image reading / writing helpers (unicode-safe on Windows, 8/16-bit, TIFF/PNG/JPG)."""
import os

import cv2
import numpy as np
import tifffile

from .files import IMAGE_EXTS, OUTPUT_MARKERS, list_images, natural_key  # noqa: F401


def _normalize_layout(arr):
    """Return HxW or HxWxC (C in 1..3) array."""
    arr = np.asarray(arr)
    while arr.ndim > 3:  # e.g. (Z, C, H, W) -> first plane
        arr = arr[0]
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4):
            pass
        elif arr.shape[0] in (3, 4) and arr.shape[-1] > 4:
            arr = np.moveaxis(arr, 0, -1)
        elif arr.shape[0] in (1, 2) and arr.shape[-1] > 4:
            arr = arr[0]
        elif arr.shape[-1] in (1, 2):
            arr = arr[..., 0]
        else:
            arr = arr[0]
    if arr.ndim == 3:
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
    if arr.dtype == bool:
        arr = arr.astype(np.uint8) * 255
    elif arr.dtype not in (np.uint8, np.uint16, np.float32):
        if np.issubdtype(arr.dtype, np.integer):
            arr = np.clip(arr, 0, 65535).astype(np.uint16)
        else:
            arr = arr.astype(np.float32)
    return np.ascontiguousarray(arr)


def read_image(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        try:
            arr = tifffile.imread(path, key=0)
            return _normalize_layout(arr)
        except Exception:
            pass  # fall back to OpenCV (handles some odd TIFF variants)
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Cannot read image: {path}")
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return _normalize_layout(img)


def dtype_max(dtype):
    if dtype == np.uint8:
        return 255.0
    if dtype == np.uint16:
        return 65535.0
    return None


def luminance(img):
    img = img.astype(np.float32, copy=False)
    if img.ndim == 2:
        return img
    return img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114


def to_uint8(gray, lo_pct=0.5, hi_pct=99.8, lo=None, hi=None):
    g = gray.astype(np.float32, copy=False)
    if lo is None or hi is None:
        sample = g[:: max(1, g.shape[0] // 256), :: max(1, g.shape[1] // 256)]
        lo, hi = np.percentile(sample, [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1.0
    out = (g - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


def write_image(path, arr):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        photometric = "rgb" if arr.ndim == 3 else "minisblack"
        tifffile.imwrite(
            path,
            arr,
            photometric=photometric,
            compression="zlib",
            bigtiff=arr.nbytes > 3_900_000_000,
            tile=(512, 512) if min(arr.shape[:2]) >= 512 else None,
        )
        return
    out = arr
    if ext in (".jpg", ".jpeg") and out.dtype != np.uint8:
        out = to_uint8(out if out.ndim == 2 else out, 0.05, 99.95)
    if out.ndim == 3:
        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, out, params)
    if not ok:
        raise IOError(f"Cannot encode {path}")
    buf.tofile(path)


def make_preview(arr, max_side=2000):
    h, w = arr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(arr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else arr
    if small.dtype != np.uint8:
        if small.ndim == 3:
            lo, hi = np.percentile(small, [0.1, 99.9])
            small = np.clip((small.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1e-6), 0, 255).astype(np.uint8)
        else:
            small = to_uint8(small, 0.1, 99.9)
    return small
