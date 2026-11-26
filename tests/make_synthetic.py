"""Generate synthetic microscopy tile sets with ground-truth positions."""
import json
import os
import sys

import cv2
import numpy as np
import tifffile


def smooth_noise(rng, h, w, sigma):
    n = rng.standard_normal((h // 4 + 1, w // 4 + 1)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigma / 4)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    return (n - n.mean()) / (n.std() + 1e-9)


def he_tissue(rng, H, W):
    tissue = smooth_noise(rng, H, W, 400) > -0.9          # big empty holes in places
    fib = 0.5 * smooth_noise(rng, H, W, 6) + 0.5 * smooth_noise(rng, H, W, 25)
    img = np.zeros((H, W, 3), np.float32)
    eosin = np.array([235, 150, 190], np.float32)
    slide = np.array([246, 242, 245], np.float32)
    dens = np.clip(0.55 + 0.25 * fib, 0, 1)[..., None]
    img[:] = slide * (1 - dens) + eosin * dens
    nuc = np.zeros((H, W), np.float32)
    n_nuc = int(H * W / 900)
    xs = rng.integers(0, W, n_nuc)
    ys = rng.integers(0, H, n_nuc)
    cl = smooth_noise(rng, H, W, 80)
    for x, y in zip(xs, ys):
        if cl[y, x] < -0.2:
            continue
        a, b = rng.uniform(4, 11), rng.uniform(3, 7)
        cv2.ellipse(nuc, (int(x), int(y)), (int(a), int(b)), float(rng.uniform(0, 180)), 0, 360,
                    float(rng.uniform(0.6, 1.0)), -1)
    nuc = cv2.GaussianBlur(nuc, (0, 0), 1.2)
    hema = np.array([90, 50, 130], np.float32)
    img = img * (1 - nuc[..., None]) + hema * nuc[..., None]
    img = np.where(tissue[..., None], img, slide + 2 * smooth_noise(rng, H, W, 3)[..., None])
    return np.clip(img, 0, 255)


def fluo_field(rng, H, W):
    img = np.full((H, W), 300.0, np.float32)
    n = int(H * W / 2500)
    cl = smooth_noise(rng, H, W, 150)
    xs = rng.integers(0, W, n)
    ys = rng.integers(0, H, n)
    nuc = np.zeros((H, W), np.float32)
    for x, y in zip(xs, ys):
        if cl[y, x] < 0.0:
            continue
        cv2.ellipse(nuc, (int(x), int(y)), (int(rng.uniform(5, 10)), int(rng.uniform(4, 8))),
                    float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(2000, 15000)), -1)
    nuc = cv2.GaussianBlur(nuc, (0, 0), 2.0)
    tex = 1 + 0.25 * smooth_noise(rng, H, W, 1.5)
    return img + nuc * tex


def vignette(h, w, strength):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2
    return (1 - strength * r2 / 2).astype(np.float32)


def stage_path(rng, W, H, tw, th, nx, ny):
    """Snake-like hand-driven stage path with irregular steps."""
    pos = []
    y = 100
    for r in range(ny):
        xs = []
        x = 100
        for c in range(nx):
            xs.append(x)
            x += int(tw * rng.uniform(0.62, 0.92))
        if r % 2:
            xs = xs[::-1]
        for x in xs:
            pos.append((x + int(rng.integers(-60, 60)), y + int(rng.integers(-50, 50))))
        y += int(th * rng.uniform(0.65, 0.88))
    return pos


def make_he(out, seed=1):
    rng = np.random.default_rng(seed)
    H, W = 4600, 6800
    big = he_tissue(rng, H, W)
    tw, th = 1600, 1200
    pos = stage_path(rng, W, H, tw, th, 4, 3)
    pos = [(min(max(0, x), W - tw), min(max(0, y), H - th)) for x, y in pos]
    # one tile with a thin (~6 %) overlap and one isolated tile (no overlap at all)
    last = pos[-1]
    pos.append((min(W - tw, last[0] + int(tw * 0.94)), last[1] + 30))
    pos.append((W - tw - 10, H - th - 10))
    os.makedirs(out, exist_ok=True)
    vig = vignette(th, tw, 0.45)
    names = []
    for k, (x, y) in enumerate(pos):
        t = big[y:y + th, x:x + tw].copy()
        t *= vig[..., None] * rng.uniform(0.9, 1.08) * rng.uniform(0.97, 1.03, 3)
        t += rng.normal(0, 3, t.shape)
        t = np.clip(t, 0, 255).astype(np.uint8)
        nm = f"IMG_{k + 1:03d}.jpg"
        cv2.imwrite(os.path.join(out, nm), cv2.cvtColor(t, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        names.append(nm)
    rng.shuffle(names)  # filename order does not follow the stage path
    gt = {nm: p for nm, p in zip([f"IMG_{k + 1:03d}.jpg" for k in range(len(pos))], pos)}
    json.dump(gt, open(os.path.join(out, "..", os.path.basename(out) + "_gt.json"), "w"))


def make_fluo(out, seed=2):
    rng = np.random.default_rng(seed)
    H, W = 3000, 3600
    big = fluo_field(rng, H, W)
    tw = th = 1024
    pos = stage_path(rng, W, H, tw, th, 4, 3)
    pos = [(min(max(0, x), W - tw), min(max(0, y), H - th)) for x, y in pos]
    os.makedirs(out, exist_ok=True)
    vig = vignette(th, tw, 0.35)
    gt = {}
    for k, (x, y) in enumerate(pos):
        t = big[y:y + th, x:x + tw] * vig * rng.uniform(0.9, 1.1)
        t = rng.poisson(np.clip(t, 0, None) / 4) * 4.0 + rng.normal(0, 20, t.shape)
        t = np.clip(t, 0, 65535).astype(np.uint16)
        nm = f"field_{k + 1:02d}.tif"
        tifffile.imwrite(os.path.join(out, nm), t)
        gt[nm] = (x, y)
    json.dump(gt, open(os.path.join(out, "..", os.path.basename(out) + "_gt.json"), "w"))


if __name__ == "__main__":
    root = sys.argv[1]
    make_he(os.path.join(root, "sample_HE"))
    make_fluo(os.path.join(root, "sample_DAPI"))
    print("ok")
