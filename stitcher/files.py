"""Lightweight helpers with no heavy dependencies (safe to import in the GUI thread)."""
import os
import re
from dataclasses import dataclass


IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
OUTPUT_MARKERS = ("_mosaic", "_preview")


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def list_images(folder):
    files = []
    for f in os.listdir(folder):
        p = os.path.join(folder, f)
        if not os.path.isfile(p):
            continue
        name, ext = os.path.splitext(f)
        if ext.lower() not in IMAGE_EXTS:
            continue
        if any(m in name.lower() for m in OUTPUT_MARKERS):
            continue  # never re-stitch our own outputs
        files.append(p)
    return sorted(files, key=lambda p: natural_key(os.path.basename(p)))



@dataclass
class Options:
    model: str = "translation"        # "translation" | "rigid"
    work_px: int = 1400               # registration resolution (longest side, px)
    min_inliers: int = 8
    flatfield: str = "auto"           # "auto" | "on" | "off"
    gain: bool = True
    blend_power: float = 2.0          # 1 = very soft feather, 4+ = narrow seams
    background: str = "auto"          # "auto" | "black" | "white"
    out_format: str = "tif"           # "tif" | "png" | "jpg"
    out_scale: float = 1.0
    unplaced: str = "ask"             # "ask" | "separate" | "drop"
    save_preview: bool = True
    output_dir: str = ""              # empty -> <input>/stitched



def find_jobs(root, output_dir=None):
    jobs = []
    out_abs = os.path.abspath(output_dir) if output_dir else None
    if list_images(root):
        jobs.append(root)
    for d in sorted(os.listdir(root), key=lambda s: s.lower()):
        p = os.path.join(root, d)
        if not os.path.isdir(p):
            continue
        if out_abs and os.path.abspath(p) == out_abs:
            continue
        if d.lower() in ("stitched",):
            continue
        if list_images(p):
            jobs.append(p)
    return jobs
