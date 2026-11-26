"""Folder-level stitching pipeline and batch driver."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

import numpy as np

from . import registration as R
from .correction import auto_background, corrected_thumb, estimate_flatfield, gain_compensation
from .io_utils import dtype_max, list_images, luminance, make_preview, read_image, write_image
from .render import render_mosaic
from .files import Options, find_jobs  # noqa: F401


@dataclass
class PlacementRequest:
    folder_name: str
    thumbs: list                      # uint8 RGB thumbnails (thumb scale)
    names: list
    sizes: list                       # (w, h) full-res per tile
    groups: list                      # list of list of tile idx; groups[0] = main mosaic
    T: dict                           # tile idx -> 3x3 transform in its group's frame
    thumb_scale: float


class Cancelled(Exception):
    pass


def _thumbs8(tiles, flat):
    imgs = [corrected_thumb(t, flat) for t in tiles]
    allv = np.concatenate([i[::4, ::4].ravel() for i in imgs])
    lo, hi = np.percentile(allv, [0.3, 99.7])
    out = []
    for i in imgs:
        a = np.clip((i - lo) * 255.0 / max(hi - lo, 1e-6), 0, 255).astype(np.uint8)
        if a.ndim == 2:
            a = np.stack([a] * 3, -1)
        out.append(a)
    return out


def _solve_groups(tiles, edges, settings, s, log):
    """Solve every connected component; returns list of T dicts (largest first) and kept edges."""
    n = len(tiles)
    queue = R.components(n, edges)
    groups, kept = [], []
    while queue:
        comp = queue.pop(0)
        T, E = R.solve_component(comp, edges, tiles, settings.model, s, log)
        groups.append(T)
        kept += E
        rest = [k for k in comp if k not in T]
        if rest:
            sub_edges = [e for e in edges if e.i in rest and e.j in rest]
            queue = R.components(n, sub_edges, active=set(rest)) + queue
    groups.sort(key=lambda g: -len(g))
    return groups, kept


def stitch_folder(folder, opts, log=print, progress=None, manual_cb=None, stop=None):
    t0 = time.time()
    name = os.path.basename(os.path.normpath(folder))
    out_dir = opts.output_dir or os.path.join(folder, "stitched")
    os.makedirs(out_dir, exist_ok=True)
    paths = list_images(folder)
    log(f"=== {name}: {len(paths)} images")
    if len(paths) < 2:
        log("  fewer than 2 images, skipped")
        return {"folder": name, "status": "skipped"}

    def prog(a, b, f):
        if progress:
            progress(a + (b - a) * f)

    def check():
        if stop is not None and stop():
            raise Cancelled()

    settings = R.Settings(model=opts.model, work_px=opts.work_px, min_inliers=opts.min_inliers)
    h0, w0 = R.probe_shape(paths[0])
    s, st = R.common_scales([(h0, w0)], opts.work_px)

    # 1. features ----------------------------------------------------------------
    tiles = [None] * len(paths)
    with ThreadPoolExecutor(min(settings.threads, 4)) as ex:
        futs = {ex.submit(R.prepare_tile, k, p, s, st, settings): k for k, p in enumerate(paths)}
        for c, f in enumerate(futs):
            k = futs[f]
            tiles[k] = f.result()
            check()
            prog(0.0, 0.25, (c + 1) / len(paths))
    nf = [len(t.kp) for t in tiles]
    log(f"  features per tile: median {int(np.median(nf))} (min {min(nf)})")
    hp = R.HighpassCache(tiles)

    # 2. pairwise ----------------------------------------------------------------
    edges = R.all_pairs_features(tiles, settings, s, hp, progress=lambda f: prog(0.25, 0.55, f), stop=stop)
    check()
    log(f"  feature matches found: {len(edges)} overlapping pairs")
    comps = R.components(len(tiles), edges)
    if len(comps) > 1:
        log(f"  {len(comps) - 1} group(s) not connected -> trying phase correlation")
        cross = []
        lab = {k: c for c, comp in enumerate(comps) for k in comp}
        for i in range(len(tiles)):
            for j in range(i + 1, len(tiles)):
                if lab[i] != lab[j]:
                    cross.append((i, j))

        def ph(pair):
            if stop is not None and stop():
                return None
            return R.register_pair_phase(tiles[pair[0]], tiles[pair[1]], s, hp)

        new = []
        with ThreadPoolExecutor(settings.threads) as ex:
            for c, e in enumerate(ex.map(ph, cross)):
                if e is not None:
                    new.append(e)
                if c % 10 == 0:
                    prog(0.55, 0.62, (c + 1) / len(cross))
        check()
        if new:
            log(f"  phase correlation added {len(new)} link(s)")
        edges += new

    # 3. global optimisation ------------------------------------------------------
    groups, edges = _solve_groups(tiles, edges, settings, s, log)
    prog(0.62, 0.65, 1.0)
    check()
    main = groups[0]
    log(f"  placed automatically: {len(main)}/{len(tiles)} tiles in the main mosaic")

    # flat-field is estimated from all tiles (needs no geometry)
    flat = None
    if opts.flatfield == "on" or (opts.flatfield == "auto" and len(tiles) >= 6):
        flat = estimate_flatfield(tiles)
        if flat is not None:
            log(f"  vignetting correction: {100 * (1 - flat.min() / flat.max()):.0f}% corner fall-off corrected")

    method = {k: "auto" for k in main}
    extra_outputs = []
    if len(groups) > 1:
        unplaced_names = [tiles[k].name for g in groups[1:] for k in g]
        log(f"  could not place: {', '.join(unplaced_names)}")
        action = opts.unplaced
        if action == "ask" and manual_cb is None:
            action = "separate"
        if action == "ask":
            req = PlacementRequest(folder_name=name, thumbs=_thumbs8(tiles, flat),
                                   names=[t.name for t in tiles], sizes=[(t.w, t.h) for t in tiles],
                                   groups=[list(g.keys()) for g in groups],
                                   T={k: g[k] for g in groups for k in g}, thumb_scale=st)
            log("  waiting for manual placement...")
            res = manual_cb(req)
            if res is None or res.get("action") == "skip_folder":
                log("  folder skipped by user")
                return {"folder": name, "status": "skipped by user"}
            main, method = _apply_manual(tiles, groups, res["offsets"], edges, settings, s, hp, log)
        elif action == "separate":
            extra_outputs = groups[1:]
        else:
            log("  unplaced tiles dropped")

    # 4. photometry + render ---------------------------------------------------------
    gains = gain_compensation(tiles, main, st, flat) if opts.gain else {}
    vmax = dtype_max(tiles[0].dtype)
    if opts.background == "black":
        bg = 0.0
    elif opts.background == "white":
        bg = vmax if vmax is not None else float(max(t.chan_hi.max() for t in tiles))
    else:
        bg = auto_background(tiles, vmax)

    ext = {"tif": ".tif", "png": ".png", "jpg": ".jpg"}[opts.out_format]
    outputs = []
    all_groups = [main] + extra_outputs
    for gi, T in enumerate(all_groups):
        check()
        suffix = "" if gi == 0 else f"_part{gi + 1}"
        span = (0.65, 0.97) if gi == 0 else (0.97, 1.0)
        mosaic = render_mosaic(tiles, T, flat, gains, out_scale=opts.out_scale, blend_power=opts.blend_power,
                               background=bg, progress=lambda f: prog(span[0], span[1], f), stop=stop)
        out_path = os.path.join(out_dir, f"{name}_mosaic{suffix}{ext}")
        write_image(out_path, mosaic)
        outputs.append(out_path)
        if opts.save_preview and ext != ".jpg":
            write_image(os.path.join(out_dir, f"{name}_mosaic{suffix}_preview.jpg"), make_preview(mosaic))
        log(f"  saved {os.path.basename(out_path)}  ({mosaic.shape[1]} x {mosaic.shape[0]} px)")
        del mosaic

    layout = {
        "folder": folder, "model": opts.model, "working_scale": s,
        "tiles": [{"name": tiles[k].name, "matrix": np.asarray(main[k]).tolist(), "placement": method.get(k, "auto")}
                  for k in main],
        "unplaced": [tiles[k].name for k in range(len(tiles)) if k not in main],
        "links": [{"a": tiles[e.i].name, "b": tiles[e.j].name, "method": e.method,
                   "inliers": e.inliers, "ncc": round(e.ncc, 3)} for e in edges],
        "gains": {tiles[k].name: round(v, 4) for k, v in gains.items()},
        "options": asdict(opts),
    }
    with open(os.path.join(out_dir, f"{name}_layout.json"), "w", encoding="utf-8") as fh:
        json.dump(layout, fh, indent=1)
    prog(0, 1, 1.0)
    dt = time.time() - t0
    status = "ok" if len(main) == len(tiles) else f"ok ({len(tiles) - len(main)} tile(s) not in main mosaic)"
    log(f"  done in {dt:.0f}s")
    return {"folder": name, "status": status, "outputs": outputs}


def _apply_manual(tiles, groups, offsets, edges, settings, s, hp, log):
    """Use rough user positions to find precise links, then re-solve.

    offsets: {group_index: (dx, dy) or None}; the group's transforms become
    mat_t(dx, dy) @ T_group in the main group's frame."""
    main = dict(groups[0])
    pred = dict(main)
    floating = []
    for gi in range(1, len(groups)):
        off = offsets.get(gi)
        if off is None:
            log(f"  group {gi} ({len(groups[gi])} tile(s)) excluded by user")
            continue
        D = R.mat_t(*off)
        for k, T in groups[gi].items():
            pred[k] = D @ T
        floating.append(gi)
    if not floating:
        return main, {k: "auto" for k in main}

    boxes = {k: R.tile_bbox(pred[k], tiles[k]) for k in pred}
    new_edges = []
    for gi in floating:
        cand = []
        gset = set(groups[gi])
        for a in groups[gi]:
            for b in pred:
                if b in gset:
                    continue
                if not R.boxes_overlap(boxes[a], boxes[b], margin=0.15 * max(tiles[a].w, tiles[a].h)):
                    continue
                # predicted overlap area (bbox approximation)
                ov = np.maximum(0, np.minimum(boxes[a][1], boxes[b][1]) - np.maximum(boxes[a][0], boxes[b][0]))
                cand.append((ov[0] * ov[1], a, b))
        cand.sort(reverse=True)
        found = 0
        for area, a, b in cand[:8]:
            ta, tb = tiles[a], tiles[b]
            Mp = np.linalg.inv(pred[b]) @ pred[a]           # a -> b, predicted
            d_pred = Mp[:2, 2]
            radius = 0.25 * max(ta.w, ta.h)
            P, Q = R.knn_matches(tb, ta, settings.ratio)
            e = R.estimate_pair(tb, ta, P, Q, settings, s, hp, prior=d_pred, radius=radius, relaxed=True)
            if e is None and found < 2:
                e = R.guided_ncc_search(tb, ta, s, hp, d_pred, radius)
            if e is not None:
                e.method = "guided-" + e.method if not e.method.startswith("guided") else e.method
                new_edges.append(e)
                found += 1
                if found >= 4:
                    break
        log(f"  group {gi}: {'snapped precisely (' + str(found) + ' link(s))' if found else 'no precise match; kept your position'}")

    all_edges = edges + new_edges
    groups2, _ = _solve_groups(tiles, all_edges, settings, s, log)
    # find the solved group containing the old main reference tile, re-express in old main frame
    m0 = next(iter(groups[0].keys()))
    final = {}
    method = {}
    for g in groups2:
        if m0 in g:
            C = main[m0] @ np.linalg.inv(g[m0])
            for k, T in g.items():
                final[k] = C @ T
                method[k] = "auto" if k in main else "manual-snapped"
    # groups that still float: use the user's rough position
    for gi in floating:
        for k in groups[gi]:
            if k not in final:
                final[k] = pred[k]
                method[k] = "manual-position"
    return final, method


def run_batch(root, opts, log=print, progress=None, manual_cb=None, stop=None):
    out_dir = opts.output_dir or os.path.join(root, "stitched")
    jobs = find_jobs(root, out_dir)
    if not jobs:
        log("No images found.")
        return []
    log(f"Found {len(jobs)} image set(s) to stitch. Output: {out_dir}")
    results = []
    for n, folder in enumerate(jobs):
        if stop is not None and stop():
            break
        o = Options(**{**asdict(opts), "output_dir": out_dir})

        def p(f, n=n):
            if progress:
                progress((n + f) / len(jobs), os.path.basename(folder))

        try:
            results.append(stitch_folder(folder, o, log, p, manual_cb, stop))
        except Cancelled:
            log("Cancelled.")
            break
        except Exception as ex:  # keep the batch going
            import traceback
            log(f"  ERROR in {folder}: {ex}")
            log(traceback.format_exc())
            results.append({"folder": os.path.basename(folder), "status": f"error: {ex}"})
    log("")
    log("Summary:")
    for r in results:
        log(f"  {r['folder']}: {r['status']}")
    return results
