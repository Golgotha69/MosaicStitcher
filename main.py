"""Mosaic Stitcher - entry point.

No arguments      -> graphical interface.
With arguments    -> command line batch mode, e.g.
    MosaicStitcher.exe --input D:\\scans --output D:\\scans\\stitched --model translation
"""
import argparse
import os
import sys

if sys.platform.startswith("win"):
    # Claim the GUI thread as single-threaded COM apartment *before* any library loads.
    # Native folder/file dialogs need this; if a DLL (OpenCV, MKL...) initialises COM as
    # multithreaded first, the dialogs fail silently and never appear.
    try:
        import ctypes
        ctypes.windll.ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED
    except Exception:
        pass


def cli(argv):
    from stitcher.pipeline import Options, run_batch

    p = argparse.ArgumentParser(description="Robust microscopy mosaic stitcher (batch).")
    p.add_argument("--input", required=True, help="folder with images, or with one subfolder per mosaic")
    p.add_argument("--output", default="", help="output folder (default <input>/stitched)")
    p.add_argument("--model", choices=["translation", "rigid"], default="translation")
    p.add_argument("--flatfield", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--no-gain", action="store_true", help="disable exposure equalisation")
    p.add_argument("--blend", type=float, default=2.0, help="feather power (1 soft ... 4 sharp)")
    p.add_argument("--background", choices=["auto", "black", "white"], default="auto")
    p.add_argument("--format", choices=["tif", "png", "jpg"], default="tif")
    p.add_argument("--scale", type=float, default=1.0, help="output scale, e.g. 0.5")
    p.add_argument("--unplaced", choices=["ask", "separate", "drop"], default="separate",
                   help="'ask' opens the manual placement window")
    p.add_argument("--work-px", type=int, default=1400, help="matching resolution (longest side)")
    p.add_argument("--min-inliers", type=int, default=8)
    a = p.parse_args(argv)
    opts = Options(model=a.model, flatfield=a.flatfield, gain=not a.no_gain, blend_power=a.blend,
                   background=a.background, out_format=a.format, out_scale=a.scale, unplaced=a.unplaced,
                   work_px=a.work_px, min_inliers=a.min_inliers, output_dir=a.output)
    manual_cb = None
    if a.unplaced == "ask":
        import tkinter as tk
        from stitcher.manual import ask_placement
        root = tk.Tk()
        root.withdraw()
        manual_cb = lambda req: ask_placement(root, req)  # noqa: E731 (runs in main thread)
    run_batch(a.input, opts, log=print, manual_cb=manual_cb)


if __name__ == "__main__":
    if sys.stdout is None:  # windowed exe
        sys.stdout = open(os.devnull, "w")
        sys.stderr = sys.stdout
    if len(sys.argv) > 1:
        cli(sys.argv[1:])
    else:
        from stitcher.gui import main
        main()
