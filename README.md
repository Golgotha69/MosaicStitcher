# Mosaic Stitcher

Stitches microscopy photos taken by hand with uneven overlaps, in any order and in any layout, the way Photoshop's Photomerge does. No grid, fixed overlap or filename order is needed.

## Install

**Option A: build a standalone .exe (one time, about 3 minutes)**
1. Install Python 3.12 from python.org (tick *Add python.exe to PATH*).
2. Double-click `build_exe.bat`.
3. Your program is `dist\MosaicStitcher.exe`. You can copy it anywhere; Python is no longer needed.

**Option B: run without building:** double-click `run_from_source.bat`.

**Option C: let GitHub build it:** push this folder to a GitHub repo, open *Actions → Build Windows exe → Run workflow*, and download the exe from the run's artifacts.

**On a Mac** (the .exe is Windows-only; build the Mac app on a Mac):
1. Install Python 3.12 from python.org (use its installer, not Homebrew's Python, which often lacks the windowing library Tk).
2. In Terminal: `cd` into this folder, then `bash build_mac.command`.
3. Your app is `dist/MosaicStitcher.app`. The app is built for the type of Mac it was built on (Apple Silicon or Intel).
4. The app is unsigned. The first time, right-click it and choose **Open → Open**.
Or use the GitHub workflow, which also builds an Apple Silicon Mac app.
In the drag-to-place window on a Mac, exclude a tile with right-click or Ctrl+click.

## Use

1. Put each mosaic's photos in its own subfolder:
   ```
   Experiment_12\
       skin_ctrl_01\   (photos…)
       skin_ctrl_02\   (photos…)
       graft_A\        (photos…)
   ```
   (A folder that contains photos directly also works.)
2. Choose `Experiment_12` as the input folder and click **Stitch**. Every subfolder is stitched independently.
3. The results go to `Experiment_12\stitched\`:
   * `<name>_mosaic.tif` is the full-resolution mosaic (lossless, and keeps 16-bit data).
   * `<name>_mosaic_preview.jpg` is a small preview.
   * `<name>_layout.json` holds the tile positions, the links that were found and the exposure gains, for traceability.

### When a tile cannot be placed
If a photo shares too little with the others, it is not forced into a wrong place. With *Ask me to position them* selected, a window opens: drag the missing tile **roughly** where it belongs and click **Done – snap & finish**. The software searches around your position and snaps the tile precisely (tested: a tile with only a 40-pixel overlap, dropped more than 100 px off, snapped to within 0.3 px). If the tile truly has no overlap, it stays exactly where you put it. Tiles you leave in the tray, or right-click, are excluded.

In batch mode without anyone watching, choose *Save them as separate mosaics* instead.

## How it works
1. **Features:** SIFT keypoints on contrast-equalised copies (CLAHE) of each image, at about 1400 px.
2. **All pairs are compared**, so the photo order does not matter. Overlaps are found by robust consensus voting, then checked by correlation in the overlap area, which rejects false matches on repetitive tissue.
3. **Fallback for featureless tiles:** phase correlation, verified by normalised cross-correlation.
4. **Global optimisation:** every overlap constrains the layout at once (robust least squares), which spreads errors evenly instead of letting them pile up from tile to tile. Inconsistent links are detected and removed automatically.
5. **Photometry:** the vignetting profile is estimated from the photos themselves (needs 6 or more images), and per-tile exposure is equalised.
6. **Blending:** feathered blending, rendered in strips so very large mosaics fit in memory.

## Options worth knowing
* **Motion model:** *Translation only* suits a normal stage. Use *Translation + rotation* if the camera was rotated between photos.
* **Blending → Sharp:** use this if you see ghosting (for example, the sample moved slightly between shots).
* **Vignetting correction → Off:** use this for very few images, or if you plan to do intensity quantification and prefer raw values. Exposure equalisation can also be switched off for quantification.
* **Matching resolution:** raise it (2000 to 2500) for very fine, low-contrast texture at high magnification. Lower it for speed.

## Command line
```
MosaicStitcher.exe --input D:\scans --output D:\scans\stitched --unplaced separate
MosaicStitcher.exe --help
```

## Tips
* An overlap of about 10% or more is comfortable; 5% usually works on textured tissue.
* Empty areas (bare slide, black background) cannot be matched by any method. Those tiles go to manual placement.
