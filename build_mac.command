#!/bin/bash
# Builds dist/MosaicStitcher.app on macOS.
# Needs Python 3.12 from python.org (its built-in Tk works; Homebrew's Python often lacks it).
cd "$(dirname "$0")"
PY=python3
if [ -x /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 ]; then
  PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
fi
if [ ! -d .venv ]; then "$PY" -m venv .venv || exit 1; fi
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pyinstaller
pyinstaller --noconfirm --clean --windowed --name MosaicStitcher \
  --collect-submodules scipy.optimize --collect-submodules scipy.sparse main.py
# remove the "downloaded from internet" flag so macOS lets the app open
xattr -cr dist/MosaicStitcher.app 2>/dev/null
echo
echo "Done. Your app is: $(pwd)/dist/MosaicStitcher.app"
