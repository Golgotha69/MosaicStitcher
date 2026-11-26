@echo off
REM Builds dist\MosaicStitcher.exe  (needs Python 3.10-3.13 from python.org, with "Add to PATH")
cd /d "%~dp0"
if not exist .venv (
    py -3 -m venv .venv 2>nul || python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pyinstaller
pyinstaller --noconfirm --clean --onefile --windowed --name MosaicStitcher ^
  --collect-submodules scipy.optimize --collect-submodules scipy.sparse main.py
echo.
echo Done. Your program is: %~dp0dist\MosaicStitcher.exe
pause
