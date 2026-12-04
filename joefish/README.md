# JoeFi$h
Pixel-level agent for Dragon Fury Golden Toad Jackpot.

## Quick Install
- **Windows (one-click)**: Double-click `Install_JoeFish.bat` (installs `.venv`, dependencies, Tesseract OCR, Playwright Chromium, and Desktop/Start Menu shortcuts).
  - Build standalone `.exe`: `Install_JoeFish.bat -BuildExe`
  - Build full Setup wizard (`JoeFish-Setup-x64.exe`): `Install_JoeFish.bat -BuildSetup`
- **Linux / macOS**: `./install.sh` (pass `--build-bin` to compile a standalone binary).
- **Manual**:
  `pip install -r requirements.txt && playwright install chromium`
  install the Tesseract binary
  `python app.py`

First run: press Start (dry), confirm the overlays in Calibrate, run
`python tools/measure_cost.py`, then Start for real. F8 panic, F9 pause, F10 dry.
No profit is guaranteed. 20->1000 is roughly a 1-in-70 to 1-in-100 attempt.
