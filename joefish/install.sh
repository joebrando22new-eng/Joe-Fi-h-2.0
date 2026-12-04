#!/usr/bin/env bash
# One-click Linux / macOS installer for JoeFi$h (Golden Toad Jackpot Agent)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

BUILD_BIN=0
SKIP_CHROMIUM=0
for arg in "$@"; do
  case "$arg" in
    --build-bin) BUILD_BIN=1 ;;
    --skip-chromium) SKIP_CHROMIUM=1 ;;
    -h|--help)
      echo "Usage: ./install.sh [--build-bin] [--skip-chromium]"
      exit 0
      ;;
  esac
done

echo "============================================="
echo "  JoeFi\$h Installer (Linux / macOS)"
echo "============================================="

# 1. Verify Python 3.11+
PYTHON_BIN=""
for cand in python3 python; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"; then
      PYTHON_BIN="$cand"
      break
    fi
  fi
done
if [ -z "$PYTHON_BIN" ]; then
  echo "[ERROR] Python 3.11+ is required." >&2
  exit 1
fi
echo "[1/5] Using Python: $($PYTHON_BIN --version)"

# 2. Check / install Tesseract OCR
echo "[2/5] Checking Tesseract OCR..."
if ! command -v tesseract >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    echo "  Installing tesseract-ocr via apt-get..."
    sudo apt-get update -qq && sudo apt-get install -y -qq tesseract-ocr
  elif command -v brew >/dev/null 2>&1; then
    echo "  Installing tesseract via Homebrew..."
    brew install tesseract
  else
    echo "[WARN] Please install the Tesseract OCR binary manually." >&2
  fi
else
  echo "  Found Tesseract: $(command -v tesseract)"
fi

# 3. Create .venv & install Python requirements
echo "[3/5] Setting up virtual environment (.venv)..."
if [ ! -x "$SCRIPT_DIR/.venv/bin/python" ]; then
  "$PYTHON_BIN" -m venv "$SCRIPT_DIR/.venv"
fi
VENV_PY="$SCRIPT_DIR/.venv/bin/python"
"$VENV_PY" -m pip install --upgrade pip
"$VENV_PY" -m pip install -r "$SCRIPT_DIR/requirements.txt"

# 4. Install Playwright Chromium
if [ "$SKIP_CHROMIUM" -eq 0 ]; then
  echo "[4/5] Installing Playwright Chromium..."
  "$VENV_PY" -m playwright install chromium
else
  echo "[4/5] Skipping Playwright Chromium (--skip-chromium)."
fi

# 5. Create launcher & optional standalone binary
echo "[5/5] Creating launch.sh..."
cat > "$SCRIPT_DIR/launch.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$SCRIPT_DIR"
exec "$VENV_PY" "$SCRIPT_DIR/app.py" "\$@"
EOF
chmod +x "$SCRIPT_DIR/launch.sh"

if [ "$BUILD_BIN" -eq 1 ]; then
  echo "[Build] Installing PyInstaller and building standalone JoeFish-Agent binary..."
  "$VENV_PY" -m pip install "pyinstaller>=6.22.0"
  "$VENV_PY" -m PyInstaller --clean --noconfirm "$SCRIPT_DIR/installer/joefish_agent.spec"
  echo "  Built: $SCRIPT_DIR/dist/JoeFish-Agent"
fi

# Create XDG desktop shortcut on Linux desktop environments if ~/.local/share/applications exists
if [ "$(uname -s)" = "Linux" ] && [ -d "${HOME}/.local/share/applications" ]; then
  cat > "${HOME}/.local/share/applications/joefish.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=JoeFi\$h
Comment=Golden Toad Jackpot Pixel Agent
Exec=$SCRIPT_DIR/launch.sh
Path=$SCRIPT_DIR
Terminal=true
Categories=Utility;
EOF
fi

echo ""
echo "SUCCESS: JoeFi\$h is installed!"
echo "  Run: $SCRIPT_DIR/launch.sh"
echo "  Hotkeys: F8 panic (releases mouse first) | F9 pause | F10 dry"
