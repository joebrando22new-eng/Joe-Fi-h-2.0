"""Runtime path resolution supporting both source execution and PyInstaller frozen builds."""
import os
import shutil
import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def bundle_dir() -> Path:
    """Read-only bundled resources directory (sys._MEIPASS when frozen, source root otherwise)."""
    if is_frozen():
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    """Writable directory for user config, profiles, models, habits, and logs."""
    override = os.environ.get("JOEFISH_DATA_DIR", "").strip()
    if override:
        root = Path(override).expanduser()
        _seed_data_dir(bundle_dir(), root)
        return root
    if not is_frozen():
        return Path(__file__).resolve().parent.parent
    if sys.platform == "win32":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "JoeFish"
    else:
        root = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "joefish"
    _seed_data_dir(bundle_dir(), root)
    return root


def _seed_data_dir(src: Path, dst: Path) -> None:
    """Copy default config.yaml, profiles/, tables/, and digits/ into writable data_dir."""
    dst.mkdir(parents=True, exist_ok=True)
    src_cfg = src / "config.yaml"
    dst_cfg = dst / "config.yaml"
    if src_cfg.exists() and not dst_cfg.exists():
        shutil.copy2(src_cfg, dst_cfg)

    for folder, pattern in (("profiles", "*.yaml"), ("tables", "*.yaml"), ("digits", "*.png")):
        src_sub = src / folder
        dst_sub = dst / folder
        dst_sub.mkdir(exist_ok=True)
        if src_sub.exists():
            for p in src_sub.glob(pattern):
                target = dst_sub / p.name
                if not target.exists():
                    shutil.copy2(p, target)


def configure_tesseract() -> str | None:
    """Locate Tesseract binary via TESSERACT_CMD, PATH, or standard Windows install locations."""
    env_cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if env_cmd and Path(env_cmd).is_file():
        try:
            import pytesseract

            pytesseract.pytesseract.tesseract_cmd = env_cmd
        except Exception:
            pass
        return env_cmd
    found = shutil.which("tesseract")
    if found:
        return found
    candidates = []
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA", "")
        candidates = [
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
            Path(local) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
            bundle_dir() / "tesseract" / "tesseract.exe",
        ]
    for cand in candidates:
        if cand.is_file():
            try:
                import pytesseract

                pytesseract.pytesseract.tesseract_cmd = str(cand)
            except Exception:
                pass
            return str(cand)
    return None
