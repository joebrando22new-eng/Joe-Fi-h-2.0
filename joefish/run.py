"""Root CLI entrypoint shim delegating to src/run.py."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
runpy.run_path(str(Path(__file__).resolve().parent / "src" / "run.py"), run_name="__main__")
