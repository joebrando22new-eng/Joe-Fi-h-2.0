# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 6.22+ one-file build spec for JoeFish 2.0.

Rules:
- NEVER pass `onefile=True` to `EXE()`.
- Pass `a.binaries` and `a.datas` directly into `EXE()` with NO `COLLECT()` call.
- Bundled files are resolved at runtime via `sys._MEIPASS`.
"""

a = Analysis(
    ["../harness/app_gui.py"],
    pathex=[".."],
    binaries=[],
    datas=[
        ("../config/joefish_v2.json", "config"),
        ("../config/universal_fish_tables.json", "config"),
    ],
    hiddenimports=[
        "mss",
        "numpy",
        "dxcam",
        "tkinter",
        "tkinter.ttk",
        "config.profiles",
        "capture.window_hook",
        "policy.archetypes",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="JoeFish.exe",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
