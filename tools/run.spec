# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 6.22+ one-file build spec for the Golden Toad rules CLI (run.py -> run.exe).

Rules:
- NEVER pass `onefile=True` to `EXE()`.
- Pass `a.binaries` and `a.datas` directly into `EXE()` with NO `COLLECT()` call.
- Bundled files are resolved at runtime via `sys._MEIPASS`.
"""

a = Analysis(
    ["../run.py"],
    pathex=[".."],
    binaries=[],
    datas=[],
    hiddenimports=[
        "engine",
        "engine.rules_engine",
        "engine.profiles",
        "engine.prune",
        "engine.verdict_gate",
        "agent",
        "agent.tick",
        "agent.detector_sim",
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
    name="run.exe",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
