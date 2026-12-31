# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 6.22+ one-directory build spec for joefish-engine.exe (Section 3 stdio daemon + run.py CLI).

One-directory (COLLECT) layout is intentional:
- The daemon starts in-process with no temp extraction, no child bootloader process,
  and no executable code unpacked into %TEMP% on every launch.
- Ship the whole `dist/joefish-engine/` folder to `resources/bin/engine/`.
- `agent`, `engine`, and `run` are imported lazily/dynamically by daemon.py, so they
  are listed in hiddenimports.
"""

a = Analysis(
    ["src/daemon.py"],
    pathex=["src"],
    binaries=[],
    datas=[],
    hiddenimports=[
        "run",
        "engine",
        "engine.rules_engine",
        "engine.rules_spec",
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
    [],
    exclude_binaries=True,
    name="joefish-engine",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="joefish-engine",
)
