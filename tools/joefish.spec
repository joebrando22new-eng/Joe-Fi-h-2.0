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
        ("../config/entity_catalog.json", "config"),
        ("../config/golden_dragon_entities.json", "config"),
        ("../config/golden_dragon_templates.json", "config"),
    ],
    hiddenimports=[
        "mss",
        "numpy",
        "dxcam",
        "tkinter",
        "tkinter.ttk",
        "config.profiles",
        "config.registry",
        "capture.window_hook",
        "policy.archetypes",
        "policy.vulture",
        "vision.entity_detector",
        "vision.feature_hud",
        "predict.targeting_math",
        "predict.aoe_solver",
        "input.trajectory",
        "safety.scene_guard",
        "telemetry.stats",
        "harness.pipeline",
        "harness.diagnostics",
        "tools.replay_harness",
        "tools.sim_1000_real_tables",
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
