"""Verification tests for JoeFish 2.0 foundation, safety floors, and package boundaries."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import threading

import pytest

from config.profiles import (
    GameProfile,
    PLATFORM_PROFILES,
    get_default_profile,
    load_learned_params,
    save_learned_params,
)
from harness.types import BalanceRead, JoeFishConfig, SessionState, TargetState
from safety.provenance import (
    ConfigVerificationError,
    compute_tree_fingerprint,
    load_and_verify_config,
)
from safety.session_fsm import JoeFishSessionFsm


REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_PACKAGES = (
    "capture",
    "vision",
    "predict",
    "input",
    "policy",
    "budget",
    "safety",
    "telemetry",
    "harness",
    "config",
    "tools",
    "tests",
)
CORE_NON_HARNESS_PACKAGES = frozenset(
    {
        "capture",
        "vision",
        "predict",
        "input",
        "policy",
        "budget",
        "safety",
        "telemetry",
    }
)


def test_package_layout_and_empty_inits() -> None:
    for pkg in EXPECTED_PACKAGES:
        init_file = REPO_ROOT / pkg / "__init__.py"
        assert init_file.is_file(), f"Missing {init_file}"
        assert init_file.read_bytes() == b"", f"{init_file} must be empty"


def test_nine_package_import_boundaries() -> None:
    """Sibling packages must never import each other; only harness.types is shared."""
    all_siblings = CORE_NON_HARNESS_PACKAGES | {"harness"}
    for pkg in CORE_NON_HARNESS_PACKAGES:
        for py_file in (REPO_ROOT / pkg).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in all_siblings and top != pkg:
                            assert alias.name == "harness.types", (
                                f"Disallowed sibling import {alias.name!r} in {py_file}"
                            )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top in all_siblings and top != pkg:
                        assert node.module == "harness.types", (
                            f"Disallowed sibling import from {node.module!r} in {py_file}"
                        )


def test_default_config_loads_and_verifies() -> None:
    cfg = load_and_verify_config(REPO_ROOT / "config" / "joefish_v2.json")
    assert isinstance(cfg, JoeFishConfig)
    assert cfg.table_id == 1
    assert cfg.table_fingerprint == "dragon_fury_golden_toad_newbie_bet5"
    assert cfg.room_name == "Newbie Room"
    assert cfg.base_bet == 5.0
    assert cfg.target_profit == 1000.0
    assert cfg.max_drawdown_percent == 100.0
    assert cfg.dxgi_gpu_capture_enabled is True
    assert cfg.jackpot_ocr_enabled is True
    assert cfg.auto_sync_balance is True
    assert cfg.neural_classifier_enabled is False
    assert cfg.enable_rl_policy is False
    assert cfg.min_digit_confidence_floor == 0.86
    assert cfg.min_best_runner_up_margin == 0.05
    assert cfg.abstain_on_decimals is True
    assert cfg.require_server_and_room_match is True
    assert cfg.cusum_threshold_h == 0.10
    assert cfg.cusum_drift_slack == 0.05
    assert cfg.cusum_min_samples == 30
    assert cfg.max_ricochet_bounces == 1
    assert cfg.dpi_scale == 1.0
    assert cfg.auto_start is False
    assert cfg.allow_silent_table_switch is False


@pytest.mark.parametrize(
    "override",
    [
        {"room_name": "Apex Room"},
        {"table_fingerprint": "some_aPeX_table"},
        {"nested": [{"note": "APEX"}]},
        {"auto_start": True},
        {"allow_silent_table_switch": True},
        {"min_digit_confidence_floor": 0.85},
        {"min_best_runner_up_margin": 0.049},
        {"abstain_on_decimals": False},
    ],
)
def test_config_verification_rejects_banned_and_weakened_settings(
    tmp_path: Path, override: dict[str, object]
) -> None:
    base = json.loads((REPO_ROOT / "config" / "joefish_v2.json").read_text(encoding="utf-8"))
    base.update(override)
    cfg_path = tmp_path / "bad_config.json"
    cfg_path.write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(ConfigVerificationError):
        load_and_verify_config(cfg_path)


def test_tree_fingerprint_excludes_ignored_dirs(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    fp1 = compute_tree_fingerprint(tmp_path)
    assert len(fp1) == 64

    for ignored in (".venv", "__pycache__", "dist", "build", "archive"):
        d = tmp_path / ignored
        d.mkdir()
        (d / "ignored.py").write_text("y = 2\n", encoding="utf-8")

    fp2 = compute_tree_fingerprint(tmp_path)
    assert fp2 == fp1

    (tmp_path / "app.py").write_text("x = 2\n", encoding="utf-8")
    fp3 = compute_tree_fingerprint(tmp_path)
    assert fp3 != fp1


def test_profiles_and_learned_params(tmp_path: Path) -> None:
    expected_platforms = {
        "VBlink / Dragon Fury",
        "Ultra Thunder (Ultra Panda)",
        "Golden Dragon",
        "Orion Stars",
        "Fire Kirin",
        "Game Vault",
        "Juwa",
    }
    assert set(PLATFORM_PROFILES.keys()) == expected_platforms

    first_vblink = PLATFORM_PROFILES["VBlink / Dragon Fury"][0]
    assert isinstance(first_vblink, GameProfile)
    assert first_vblink == get_default_profile()
    assert first_vblink.table_fingerprint == "dragon_fury_golden_toad_newbie_bet5"
    assert first_vblink.room_name == "Newbie Room"
    assert first_vblink.default_bet == 5.0
    assert len(first_vblink.window_title_hints) > 0

    for platform, profiles in PLATFORM_PROFILES.items():
        assert len(profiles) >= 1, f"{platform} must define at least one profile"
        for profile in profiles:
            assert profile.platform == platform
            assert profile.default_bet > 0
            assert len(profile.window_title_hints) > 0
            assert profile.allowed_bets == (5.0, 10.0, 15.0, 20.0, 25.0, 50.0, 100.0)

    missing = tmp_path / "learned_params.json"
    assert load_learned_params(missing) == (0, {})

    save_learned_params(3, {"lead_gain": 1.15, "cusum_threshold_h": 0.12}, missing)
    assert not (tmp_path / "learned_params.json.tmp").exists()
    gen, loaded = load_learned_params(missing)
    assert gen == 3
    assert loaded == {"lead_gain": 1.15, "cusum_threshold_h": 0.12}

    with pytest.raises(ValueError):
        save_learned_params(4, {"min_digit_confidence_floor": 0.50}, missing)


def test_harness_types_and_balance_read_floors() -> None:
    assert [s.name for s in SessionState] == [
        "Idle",
        "Finding",
        "ProofShot",
        "Verifying",
        "Armed",
        "Firing",
        "Disarmed",
        "Refused",
    ]
    target = TargetState(target_id=7, x=100.0, y=200.0, vx=5.0, vy=-2.0)
    assert target.target_id == 7

    valid_read = BalanceRead(
        value=500.0,
        raw_text="500",
        confidence=0.92,
        runner_up_margin=0.12,
        abstained=False,
        has_decimal=False,
    )
    assert valid_read.is_valid is True

    low_conf = BalanceRead(
        value=500.0, raw_text="500", confidence=0.85, runner_up_margin=0.12, abstained=False
    )
    assert low_conf.is_valid is False

    low_margin = BalanceRead(
        value=500.0, raw_text="500", confidence=0.95, runner_up_margin=0.04, abstained=False
    )
    assert low_margin.is_valid is False

    decimal_read = BalanceRead(
        value=50.5,
        raw_text="50.5",
        confidence=0.95,
        runner_up_margin=0.20,
        abstained=False,
        has_decimal=True,
    )
    assert decimal_read.is_valid is False


def test_session_fsm_estop_latch_and_history_bound() -> None:
    fsm = JoeFishSessionFsm()
    assert fsm.state == SessionState.Idle
    assert fsm.history.maxlen == 1000
    assert isinstance(fsm.estop_event, threading.Event)
    assert not fsm.is_estop_latched

    # Cannot jump straight from Idle to Armed/Firing
    assert fsm.transition(SessionState.Armed, "skip") is False
    assert fsm.transition(SessionState.Firing, "skip") is False

    # Normal verification sequence
    assert fsm.transition(SessionState.Finding, "locate window") is True
    assert fsm.transition(SessionState.ProofShot, "proof shot") is True
    assert fsm.transition(SessionState.Verifying, "verify balance delta") is True
    assert fsm.transition(SessionState.Armed, "verified") is True
    assert fsm.is_armed is True
    assert fsm.transition(SessionState.Firing, "engage target") is True
    assert fsm.is_firing_allowed is True

    # Emergency stop latches atomic Event and forces Disarmed
    fsm.trigger_emergency_stop("Esc pressed")
    assert fsm.is_estop_latched is True
    assert fsm.estop_event.is_set() is True
    assert fsm.state == SessionState.Disarmed
    assert fsm.is_armed is False
    assert fsm.is_firing_allowed is False

    # Even progressing to Verifying while E-stop latched MUST block Armed/Firing
    assert fsm.transition(SessionState.Finding, "retry") is True
    assert fsm.transition(SessionState.ProofShot, "retry") is True
    assert fsm.transition(SessionState.Verifying, "retry") is True
    assert fsm.transition(SessionState.Armed, "blocked while latched") is False
    assert fsm.transition(SessionState.Firing, "blocked while latched") is False
    assert fsm.state == SessionState.Verifying

    # Clearing E-stop permits re-arming after Verifying
    fsm.clear_emergency_stop("operator cleared")
    assert fsm.is_estop_latched is False
    assert fsm.transition(SessionState.Armed, "re-armed") is True
    assert fsm.is_armed is True

    # Bounded history maxlen=1000
    for _ in range(600):
        fsm.transition(SessionState.Firing, "fire")
        fsm.transition(SessionState.Armed, "hold")
    assert len(fsm.history) == 1000
