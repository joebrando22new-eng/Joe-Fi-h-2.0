"""Comprehensive verification suite for all full-spectrum JoeFish 2.0 upgrades."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

import numpy as np
import pytest

from config.profiles import get_default_profile
from harness.live_loop import ContinuousSessionRunner
from harness.pipeline import AsyncInputExecutor, FireCommand
from harness.types import SessionState, TargetState
from input.trajectory import TurretCursorController
from policy.archetypes import EngageObservation, TableArchetype, UniversalTablePolicy
from policy.vulture import VultureEvaluator
from predict.aoe_solver import AoeClusterSolver
from predict.ballistics import BallisticsSolver
from predict.targeting_math import EtkEvaluator, LosAnalyzer, segment_intersects_circle
from safety.scene_guard import SceneGuard, SceneState
from safety.session_fsm import JoeFishSessionFsm
from telemetry.journal import TelemetryJournal
from tools.replay_harness import run_synthetic_replay
from vision.balance_reader import BalanceRead
from vision.box_store import SavedBoxes
from vision.entity_detector import (
    KalmanTargetTracker,
    OnnxFishDetector,
    _classify_blob_heuristic,
    _is_vfx_explosion_or_bullet,
    load_entity_catalog,
)
from vision.feature_hud import FeatureWeaponDetector, RivalFireDetector


# ---------------------------------------------------------------------------
# 1. Entity Catalog, Heuristic Classification, VFX Rejection & Kalman Coasting
# ---------------------------------------------------------------------------


def test_entity_catalog_vfx_rejection_and_kalman_occlusion_coasting() -> None:
    catalog = load_entity_catalog("config/entity_catalog.json")
    assert len(catalog) == 10
    assert catalog["progressive_boss"].is_boss is True
    assert catalog["feature_crab_laser"].is_feature_weapon is True

    # Pure white flash explosion should be rejected as VFX.
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    frame[100:180, 150:230] = (250, 250, 250)
    flash_det = TargetState(1, 190.0, 140.0, 0.0, 0.0, 2.0, width=80.0, height=80.0)
    assert _is_vfx_explosion_or_bullet(frame, flash_det) is True

    # Non-flash colorful boss sprite should NOT be rejected and classifies as progressive_boss.
    frame[100:220, 150:270] = (30, 180, 220)  # gold-orange BGR
    boss_det = TargetState(2, 210.0, 160.0, 40.0, 0.0, 5.0, width=120.0, height=120.0)
    assert _is_vfx_explosion_or_bullet(frame, boss_det) is False
    spec = _classify_blob_heuristic(frame, boss_det, catalog)
    assert spec.species_id == "progressive_boss"
    assert spec.is_boss is True

    # KalmanTargetTracker coasts through 4 occluded frames preserving target_id and smooth velocity.
    tracker = KalmanTargetTracker(max_missed_frames=6, max_targets=8)
    bounds = (0.0, 0.0, 1280.0, 720.0)
    dt = 1.0 / 30.0
    assigned_id: int | None = None
    for i in range(6):
        ts = 10.0 + i * dt
        det = TargetState(
            99,
            200.0 + i * 10.0,
            240.0,
            300.0,
            0.0,
            6.0,
            width=110.0,
            height=90.0,
            is_boss=True,
            species_id="progressive_boss",
            hitbox_radius_px=64.0,
        )
        out = tracker.update([det], timestamp=ts, bounds=bounds)
        assert len(out) == 1
        assigned_id = out[0].target_id

    assert assigned_id is not None

    # Now drop detections completely for 4 consecutive frames (occlusion).
    coasted_positions: list[float] = []
    for k in range(1, 5):
        ts = 10.0 + (5 + k) * dt
        out = tracker.update([], timestamp=ts, bounds=bounds)
        assert len(out) == 1
        assert out[0].target_id == assigned_id
        assert out[0].missed_frames == k
        coasted_positions.append(out[0].x)

    # Target smoothly coasted forward in +x while occluded.
    assert coasted_positions[-1] > coasted_positions[0]

    # Re-acquire near coasted position -> keeps the same target_id and resets missed_frames=0.
    reacq = TargetState(
        99,
        coasted_positions[-1] + 8.0,
        240.0,
        300.0,
        0.0,
        6.0,
        width=110.0,
        height=90.0,
        is_boss=True,
        species_id="progressive_boss",
    )
    out = tracker.update([reacq], timestamp=10.0 + 10 * dt, bounds=bounds)
    assert len(out) == 1
    assert out[0].target_id == assigned_id
    assert out[0].missed_frames == 0

    # OnnxFishDetector without model file falls back cleanly without fabricating weights.
    onnx_det = OnnxFishDetector(model_path="nonexistent/fish_model.onnx")
    assert onnx_det.backend == "heuristic_kalman"
    assert onnx_det.load_error == "no_model_file"


# ---------------------------------------------------------------------------
# 2. Feature Weapon HUD Hysteresis & Rival Fire Boss Softening
# ---------------------------------------------------------------------------


def test_feature_weapon_hysteresis_and_rival_fire_softening() -> None:
    fw = FeatureWeaponDetector(activation_frames=3, deactivation_frames=4, glow_ratio_threshold=0.25)
    h, w = 720, 1280
    roi = fw.seat_feature_roi((h, w, 3), seat_index=1)
    x1, y1, x2, y2 = roi

    dark = np.zeros((h, w, 3), dtype=np.uint8)
    cyan = np.zeros((h, w, 3), dtype=np.uint8)
    cyan[y1:y2, x1:x2] = (240, 235, 30)  # high-chroma cyan BGR -> LASER

    # 2 frames of cyan should NOT activate yet (anti-flicker hysteresis).
    assert fw.detect(cyan, seat_index=1, timestamp=1.0).active is False
    assert fw.detect(cyan, seat_index=1, timestamp=1.1).active is False
    # 3rd consecutive frame activates LASER as free weapon.
    st = fw.detect(cyan, seat_index=1, timestamp=1.2)
    assert st.active is True
    assert st.weapon_type == "LASER"
    assert st.is_free is True

    # 3 dark frames keep weapon active; 4th dark frame deactivates cleanly.
    for i in range(3):
        assert fw.detect(dark, seat_index=1, timestamp=1.3 + i * 0.1).active is True
    end_st = fw.detect(dark, seat_index=1, timestamp=1.7)
    assert end_st.active is False
    assert end_st.weapon_type == "NONE"

    # RivalFireDetector: opponent seat #2 muzzle flicker + boss hit-flash brightness spike.
    rival = RivalFireDetector(flash_delta_threshold=25.0)
    boss = TargetState(
        7,
        640.0,
        360.0,
        0.0,
        0.0,
        7.0,
        width=120.0,
        height=100.0,
        multiplier=120.0,
        is_boss=True,
        hitbox_radius_px=55.0,
    )
    f1 = np.full((h, w, 3), 40, dtype=np.uint8)
    rival.update(f1, [boss], own_seat=1, timestamp=1.0)

    # Frame 2: seat #2 muzzle lights up AND boss flashes bright white/gold (hit flash).
    f2 = f1.copy()
    sx1, sy1, sx2, sy2 = RivalFireDetector._rival_seat_muzzle_roi(f2.shape, 2)
    f2[sy1:sy2, sx1:sx2] = (230, 230, 230)
    f2[310:410, 590:690] = (220, 220, 220)
    scores = rival.update(f2, [boss], own_seat=1, timestamp=1.1)
    assert scores[7] >= 1.25
    assert boss.external_damage_score == scores[7]


# ---------------------------------------------------------------------------
# 3. LOS Obstruction Detection + Dynamic 1-Bounce Ricochet Banking
# ---------------------------------------------------------------------------


def test_los_analyzer_banks_clear_ricochet_around_foreground_blocker() -> None:
    assert segment_intersects_circle(0.0, 0.0, 100.0, 0.0, 50.0, 5.0, 10.0) is True
    assert segment_intersects_circle(0.0, 0.0, 100.0, 0.0, 50.0, 40.0, 10.0) is False

    bounds = (40.0, 80.0, 1320.0, 620.0)
    speed = BallisticsSolver.scaled_speed_for_width(bounds[2] - bounds[0])
    assert 1000.0 < speed < 1300.0
    solver = BallisticsSolver(projectile_speed_px_s=speed, max_bounces=1)
    los = LosAnalyzer(bullet_radius_px=10.0)

    turret = (340.0, 680.0)
    boss = TargetState(1, 340.0, 220.0, 0.0, 0.0, 8.0, is_boss=True, hitbox_radius_px=55.0)
    blocker = TargetState(2, 340.0, 450.0, 0.0, 0.0, 1.0, is_boss=False, hitbox_radius_px=30.0)

    res = los.resolve_aim(
        turret[0],
        turret[1],
        boss,
        [boss, blocker],
        solver=solver,
        rtt_ms=50.0,
        bounds=bounds,
    )
    assert res.clear_direct is False
    assert res.blocker_id == 2
    assert res.used_ricochet is True
    assert res.ricochet_clear is True
    assert res.ricochet_wall in ("left", "right", "top")
    # Aim point lies directly on the selected bounding wall.
    if res.ricochet_wall == "left":
        assert math.isclose(res.aim_point.x, bounds[0], abs_tol=1e-4)
    elif res.ricochet_wall == "right":
        assert math.isclose(res.aim_point.x, bounds[2], abs_tol=1e-4)
    else:
        assert math.isclose(res.aim_point.y, bounds[1], abs_tol=1e-4)

    # Without blocker, direct LOS is used without ricochet.
    direct = los.resolve_aim(
        turret[0],
        turret[1],
        boss,
        [boss],
        solver=solver,
        rtt_ms=50.0,
        bounds=bounds,
    )
    assert direct.clear_direct is True
    assert direct.used_ricochet is False


# ---------------------------------------------------------------------------
# 4. EtkEvaluator Time-to-Exit vs. ETK Sunk-Cost Cutoff
# ---------------------------------------------------------------------------


def test_etk_evaluator_aborts_exiting_boss_and_engages_incoming_target() -> None:
    bounds = (0.0, 0.0, 1200.0, 600.0)
    etk = EtkEvaluator(safety_margin_ratio=0.85)

    # Boss 60px from right exit moving right at 300 px/s -> TTE = 0.20s, ETK >> 0.17s -> abort.
    exiting_boss = TargetState(
        1, 1140.0, 300.0, 300.0, 0.0, 9.0, multiplier=120.0, is_boss=True
    )
    res_abort = etk.evaluate(exiting_boss, bounds, cadence_ms=220.0, max_bullets=12)
    assert math.isclose(res_abort.time_to_exit_s, 0.2, abs_tol=1e-3)
    assert res_abort.should_engage is False
    assert res_abort.reason == "UNREACHABLE_BEFORE_EXIT"

    # Same boss entering from left edge moving right at 80 px/s -> TTE = 13.75s -> feasible.
    entering_boss = TargetState(
        2, 100.0, 300.0, 80.0, 0.0, 9.0, multiplier=120.0, is_boss=True
    )
    res_ok = etk.evaluate(entering_boss, bounds, cadence_ms=220.0, max_bullets=12)
    assert res_ok.time_to_exit_s > 12.0
    assert res_ok.should_engage is True
    assert res_ok.reason == "FEASIBLE"

    # Free AoE overrides sunk-cost cutoff.
    res_free = etk.evaluate(exiting_boss, bounds, free_aoe_active=True)
    assert res_free.should_engage is True
    assert res_free.reason == "FREE_AOE_OVERRIDE"


# ---------------------------------------------------------------------------
# 5. AoE Splash Cluster & Beam Angle Solvers
# ---------------------------------------------------------------------------


def test_aoe_cluster_solver_splash_and_beam() -> None:
    bounds = (0.0, 0.0, 1280.0, 720.0)
    # Dense cluster around (800, 300) vs single outlier at (150, 300).
    targets = [
        TargetState(1, 150.0, 300.0, 0.0, 0.0, 3.0),
        TargetState(2, 780.0, 290.0, 0.0, 0.0, 2.5),
        TargetState(3, 815.0, 310.0, 0.0, 0.0, 2.5),
        TargetState(4, 800.0, 270.0, 0.0, 0.0, 2.5),
    ]
    splash = AoeClusterSolver.best_splash_point(targets, splash_radius_px=120.0, bounds=bounds)
    assert splash is not None
    assert splash.covered_count == 3
    assert 770.0 <= splash.aim_x <= 825.0
    assert 265.0 <= splash.aim_y <= 315.0
    assert splash.mode == "SPLASH_CLUSTER"

    # Collinear vertical line from turret (400, 680) straight up through 3 high-EV targets.
    beam_targets = [
        TargetState(10, 400.0, 500.0, 0.0, 0.0, 3.0),
        TargetState(11, 405.0, 340.0, 0.0, 0.0, 3.0),
        TargetState(12, 398.0, 200.0, 0.0, 0.0, 4.0),
        TargetState(13, 950.0, 420.0, 0.0, 0.0, 5.0),
    ]
    beam = AoeClusterSolver.best_beam_angle(400.0, 680.0, beam_targets, bounds=bounds)
    assert beam is not None
    assert beam.covered_count == 3
    assert beam.total_ev >= 10.0
    assert abs(beam.aim_x - 400.0) <= 10.0
    assert beam.mode == "BEAM_SWEEP"


# ---------------------------------------------------------------------------
# 6. Evidence-Based Vulture & UniversalTablePolicy ETK Cutoff
# ---------------------------------------------------------------------------


def test_vulture_rival_damage_and_policy_etk_abort() -> None:
    ve = VultureEvaluator(damage_threshold=3.0)
    sig = ve.evaluate(seconds_alive=1.5, soften_seconds=7.5, external_damage_score=4.5)
    assert sig.is_softened is True
    assert sig.reason == "RIVAL_DAMAGE_CONFIRMED"

    policy = UniversalTablePolicy(config_path="config/universal_fish_tables.json")
    # Early in boss lifetime (1.5s < 7.5s soften), rival damage >= 3.0 triggers RIVAL_DAMAGE_VULTURE!
    dec_vulture = policy.evaluate_target(
        EngageObservation(
            target_id=42,
            seconds_alive=1.5,
            current_balance_entries=2200.0,
            cusum_phase="NEUTRAL",
            is_boss_target=True,
            external_damage_score=4.5,
            time_to_exit_s=10.0,
            estimated_ttk_s=2.5,
        ),
        archetype=TableArchetype.PROGRESSIVE_JACKPOT_BOSS,
    )
    assert dec_vulture.allow_fire is True
    assert dec_vulture.vulture_active is True
    assert dec_vulture.desired_bet_entries == 15.0
    assert dec_vulture.reason == "RIVAL_DAMAGE_VULTURE"

    # When ETK > 0.85 * TTE, policy aborts with ETK_EXCEEDS_TIME_TO_EXIT.
    dec_abort = policy.evaluate_target(
        EngageObservation(
            target_id=43,
            seconds_alive=2.0,
            current_balance_entries=2200.0,
            time_to_exit_s=0.5,
            estimated_ttk_s=2.0,
        ),
        archetype=TableArchetype.PROGRESSIVE_JACKPOT_BOSS,
    )
    assert dec_abort.allow_fire is False
    assert dec_abort.reason == "ETK_EXCEEDS_TIME_TO_EXIT"


# ---------------------------------------------------------------------------
# 7. Smooth User-Space Turret Cursor Kinematics
# ---------------------------------------------------------------------------


def test_turret_cursor_bezier_velocity_clamp_jitter_and_estop() -> None:
    ctrl = TurretCursorController(
        max_angular_vel_deg_s=180.0,
        switch_delay_ms=(40.0, 80.0),
        hitbox_jitter_sigma=0.25,
        steps=6,
        seed=42,
    )
    # Jitter stays strictly within 65% of hitbox radius and inside playfield bounds.
    bounds = (100.0, 100.0, 1200.0, 600.0)
    for _ in range(30):
        jx, jy = ctrl.jitter_target_point(500.0, 300.0, hitbox_radius_px=40.0, bounds=bounds)
        assert math.hypot(jx - 500.0, jy - 300.0) <= 40.0 * 0.65 + 0.05
        assert bounds[0] <= jx <= bounds[2]
        assert bounds[1] <= jy <= bounds[3]

    # Cubic Bezier trajectory ends cleanly at target and respects angular slew duration.
    pts = ctrl.plan_trajectory(200.0, 300.0, 900.0, 260.0, turret_origin=(340.0, 680.0), steps=6)
    assert len(pts) == 6
    assert math.isclose(pts[-1].x, 900.0, abs_tol=1e-2)
    assert math.isclose(pts[-1].y, 260.0, abs_tol=1e-2)
    assert sum(p.dt_s for p in pts) >= ctrl.min_move_duration_s

    # move_and_click applies switch delay only on target_id change and traverses waypoints.
    moves: list[tuple[float, float]] = []
    clicks: list[tuple[float, float]] = []
    sleeps: list[float] = []
    stop_ev = threading.Event()

    ok1, _, _ = ctrl.move_and_click(
        400.0,
        300.0,
        target_id=1,
        hitbox_radius_px=20.0,
        turret_origin=(340.0, 680.0),
        stop_event=stop_ev,
        move_fn=lambda x, y: moves.append((x, y)) or True,
        click_fn=lambda x, y, _h: clicks.append((x, y)) or True,
        sleep_fn=lambda s: sleeps.append(s),
    )
    assert ok1 is True
    assert len(clicks) == 1

    sleeps.clear()
    ok2, _, _ = ctrl.move_and_click(
        800.0,
        250.0,
        target_id=2,
        hitbox_radius_px=20.0,
        turret_origin=(340.0, 680.0),
        stop_event=stop_ev,
        move_fn=lambda x, y: moves.append((x, y)) or True,
        click_fn=lambda x, y, _h: clicks.append((x, y)) or True,
        sleep_fn=lambda s: sleeps.append(s),
    )
    assert ok2 is True
    assert len(moves) >= 5
    assert sum(sleeps) >= 0.04  # includes target-switch pause

    # Immediate interruption when stop_event is set.
    stop_ev.set()
    ok3, _, _ = ctrl.move_and_click(
        600.0,
        300.0,
        target_id=3,
        stop_event=stop_ev,
        click_fn=lambda x, y, _h: clicks.append((x, y)) or True,
    )
    assert ok3 is False
    assert len(clicks) == 2


# ---------------------------------------------------------------------------
# 8. SceneGuard Focus Loss, OCR Stale Disarm, Disconnect & Modal Detection
# ---------------------------------------------------------------------------


def test_scene_guard_focus_ocr_stale_disconnect_and_popup() -> None:
    sg = SceneGuard(
        max_consecutive_ocr_abstains=5,
        ocr_stale_timeout_s=2.0,
        static_frame_timeout_s=3.0,
        popup_hysteresis_frames=3,
    )
    frame = np.full((120, 160, 3), 80, dtype=np.uint8)

    # 1. Focus loss pauses firing without disarming.
    res_focus = sg.evaluate(frame_bgr=frame, timestamp=1.0, window_focused=False)
    assert res_focus.state == SceneState.WINDOW_UNFOCUSED
    assert res_focus.allow_fire is False
    assert res_focus.should_disarm is False

    # 2. OCR stale fail-closed disarm requires BOTH consecutive abstains and elapsed timeout.
    for i in range(4):
        r = sg.evaluate(
            frame_bgr=frame + i * 5,
            timestamp=2.0 + i * 0.6,
            window_focused=True,
            auto_sync_balance=True,
            ocr_abstained=True,
            last_valid_ocr_ts=1.5,
        )
        assert r.should_disarm is False
    r_stale = sg.evaluate(
        frame_bgr=frame + 25,
        timestamp=4.6,
        window_focused=True,
        auto_sync_balance=True,
        ocr_abstained=True,
        last_valid_ocr_ts=1.5,
    )
    assert r_stale.state == SceneState.OCR_STALE
    assert r_stale.should_disarm is True

    # 3. Frozen dark disconnect screen disarms after static_frame_timeout_s.
    sg.reset()
    dark = np.zeros((120, 160, 3), dtype=np.uint8)
    assert sg.evaluate(frame_bgr=dark, timestamp=10.0).state == SceneState.IN_GAME
    assert sg.evaluate(frame_bgr=dark, timestamp=11.0).state == SceneState.IN_GAME
    r_disc = sg.evaluate(frame_bgr=dark, timestamp=14.5)
    assert r_disc.state == SceneState.DISCONNECTED
    assert r_disc.should_disarm is True

    # 4. Bright center modal over static dimmed backdrop triggers POPUP_MODAL after hysteresis.
    sg.reset()
    modal = np.full((120, 160, 3), 15, dtype=np.uint8)
    modal[30:90, 40:120] = 220
    assert sg.evaluate(frame_bgr=modal, timestamp=20.0).state == SceneState.IN_GAME
    assert sg.evaluate(frame_bgr=modal, timestamp=20.1).state == SceneState.IN_GAME
    assert sg.evaluate(frame_bgr=modal, timestamp=20.2).state == SceneState.IN_GAME
    r_pop = sg.evaluate(frame_bgr=modal, timestamp=20.3)
    assert r_pop.state == SceneState.POPUP_MODAL
    assert r_pop.allow_fire is False
    assert r_pop.should_disarm is False


# ---------------------------------------------------------------------------
# 9. TelemetryJournal Legacy Migration & Extended Shot Columns
# ---------------------------------------------------------------------------


def test_telemetry_journal_legacy_schema_migration_and_extended_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_session.db"
    # Create a legacy shots table lacking the 4 new columns.
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE shots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts_utc REAL NOT NULL,
            target_id INTEGER,
            aim_x REAL NOT NULL,
            aim_y REAL NOT NULL,
            stake REAL NOT NULL,
            balance_before REAL,
            balance_after REAL,
            return_ratio REAL,
            rtt_ms REAL,
            cusum_phase TEXT,
            mode_label TEXT
        );
        """
    )
    conn.commit()
    conn.close()

    with TelemetryJournal(db_path) as journal:
        journal.log_shot(
            target_id=7,
            aim_x=420.0,
            aim_y=210.0,
            stake=15.0,
            balance_before=2000.0,
            species_label="progressive_boss",
            los_ricochet=True,
            etk_s=2.45,
            hit_confirmed=True,
        )
        rows = journal.fetch_shots(limit=5)
        assert len(rows) == 1
        assert rows[0]["species_label"] == "progressive_boss"
        assert rows[0]["los_ricochet"] == 1
        assert math.isclose(float(rows[0]["etk_s"]), 2.45, abs_tol=1e-4)
        assert rows[0]["hit_confirmed"] == 1


# ---------------------------------------------------------------------------
# 10. AsyncInputExecutor, End-to-End ContinuousSessionRunner & Replay Harness
# ---------------------------------------------------------------------------


def test_async_input_executor_stale_drop_and_estop_abort() -> None:
    fsm = JoeFishSessionFsm()
    fsm.transition(SessionState.Finding, "test")
    fsm.transition(SessionState.ProofShot, "test")
    fsm.transition(SessionState.Verifying, "test")
    fsm.transition(SessionState.Armed, "test")
    fsm.transition(SessionState.Firing, "test")

    clicks: list[tuple[float, float]] = []
    done = threading.Event()
    exec_pipe = AsyncInputExecutor(
        fsm=fsm,
        click_fn=lambda x, y: clicks.append((x, y)) or True,
        smooth_cursor=False,
    )
    exec_pipe.start()
    try:
        # Stale command (> 150ms old) must be dropped without clicking.
        stale_done = threading.Event()
        exec_pipe.submit(
            FireCommand(
                aim_x=300.0,
                aim_y=200.0,
                target_id=1,
                created_ts=time.monotonic() - 0.5,
                expiry_s=0.15,
                on_executed=lambda _ok, _x, _y: stale_done.set(),
            )
        )
        assert stale_done.wait(timeout=1.0)
        assert exec_pipe.expired_count == 1
        assert len(clicks) == 0

        # Fresh command executes cleanly.
        exec_pipe.submit(
            FireCommand(
                aim_x=450.0,
                aim_y=260.0,
                target_id=2,
                created_ts=time.monotonic(),
                expiry_s=0.5,
                on_executed=lambda _ok, _x, _y: done.set(),
            )
        )
        assert done.wait(timeout=1.0)
        assert exec_pipe.executed_count == 1
        assert clicks == [(450.0, 260.0)]

        # Latching E-stop blocks any further submission.
        fsm.trigger_emergency_stop("ESC")
        accepted = exec_pipe.submit(
            FireCommand(
                aim_x=500.0,
                aim_y=260.0,
                target_id=3,
                created_ts=time.monotonic(),
            )
        )
        assert accepted is False
        assert len(clicks) == 1
    finally:
        exec_pipe.stop(timeout=1.0)


def test_continuous_runner_end_to_end_los_async_scene_guard_and_replay(tmp_path: Path) -> None:
    class _FakeCapturer:
        backend = "mss"

        def __init__(self) -> None:
            self._idx = 0

        def grab(self, region: Any = None) -> np.ndarray:
            self._idx += 1
            # Slightly varying non-static frame so SceneGuard stays IN_GAME.
            val = 60 + (self._idx % 3) * 15
            return np.full((767, 1360, 3), val, dtype=np.uint8)

        def close(self) -> None:
            pass

    class _BlockedBossDetector:
        def detect(self, frame: Any, roi: Any, timestamp: float = 0.0) -> list[TargetState]:
            # Boss straight above Seat #1 turret (340, 679), blocked directly by small fish at (340, 450).
            return [
                TargetState(
                    1,
                    340.0,
                    220.0,
                    0.0,
                    0.0,
                    8.5,
                    multiplier=120.0,
                    is_boss=True,
                    species_id="progressive_boss",
                    hitbox_radius_px=55.0,
                ),
                TargetState(
                    2,
                    340.0,
                    450.0,
                    0.0,
                    0.0,
                    0.5,
                    multiplier=2.0,
                    is_boss=False,
                    species_id="small_schooling",
                    hitbox_radius_px=30.0,
                ),
            ]

    clicks: list[tuple[float, float]] = []
    journal_db = tmp_path / "e2e_session.db"
    runner = ContinuousSessionRunner(
        anchor_balance=2000.0,
        goal_balance=4000.0,
        profile=get_default_profile(),
        boxes=SavedBoxes(seat_index=1, bet_up_origin=(400, 720), bet_down_origin=(280, 720)),
        window_rect=(0, 0, 1360, 767),
        auto_sync_balance=False,
        jackpot_ocr_enabled=False,
        smooth_cursor=False,
        async_input=True,
        max_seconds=0.35,
        journal_path=journal_db,
        history_db_path=tmp_path / "history.db",
        debrief_path=tmp_path / "debrief.md",
        learned_params_path=tmp_path / "learned.json",
        capturer_factory=lambda _dxgi: _FakeCapturer(),  # type: ignore[return-value]
        detector=_BlockedBossDetector(),
        click_fn=lambda x, y: clicks.append((x, y)) or True,
    )
    runner.start()
    assert runner.join(timeout=3.0)
    snap = runner.get_snapshot()
    assert snap.shots_fired >= 1
    assert snap.scene_state == SceneState.IN_GAME.value

    with TelemetryJournal(journal_db) as j:
        shots = j.fetch_shots(limit=10)
        assert len(shots) >= 1
        assert shots[0]["species_label"] == "progressive_boss"
        assert shots[0]["los_ricochet"] == 1  # banked around the foreground blocker!
        assert shots[0]["etk_s"] is not None

    # Verify focus-loss guard pauses firing when hooked_hwnd is unfocused.
    unfocused_clicks: list[tuple[float, float]] = []
    runner_unfocused = ContinuousSessionRunner(
        anchor_balance=2000.0,
        goal_balance=4000.0,
        profile=get_default_profile(),
        boxes=SavedBoxes(seat_index=1),
        window_rect=(0, 0, 1360, 767),
        hooked_hwnd=12345,
        focus_check_fn=lambda _hwnd: (False, None),
        auto_sync_balance=False,
        jackpot_ocr_enabled=False,
        max_seconds=0.2,
        journal_path=tmp_path / "unfocused.db",
        history_db_path=tmp_path / "history2.db",
        debrief_path=tmp_path / "debrief2.md",
        learned_params_path=tmp_path / "learned2.json",
        capturer_factory=lambda _dxgi: _FakeCapturer(),  # type: ignore[return-value]
        detector=_BlockedBossDetector(),
        click_fn=lambda x, y: unfocused_clicks.append((x, y)) or True,
    )
    runner_unfocused.start()
    assert runner_unfocused.join(timeout=3.0)
    assert runner_unfocused.get_snapshot().shots_fired == 0
    assert runner_unfocused.get_snapshot().scene_state == SceneState.WINDOW_UNFOCUSED.value
    assert unfocused_clicks == []

    # Verify deterministic offline replay harness exercises every new upgrade cleanly.
    report = run_synthetic_replay(table_name="Dragon Fury: Golden Toad", frames=90)
    assert report.shots_fired >= 6
    assert report.ricochet_saves >= 1
    assert report.etk_aborts >= 1
    assert report.vulture_shots >= 1
    assert report.aoe_shots >= 1
    assert report.occlusion_coasted_frames >= 4


def test_runner_ocr_stale_disarm_and_bet_badge_sync(tmp_path: Path) -> None:
    class _VaryingCapturer:
        backend = "mss"

        def __init__(self) -> None:
            self._idx = 0

        def grab(self, region: Any = None) -> np.ndarray:
            self._idx += 1
            return np.full((767, 1360, 3), 50 + (self._idx % 4) * 20, dtype=np.uint8)

        def close(self) -> None:
            pass

    class _AbstainingOcr:
        def read_frame(self, frame: Any, roi: Any, timestamp: float = 0.0) -> BalanceRead:
            return BalanceRead(
                value=None,
                raw_text="",
                confidence=0.1,
                runner_up_margin=0.0,
                abstained=True,
                abstain_reason="LOW_CONFIDENCE",
            )

    runner = ContinuousSessionRunner(
        anchor_balance=2000.0,
        goal_balance=4000.0,
        profile=get_default_profile(),
        boxes=SavedBoxes(seat_index=1),
        window_rect=(0, 0, 1360, 767),
        auto_sync_balance=True,
        jackpot_ocr_enabled=False,
        ocr_stale_timeout_s=0.35,
        max_seconds=2.5,
        journal_path=tmp_path / "stale.db",
        history_db_path=tmp_path / "stale_hist.db",
        debrief_path=tmp_path / "stale_debrief.md",
        learned_params_path=tmp_path / "stale_learned.json",
        capturer_factory=lambda _dxgi: _VaryingCapturer(),  # type: ignore[return-value]
        ocr=_AbstainingOcr(),
        detector=OnnxFishDetector(),
        click_fn=lambda _x, _y: True,
    )
    runner.start()
    assert runner.join(timeout=4.0)
    snap = runner.get_snapshot()
    assert snap.stop_reason == SceneState.OCR_STALE.value
    assert snap.scene_state == SceneState.OCR_STALE.value
    assert snap.state == SessionState.Disarmed.value


def test_gui_new_settings_controls_box_preservation_and_hud_tokens(tmp_path: Path) -> None:
    import tkinter as tk
    from harness.app_gui import JoeFishApp

    try:
        root = tk.Tk()
        root.withdraw()
    except tk.TclError:
        pytest.skip("Tk display unavailable")

    boxes_path = tmp_path / "boxes.json"
    app = JoeFishApp(
        boxes_path=boxes_path,
        templates_path=tmp_path / "templates.json",
        root=root,
    )
    try:
        assert app.smooth_cursor_var.get() is True
        assert app.async_input_var.get() is True

        # Save custom turret/lock-on/badge coordinates and verify seat cycling preserves them.
        app.boxes = SavedBoxes(
            seat_index=1,
            bet_up_origin=(410, 710),
            bet_down_origin=(270, 710),
            bet_badge_roi=(320, 700, 380, 725),
            lock_on_origin=(460, 710),
        )
        app.box_store.save(app.boxes)
        app.on_seat_cycle_clicked()
        assert app.boxes.seat_index == 2
        assert app.boxes.bet_up_origin == (410, 710)
        assert app.boxes.bet_down_origin == (270, 710)
        assert app.boxes.bet_badge_roi == (320, 700, 380, 725)
        assert app.boxes.lock_on_origin == (460, 710)

        dlg = app.open_settings_modal()
        root.update_idletasks()
        assert dlg.winfo_exists()

        hud_text = str(app.info_text.cget("text"))
        for token in ("STATE:", "ARCH:", "WEAPONS:", "AOE:", "SCENE:", "MSG:"):
            assert token in hud_text
        dlg.destroy()
    finally:
        app.close()


def test_audit_regression_fixes_kalman_onnx_aoe_bottom_wall_and_reanchor(tmp_path: Path) -> None:
    # 1. KalmanTargetTracker: a 1-frame-old missed track MUST still increment missed_frames
    #    even when >=2 new unmatched detections spawn on the same frame.
    tracker = KalmanTargetTracker(max_missed_frames=1, max_targets=10)
    t_initial = TargetState(1, 100.0, 100.0, 0.0, 0.0, 2.0, width=30.0, height=20.0)
    t_keep = TargetState(2, 500.0, 100.0, 0.0, 0.0, 2.0, width=30.0, height=20.0)
    out1 = tracker.update([t_initial, t_keep], timestamp=1.0)
    assert len(out1) == 2
    initial_tid = next(t.target_id for t in out1 if abs(t.x - 100.0) < 5.0)

    # Frame 2: t_initial disappears while 2 brand-new distant targets spawn.
    t_new1 = TargetState(3, 900.0, 100.0, 0.0, 0.0, 2.0, width=30.0, height=20.0)
    t_new2 = TargetState(4, 900.0, 400.0, 0.0, 0.0, 2.0, width=30.0, height=20.0)
    out2 = tracker.update([t_keep, t_new1, t_new2], timestamp=1.033)
    missed_rec = next(t for t in out2 if t.target_id == initial_tid)
    assert missed_rec.missed_frames == 1

    # Frame 3: t_initial still absent -> exceeds max_missed_frames=1 and expires cleanly.
    out3 = tracker.update([t_keep, t_new1, t_new2], timestamp=1.066)
    assert all(t.target_id != initial_tid for t in out3)

    # 2. OnnxFishDetector._infer_onnx genuinely executes session, decodes YOLOv8 boxes, and applies NMS.
    class _FakeInput:
        name = "images"
        shape = [1, 3, 640, 640]

    class _FakeOnnxSession:
        def __init__(self) -> None:
            self.calls = 0

        def get_inputs(self) -> list[Any]:
            return [_FakeInput()]

        def run(self, _output_names: Any, _feeds: Any) -> list[np.ndarray]:
            self.calls += 1
            # End-to-end [N, 6]: two overlapping boss boxes (NMS keeps higher-conf) + one small fish.
            return [
                np.array(
                    [
                        [200.0, 200.0, 320.0, 300.0, 0.92, 8.0],
                        [204.0, 202.0, 322.0, 302.0, 0.78, 8.0],  # duplicate suppressed by NMS
                        [50.0, 50.0, 90.0, 80.0, 0.85, 0.0],
                    ],
                    dtype=np.float32,
                )
            ]

    det = OnnxFishDetector()
    fake_sess = _FakeOnnxSession()
    det._session = fake_sess
    det._backend = "onnx_kalman"
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    onnx_targets = det.detect(frame, timestamp=2.0)
    assert fake_sess.calls == 1
    assert len(onnx_targets) == 2  # NMS dropped overlapping duplicate

    # Also verify transposed YOLOv8 raw head shape (1, 4+10, 128).
    class _FakeYoloV8Session:
        def get_inputs(self) -> list[Any]:
            return [_FakeInput()]

        def run(self, _output_names: Any, _feeds: Any) -> list[np.ndarray]:
            out = np.zeros((1, 14, 128), dtype=np.float32)
            out[0, :4, 0] = [320.0, 240.0, 120.0, 100.0]
            out[0, 4 + 8, 0] = 0.91  # progressive_boss
            return [out]

    det2 = OnnxFishDetector()
    det2._session = _FakeYoloV8Session()
    det2._backend = "onnx_kalman"
    v8_targets = det2.detect(frame, timestamp=2.0)
    assert len(v8_targets) == 1
    assert v8_targets[0].is_boss is True

    # 3. AoeClusterSolver.best_splash_point must NOT let EV-centroid pull aim out of range of target 2.
    aoe_targets = [
        TargetState(1, 100.0, 300.0, 0.0, 0.0, 10.0),
        TargetState(2, 290.0, 300.0, 0.0, 0.0, 1.0),
    ]
    sol = AoeClusterSolver.best_splash_point(aoe_targets, splash_radius_px=100.0)
    assert sol is not None
    assert sol.covered_count == 2
    assert math.isclose(sol.total_ev, 11.0, abs_tol=1e-4)
    for t in aoe_targets:
        assert math.hypot(t.x - sol.aim_x, t.y - sol.aim_y) <= 100.0 + 1e-3

    # 4. BallisticsSolver.solve_bounce_candidates supports bottom wall for top Seat #3 (shooting down).
    bounds = (40.0, 90.0, 1320.0, 600.0)
    solver = BallisticsSolver(projectile_speed_px_s=1200.0, max_bounces=1)
    top_seat_turret = (340.0, 95.0)
    low_target = TargetState(1, 340.0, 520.0, 0.0, 0.0, 8.0, is_boss=True)
    bounces = solver.solve_bounce_candidates(
        top_seat_turret[0], top_seat_turret[1], low_target, rtt_ms=0.0, bounds=bounds
    )
    walls = [w for w, _, _, _ in bounces]
    assert "bottom" in walls

    # 5. ContinuousSessionRunner._reanchor_boxes_for_rect translates/scales custom calibrated ROIs.
    runner = ContinuousSessionRunner(
        anchor_balance=2000.0,
        goal_balance=4000.0,
        window_rect=(0, 0, 1000, 500),
        boxes=SavedBoxes(
            seat_index=1,
            balance_roi=(40, 400, 140, 440),
            bet_up_origin=(300, 460),
            lock_on_origin=(360, 460),
        ),
        journal_path=tmp_path / "r.db",
        history_db_path=tmp_path / "h.db",
        debrief_path=tmp_path / "d.md",
        learned_params_path=tmp_path / "l.json",
    )
    runner._reanchor_boxes_for_rect((0, 0, 1000, 500), (100, 50, 2100, 1050))
    assert runner.boxes.balance_roi == (180, 850, 380, 930)
    assert runner.boxes.bet_up_origin == (700, 970)
    assert runner.boxes.lock_on_origin == (820, 970)
