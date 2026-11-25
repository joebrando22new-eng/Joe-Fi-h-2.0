"""Adversarial concurrency, physics accuracy, resilience, and hot-path performance tests."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

import numpy as np
import pytest

from harness.live_loop import ContinuousSessionRunner, _PendingShotLedger
from harness.types import BalanceRead, SessionState, TargetState
from predict.ballistics import BallisticsSolver
from safety.provenance import ConfigVerificationError, load_and_verify_config
from safety.session_fsm import JoeFishSessionFsm
from vision.box_store import PersistedBoxStore, SavedBoxes
from vision.live_vision import LiveGoldChannelOcr, MotionTargetDetector
from vision.template_calibrator import DigitTemplateCalibrator


REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers for synthetic HUD crops & moving playfields
# ---------------------------------------------------------------------------


def _draw_7seg_digit(canvas: np.ndarray, x0: int, y0: int, digit: str) -> None:
    """Render a crisp 16x12 bright-white 7-segment digit onto a BGR canvas."""
    segs = {
        "0": "abcdef",
        "1": "bc",
        "2": "abged",
        "3": "abgcd",
        "4": "fgbc",
        "5": "afgcd",
        "6": "afgecd",
        "7": "abc",
        "8": "abcdefg",
        "9": "abfgcd",
    }[digit]
    white = (245, 245, 245)
    if "a" in segs:
        canvas[y0 : y0 + 2, x0 + 1 : x0 + 11] = white
    if "b" in segs:
        canvas[y0 + 1 : y0 + 8, x0 + 10 : x0 + 12] = white
    if "c" in segs:
        canvas[y0 + 8 : y0 + 15, x0 + 10 : x0 + 12] = white
    if "d" in segs:
        canvas[y0 + 14 : y0 + 16, x0 + 1 : x0 + 11] = white
    if "e" in segs:
        canvas[y0 + 8 : y0 + 15, x0 : x0 + 2] = white
    if "f" in segs:
        canvas[y0 + 1 : y0 + 8, x0 : x0 + 2] = white
    if "g" in segs:
        canvas[y0 + 7 : y0 + 9, x0 + 1 : x0 + 11] = white


def _render_white_number(text: str) -> np.ndarray:
    canvas = np.full((28, max(32, len(text) * 16 + 12), 3), (25, 20, 15), dtype=np.uint8)
    x = 6
    for ch in text:
        if ch == ",":
            canvas[19:23, x + 2 : x + 5] = (245, 245, 245)
            x += 8
        else:
            _draw_7seg_digit(canvas, x, 6, ch)
            x += 16
    return canvas


def _simulate_1bounce_miss_px(
    *,
    origin: tuple[float, float],
    target: TargetState,
    bounds: tuple[float, float, float, float],
    rtt_ms: float,
    speed: float = 1200.0,
) -> float:
    """Propagate a real projectile off the solved wall point and measure exact impact distance."""
    solver = BallisticsSolver(projectile_speed_px_s=speed, max_bounces=1)
    aim = solver.solve_intercept(
        origin[0],
        origin[1],
        target,
        rtt_ms=rtt_ms,
        bounds=bounds,
        prefer_ricochet=True,
    )
    tau = rtt_ms / 1000.0
    x1, y1, x2, y2 = bounds

    # Segment 1: origin -> wall aim point
    dx1 = aim.x - origin[0]
    dy1 = aim.y - origin[1]
    d1 = math.hypot(dx1, dy1)
    t1 = d1 / speed
    ux, uy = dx1 / d1, dy1 / d1

    # Reflect direction across whichever wall was hit
    if abs(aim.x - x1) < 1e-4 or abs(aim.x - x2) < 1e-4:
        rx, ry = -ux, uy
    elif abs(aim.y - y1) < 1e-4:
        rx, ry = ux, -uy
    else:
        raise AssertionError(f"Expected aim point on left/right/top wall, got {aim}")

    # Solve exact total flight time t_total where target trajectory intersects reflected ray
    px0 = target.x + target.vx * tau
    py0 = target.y + target.vy * tau
    # Check closest distance between reflected projectile and target over t2 in [0, 3s]
    # Exact analytical t2 minimizing ||(aim + r * speed * t2) - (p0 + v * (t1 + t2))||^2
    ax = aim.x - (px0 + target.vx * t1)
    ay = aim.y - (py0 + target.vy * t1)
    bx = rx * speed - target.vx
    by = ry * speed - target.vy
    denom = bx * bx + by * by
    t2 = max(0.0, -(ax * bx + ay * by) / denom) if denom > 1e-12 else 0.0
    proj_x = aim.x + rx * speed * t2
    proj_y = aim.y + ry * speed * t2
    tgt_x = px0 + target.vx * (t1 + t2)
    tgt_y = py0 + target.vy * (t1 + t2)
    return math.hypot(proj_x - tgt_x, proj_y - tgt_y)


# ---------------------------------------------------------------------------
# 1. Multi-threaded FSM E-stop race stress test
# ---------------------------------------------------------------------------


def test_fsm_multithreaded_estop_latch_never_allows_firing() -> None:
    fsm = JoeFishSessionFsm()
    assert fsm.transition(SessionState.Finding, "find")
    assert fsm.transition(SessionState.ProofShot, "proof")
    assert fsm.transition(SessionState.Verifying, "verify")
    assert fsm.transition(SessionState.Armed, "initial_arm")
    violations: list[str] = []
    stop_workers = threading.Event()

    def attacker() -> None:
        for _ in range(500):
            if stop_workers.is_set():
                break
            fsm.transition(SessionState.Firing, "attempt_fire")
            if fsm.estop_event.is_set() and fsm.is_firing_allowed:
                violations.append("firing_allowed_while_estop_set")

    threads = [threading.Thread(target=attacker) for _ in range(4)]
    for t in threads:
        t.start()

    time.sleep(0.005)
    fsm.trigger_emergency_stop("RACE_STRESS_ESC")

    # While latched, hammer 1,000 more Armed/Firing transition attempts; every single one must be refused.
    for _ in range(500):
        assert fsm.transition(SessionState.Armed, "post_estop_arm") is False
        assert fsm.transition(SessionState.Firing, "post_estop_fire") is False
        assert not fsm.is_firing_allowed
        assert not fsm.is_armed

    stop_workers.set()
    for t in threads:
        t.join(timeout=3.0)

    assert not violations
    assert fsm.estop_event.is_set()
    assert fsm.state == SessionState.Disarmed
    assert not fsm.is_firing_allowed


# ---------------------------------------------------------------------------
# 2. Multi-threaded PersistedBoxStore concurrency + PermissionError retry
# ---------------------------------------------------------------------------


def test_persisted_box_store_concurrent_writes_and_permission_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_path = tmp_path / "boxes.json"
    store = PersistedBoxStore(store_path)
    errors: list[Exception] = []

    def writer(worker_id: int) -> None:
        try:
            for step in range(20):
                boxes = SavedBoxes(
                    seat_index=(worker_id % 4) + 1,
                    balance_roi=(10 + step, 20, 120 + step, 60),
                    jackpot_roi=(200, 10, 400, 50),
                    turret_origin=(300 + worker_id * 10, 680),
                    playfield_roi=(50, 90, 1250, 620),
                )
                store.save(boxes, key=f"table_{worker_id}")
                loaded = store.load(key=f"table_{worker_id}")
                assert loaded.seat_index == boxes.seat_index
        except Exception as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(idx,)) for idx in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert not errors
    # Zero leftover .tmp files
    assert list(tmp_path.glob("*.tmp")) == []
    # Every worker key is intact and valid JSON
    raw = json.loads(store_path.read_text(encoding="utf-8"))
    assert set(raw["tables"].keys()) == {"table_0", "table_1", "table_2", "table_3"}

    # Verify Windows transient PermissionError retry succeeds on 3rd attempt
    real_replace = os.replace
    attempts = {"count": 0}

    def flaky_replace(src: Any, dst: Any) -> None:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise PermissionError("simulated antivirus lock")
        real_replace(src, dst)

    monkeypatch.setattr("vision.box_store.os.replace", flaky_replace)
    store.save(SavedBoxes(seat_index=2, balance_roi=(1, 2, 30, 40)))
    assert attempts["count"] == 3
    assert list(tmp_path.glob("*.tmp")) == []


# ---------------------------------------------------------------------------
# 3. Exact moving-target 1-bounce ricochet physics across left/right/top walls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "origin,target",
    [
        # Left wall ricochet with moving target
        ((500.0, 640.0), TargetState(target_id=1, x=120.0, y=300.0, vx=160.0, vy=-75.0, ev_score=10.0)),
        # Right wall ricochet with moving target
        ((600.0, 640.0), TargetState(target_id=2, x=1180.0, y=320.0, vx=-180.0, vy=-60.0, ev_score=10.0)),
        # Top wall ricochet with moving target
        ((640.0, 640.0), TargetState(target_id=3, x=660.0, y=130.0, vx=210.0, vy=55.0, ev_score=10.0)),
    ],
)
def test_ballistics_1bounce_moving_target_exact_impact(
    origin: tuple[float, float], target: TargetState
) -> None:
    bounds = (40.0, 90.0, 1320.0, 640.0)
    miss_px = _simulate_1bounce_miss_px(
        origin=origin,
        target=target,
        bounds=bounds,
        rtt_ms=60.0,
        speed=1200.0,
    )
    assert miss_px < 1e-4, f"1-bounce moving-target miss {miss_px:.6f}px exceeded 1e-4px"


# ---------------------------------------------------------------------------
# 4. _PendingShotLedger multi-shot burst, break-even timeout, and RTT guard
# ---------------------------------------------------------------------------


def test_pending_shot_ledger_burst_breakeven_and_stale_rtt() -> None:
    ledger = _PendingShotLedger()
    ledger.record_dispatch(ts=10.0, stake=5.0, balance_before=1000.0)
    ledger.record_dispatch(ts=10.2, stake=5.0, balance_before=1000.0)
    ledger.record_dispatch(ts=10.4, stake=10.0, balance_before=1000.0)

    # Unchanged balance before 1.2s timeout does not settle prematurely
    assert ledger.try_settle(new_balance=1000.0, now=10.8) is None

    # Balance delta settles entire 20.0 wager burst and returns RTT timestamp
    settled = ledger.try_settle(new_balance=1030.0, now=10.7)
    assert settled is not None
    wager, payout, shots, rtt_ts = settled
    assert wager == pytest.approx(20.0)
    assert payout == pytest.approx(50.0)
    assert shots == 3
    assert rtt_ts == pytest.approx(10.0)
    assert not ledger.has_pending

    # Break-even timeout settles with payout == wager and rtt_ts == None
    ledger.record_dispatch(ts=20.0, stake=5.0, balance_before=1030.0)
    settled_be = ledger.try_settle(new_balance=1030.0, now=21.5)
    assert settled_be is not None
    assert settled_be == (5.0, 5.0, 1, None)

    # Stale visible delta (> 1.0s) settles money accurately but refuses to poison RTT
    ledger.record_dispatch(ts=30.0, stake=5.0, balance_before=1030.0)
    settled_stale = ledger.try_settle(new_balance=1025.0, now=31.5)
    assert settled_stale is not None
    assert settled_stale == (5.0, 0.0, 1, None)


# ---------------------------------------------------------------------------
# 5, 6, 7. Continuous runner: 30 FPS tracking, WORKER_ERROR, CAPTURE_LOST
# ---------------------------------------------------------------------------


class _FakeCapturer:
    def __init__(self, frames: list[np.ndarray | None] | None = None, *, fail_all: bool = False) -> None:
        self.backend = "mss"
        self._frames = frames or []
        self._idx = 0
        self._fail_all = fail_all

    def grab(self, region: tuple[int, int, int, int] | None = None) -> np.ndarray | None:
        if self._fail_all:
            return None
        if not self._frames:
            return np.zeros((767, 1360, 3), dtype=np.uint8)
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame

    def close(self) -> None:
        return None


class _ConstantOcr:
    def __init__(self, balance: float = 1000.0) -> None:
        self._balance = balance

    def read_frame(
        self,
        frame: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        timestamp: float | None = None,
    ) -> BalanceRead:
        return BalanceRead(
            value=self._balance,
            raw_text=str(int(self._balance)),
            confidence=0.95,
            runner_up_margin=0.20,
            abstained=False,
        )


def test_continuous_runner_tracks_targets_every_frame_even_between_shots(tmp_path: Path) -> None:
    detect_calls = {"count": 0}
    clicks: list[tuple[float, float]] = []

    class _CountingDetector:
        def detect(
            self,
            frame: np.ndarray,
            roi: tuple[int, int, int, int],
            *,
            timestamp: float | None = None,
        ) -> list[TargetState]:
            detect_calls["count"] += 1
            return [TargetState(target_id=1, x=500.0, y=300.0, vx=40.0, vy=0.0, ev_score=10.0)]

    frames = [np.full((767, 1360, 3), idx % 200, dtype=np.uint8) for idx in range(25)]
    runner = ContinuousSessionRunner(
        anchor_balance=1000.0,
        goal_balance=1500.0,
        config_path=REPO_ROOT / "config" / "joefish_v2.json",
        root=REPO_ROOT,
        learned_params_path=tmp_path / "learned.json",
        templates_path=tmp_path / "templates.json",
        boxes_path=tmp_path / "boxes.json",
        journal_path=tmp_path / "session.db",
        history_db_path=tmp_path / "history.db",
        debrief_path=tmp_path / "debrief.md",
        capturer_factory=lambda _use_dxgi: _FakeCapturer(frames),
        ocr=_ConstantOcr(1000.0),
        detector=_CountingDetector(),
        click_fn=lambda x, y: (clicks.append((x, y)) or True),
        max_seconds=0.35,
        jackpot_ocr_enabled=False,
    )
    runner.start()
    assert runner.join(timeout=5.0)
    # Continuous tracking must run substantially more often than fired shots
    assert detect_calls["count"] >= 5
    assert detect_calls["count"] > len(clicks)


def test_continuous_runner_worker_error_fails_closed_and_writes_debrief(tmp_path: Path) -> None:
    class _ExplodingDetector:
        def detect(
            self,
            frame: np.ndarray,
            roi: tuple[int, int, int, int],
            *,
            timestamp: float | None = None,
        ) -> list[TargetState]:
            raise ValueError("synthetic detector crash")

    journal_path = tmp_path / "session.db"
    debrief_path = tmp_path / "debrief.md"
    runner = ContinuousSessionRunner(
        anchor_balance=1000.0,
        goal_balance=1500.0,
        config_path=REPO_ROOT / "config" / "joefish_v2.json",
        root=REPO_ROOT,
        learned_params_path=tmp_path / "learned.json",
        templates_path=tmp_path / "templates.json",
        boxes_path=tmp_path / "boxes.json",
        journal_path=journal_path,
        history_db_path=tmp_path / "history.db",
        debrief_path=debrief_path,
        capturer_factory=lambda _use_dxgi: _FakeCapturer(),
        ocr=_ConstantOcr(1000.0),
        detector=_ExplodingDetector(),
        click_fn=lambda _x, _y: True,
        max_seconds=2.0,
        jackpot_ocr_enabled=False,
    )
    runner.start()
    assert runner.join(timeout=5.0)

    assert runner.get_snapshot().stop_reason == "WORKER_ERROR:ValueError"
    assert runner.fsm.state == SessionState.Refused
    assert debrief_path.is_file()
    assert "WORKER_ERROR:ValueError" in debrief_path.read_text(encoding="utf-8")

    conn = sqlite3.connect(journal_path)
    try:
        rows = conn.execute("SELECT event_type FROM events WHERE event_type = 'WORKER_ERROR'").fetchall()
        assert len(rows) == 1
    finally:
        conn.close()


def test_continuous_runner_capture_lost_disarms_cleanly(tmp_path: Path) -> None:
    debrief_path = tmp_path / "debrief.md"
    runner = ContinuousSessionRunner(
        anchor_balance=1000.0,
        goal_balance=1500.0,
        config_path=REPO_ROOT / "config" / "joefish_v2.json",
        root=REPO_ROOT,
        learned_params_path=tmp_path / "learned.json",
        templates_path=tmp_path / "templates.json",
        boxes_path=tmp_path / "boxes.json",
        journal_path=tmp_path / "session.db",
        history_db_path=tmp_path / "history.db",
        debrief_path=debrief_path,
        capturer_factory=lambda _use_dxgi: _FakeCapturer(fail_all=True),
        ocr=_ConstantOcr(1000.0),
        detector=MotionTargetDetector(),
        click_fn=lambda _x, _y: True,
        capture_lost_timeout_s=0.15,
        max_seconds=2.0,
        jackpot_ocr_enabled=False,
    )
    runner.start()
    assert runner.join(timeout=5.0)

    assert runner.get_snapshot().stop_reason == "CAPTURE_LOST"
    assert runner.fsm.state == SessionState.Disarmed
    assert debrief_path.is_file()
    assert "CAPTURE_LOST" in debrief_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 8. safety/provenance.py fail-closed checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        {"require_server_and_room_match": True, "table_fingerprint": "   "},
        {"require_server_and_room_match": True, "room_name": ""},
        {"target_profit": 0.0},
        {"target_profit": -50.0},
        {"cusum_threshold_h": 0.0},
        {"cusum_drift_slack": -0.01},
    ],
)
def test_provenance_rejects_empty_identity_and_invalid_bounds(
    tmp_path: Path, override: dict[str, Any]
) -> None:
    base = json.loads((REPO_ROOT / "config" / "joefish_v2.json").read_text(encoding="utf-8"))
    base.update(override)
    cfg_path = tmp_path / "bad_cfg.json"
    cfg_path.write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(ConfigVerificationError):
        load_and_verify_config(cfg_path)


# ---------------------------------------------------------------------------
# 9. Hot-path performance regression gates
# ---------------------------------------------------------------------------


def test_hot_path_ocr_and_motion_detector_latency_budget(tmp_path: Path) -> None:
    # Build full 120-template bank (12 samples x 10 digits)
    cal = DigitTemplateCalibrator(path=tmp_path / "templates.json", max_per_digit=12)
    for d in "0123456789":
        crop = _render_white_number(d)
        for _ in range(12):
            cal.add_confirmed_crop(crop, d)

    ocr = LiveGoldChannelOcr(templates=cal)
    sample_crop = _render_white_number("19,728")

    # Warm-up template matrix cache
    first = ocr.read_balance(sample_crop)
    assert first.is_valid and first.value == 19728.0

    t0 = time.perf_counter()
    for _ in range(50):
        res = ocr.read_balance(sample_crop)
        assert res.is_valid and res.value == 19728.0
    ocr_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    assert ocr_ms < 5.0, f"LiveGoldChannelOcr regressed to {ocr_ms:.2f} ms/read (budget < 5.0 ms)"

    # 1360x767 playfield with 8 moving sprites
    detector = MotionTargetDetector()
    roi = (40, 90, 1320, 600)
    frames: list[np.ndarray] = []
    for fidx in range(12):
        frame = np.full((767, 1360, 3), (30, 50, 70), dtype=np.uint8)
        for s in range(8):
            cx = 150 + s * 130 + fidx * 12
            cy = 180 + (s % 3) * 120
            frame[cy : cy + 36, cx : cx + 48] = (230, 210, 80)
        frames.append(frame)

    detector.detect(frames[0], roi)  # prime prev frame
    t1 = time.perf_counter()
    for frame in frames[1:]:
        targets = detector.detect(frame, roi)
        assert len(targets) >= 6
    det_ms = (time.perf_counter() - t1) * 1000.0 / (len(frames) - 1)
    assert det_ms < 6.0, f"MotionTargetDetector regressed to {det_ms:.2f} ms/frame (budget < 6.0 ms)"
