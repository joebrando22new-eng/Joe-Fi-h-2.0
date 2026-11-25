"""Offline tests for CUSUM, PersistedBoxStore, HumanPacingScheduler, and ContinuousSessionRunner."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from capture.dxgi import FrameCapturer
from config.profiles import get_default_profile
from harness.live_loop import ContinuousSessionRunner
from harness.types import BalanceRead, SessionState, TargetState
from policy.cusum import PageHinkleyCusum
from policy.pacing import HumanPacingScheduler
from safety.session_fsm import JoeFishSessionFsm
from telemetry.history_store import CusumLogRecord, PersistentHistoryStore
from vision.box_store import PersistedBoxStore, SavedBoxes


REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeMssBackend:
    """Offline in-memory screen source returning synthetic BGR frames without touching display."""

    def __init__(self) -> None:
        self.monitors = [
            {"left": 0, "top": 0, "width": 640, "height": 360},
            {"left": 0, "top": 0, "width": 640, "height": 360},
        ]
        self.closed = False

    def grab(self, monitor: dict[str, int]) -> np.ndarray:
        w = int(monitor["width"])
        h = int(monitor["height"])
        return np.full((h, w, 4), (40, 30, 20, 255), dtype=np.uint8)

    def close(self) -> None:
        self.closed = True


class _FakeOcr:
    """Offline OCR double advancing balance to goal after simulated shots."""

    def __init__(self, *, clicks_ref: list[tuple[float, float]], target_shots: int, goal_balance: float) -> None:
        self._clicks_ref = clicks_ref
        self._target_shots = target_shots
        self._goal_balance = goal_balance

    def read_frame(
        self,
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        timestamp: float | None = None,
        source: str = "ocr",
    ) -> BalanceRead:
        ts = time.monotonic() if timestamp is None else float(timestamp)
        if source == "jackpot_ocr":
            return BalanceRead(
                value=8888.0,
                raw_text="8888",
                confidence=0.96,
                runner_up_margin=0.18,
                abstained=False,
                has_decimal=False,
                timestamp=ts,
                source="jackpot_ocr",
            )
        val = self._goal_balance if len(self._clicks_ref) >= self._target_shots else 1000.0
        return BalanceRead(
            value=val,
            raw_text=str(int(val)),
            confidence=0.95,
            runner_up_margin=0.15,
            abstained=False,
            has_decimal=False,
            timestamp=ts,
            source=source,
        )


class _FakeDetector:
    """Offline detector emitting a high-EV moving target inside playfield_roi."""

    def detect(
        self,
        frame_bgr: np.ndarray,
        playfield_roi: tuple[int, int, int, int] | None = None,
        *,
        timestamp: float | None = None,
    ) -> list[TargetState]:
        ts = time.monotonic() if timestamp is None else float(timestamp)
        return [
            TargetState(
                target_id=1,
                x=320.0,
                y=180.0,
                vx=35.0,
                vy=-5.0,
                ev_score=5.0,
                width=40.0,
                height=32.0,
                confidence=0.95,
                timestamp=ts,
                track_age_frames=4,
            )
        ]


def test_1_cusum_single_miss_stability_and_hot_transition() -> None:
    """Windowed PageHinkleyCusum stays NEUTRAL on 1 miss and flips HOT on sustained wins."""
    cusum = PageHinkleyCusum(
        h=0.10,
        drift_slack=0.05,
        min_samples=30,
        batch_window=10,
        expected_rtp=0.94,
    )
    for _ in range(30):
        cusum.update(0.94)
    assert cusum.phase == "NEUTRAL"

    # Single miss must NOT cause phase thrashing
    cusum.update(0.0)
    assert cusum.phase == "NEUTRAL"
    assert 0.5 <= cusum.multiplier <= 1.5

    # Sustained wins flip cleanly to HOT
    for _ in range(15):
        cusum.update(2.2)
    assert cusum.phase == "HOT"
    assert 1.0 < cusum.multiplier <= 1.5


def test_2_persisted_box_store_atomic_roundtrip_no_tmp(tmp_path: Path) -> None:
    """PersistedBoxStore writes and reloads SavedBoxes atomically with no lingering .tmp."""
    boxes_file = tmp_path / "boxes.json"
    store = PersistedBoxStore(boxes_file)
    expected = SavedBoxes(
        seat_index=3,
        balance_roi=(38, 14, 256, 72),
        jackpot_roi=(461, 7, 819, 65),
        turret_origin=(320, 58),
        playfield_roi=(12, 76, 1268, 708),
    )
    store.save(expected)
    assert boxes_file.is_file()
    assert not boxes_file.with_name(f"{boxes_file.name}.tmp").exists()
    assert store.load() == expected


def test_3_human_pacing_scheduler_break_and_auto_resume() -> None:
    """HumanPacingScheduler triggers a scheduled break and automatically resumes active play."""
    sched = HumanPacingScheduler(seed=123, start_ts=0.0)
    play_dec = sched.evaluate(200.0, now=10.0)
    assert play_dec.should_rest is False
    assert play_dec.reason == "PLAY"
    assert 200.0 * 0.82 <= play_dec.jittered_interval_ms <= 200.0 * 1.18

    # Jump to full break window -> triggers FULL_BREAK (2-5m)
    break_t = sched.next_full_break_ts
    brk = sched.evaluate(200.0, now=break_t)
    assert brk.should_rest is True
    assert brk.reason == "FULL_BREAK"
    assert 120.0 <= brk.rest_remaining_s <= 300.0

    # After full break elapses -> automatically resumes PLAY
    resumed = sched.evaluate(200.0, now=break_t + brk.rest_remaining_s + 0.5)
    assert resumed.should_rest is False
    assert resumed.reason == "PLAY"
    assert resumed.rest_remaining_s == 0.0


def test_4_continuous_runner_hot_preplay_target_profit_and_debrief(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Seeded HOT Pre-Play Q-Sum -> simulated shots -> TARGET_PROFIT_REACHED -> disarmed + debrief."""
    monkeypatch.chdir(tmp_path)
    profile = get_default_profile()

    # Seed a fresh HOT CUSUM record into SQLite history before launching the runner
    history_db = tmp_path / "telemetry" / "joefish_history.db"
    hist = PersistentHistoryStore(history_db)
    hist.log_cusum(
        CusumLogRecord(
            table_fingerprint=profile.table_fingerprint,
            room_name=profile.room_name,
            cusum_pos=0.35,
            cusum_neg=0.0,
            phase="HOT",
            multiplier=1.40,
            sample_count=50,
            batch_mean=1.45,
            ts_utc=time.time(),
        )
    )
    hist.close()

    simulated_clicks: list[tuple[float, float]] = []

    def _fake_click(x: float, y: float) -> bool:
        simulated_clicks.append((x, y))
        return True

    fake_mss = _FakeMssBackend()
    fsm = JoeFishSessionFsm()
    runner = ContinuousSessionRunner(
        anchor_balance=1000.0,
        goal_balance=2000.0,
        config_path=REPO_ROOT / "config" / "joefish_v2.json",
        profile=profile,
        boxes=SavedBoxes(seat_index=1, playfield_roi=(0, 0, 640, 360)),
        window_rect=(0, 0, 640, 360),
        fsm=fsm,
        dry_run=False,
        auto_tune=False,
        use_dxgi=False,
        jackpot_ocr_enabled=True,
        auto_sync_balance=True,
        root=REPO_ROOT,
        learned_params_path=tmp_path / "config" / "learned_params.json",
        templates_path=tmp_path / "telemetry" / "templates" / "session_templates.json",
        boxes_path=tmp_path / "config" / "boxes.json",
        journal_path=tmp_path / "telemetry" / "live_session" / "session.db",
        history_db_path=history_db,
        debrief_path=tmp_path / "telemetry" / "live_session" / "session_debrief.md",
        capturer_factory=lambda _dxgi: FrameCapturer(use_dxgi=False, _mss_factory=lambda: fake_mss),
        click_fn=_fake_click,
        ocr=_FakeOcr(clicks_ref=simulated_clicks, target_shots=2, goal_balance=2000.0),
        detector=_FakeDetector(),
        max_seconds=5.0,
    )

    runner.start()
    deadline = time.monotonic() + 5.0
    while runner.is_running and time.monotonic() < deadline:
        time.sleep(0.03)

    assert not runner.is_running
    snap = runner.get_snapshot()
    assert snap.preplay_phase == "HOT"
    assert snap.shots_fired >= 2
    assert len(simulated_clicks) >= 2
    assert snap.stop_reason == "TARGET_PROFIT_REACHED"
    assert fsm.state == SessionState.Disarmed

    debrief_file = tmp_path / "telemetry" / "live_session" / "session_debrief.md"
    assert debrief_file.is_file()
    debrief_text = debrief_file.read_text(encoding="utf-8")
    assert "TARGET_PROFIT_REACHED" in debrief_text
    assert "2000.00" in debrief_text
    assert "8888.00" in debrief_text


def test_5_runner_stop_esc_emergency_stop_latches_fsm_immediately(tmp_path: Path) -> None:
    """runner.stop('ESC_EMERGENCY_STOP') latches the atomic FSM E-stop Event and halts immediately."""
    fake_mss = _FakeMssBackend()
    simulated_clicks: list[tuple[float, float]] = []
    fsm = JoeFishSessionFsm()

    runner = ContinuousSessionRunner(
        anchor_balance=1000.0,
        goal_balance=2000.0,
        config_path=REPO_ROOT / "config" / "joefish_v2.json",
        boxes=SavedBoxes(seat_index=1, playfield_roi=(0, 0, 640, 360)),
        window_rect=(0, 0, 640, 360),
        fsm=fsm,
        dry_run=False,
        use_dxgi=False,
        jackpot_ocr_enabled=False,
        auto_sync_balance=False,
        root=REPO_ROOT,
        learned_params_path=tmp_path / "learned_params.json",
        templates_path=tmp_path / "templates.json",
        boxes_path=tmp_path / "boxes.json",
        journal_path=tmp_path / "session.db",
        history_db_path=tmp_path / "history.db",
        debrief_path=tmp_path / "session_debrief.md",
        capturer_factory=lambda _dxgi: FrameCapturer(use_dxgi=False, _mss_factory=lambda: fake_mss),
        click_fn=lambda x, y: (simulated_clicks.append((x, y)) or True),
        detector=_FakeDetector(),
        max_seconds=30.0,
    )

    runner.start()
    # Wait briefly until worker enters active loop
    start_wait = time.monotonic() + 2.0
    while runner.get_snapshot().shots_fired < 1 and time.monotonic() < start_wait:
        time.sleep(0.02)

    t0 = time.monotonic()
    runner.stop("ESC_EMERGENCY_STOP")
    elapsed = time.monotonic() - t0

    assert not runner.is_running
    assert elapsed < 1.5
    assert fsm.is_estop_latched is True
    assert fsm.estop_event.is_set() is True
    assert fsm.state == SessionState.Disarmed
    assert fsm.transition(SessionState.Armed, "must stay blocked") is False
    assert fsm.transition(SessionState.Firing, "must stay blocked") is False
    assert runner.get_snapshot().stop_reason == "ESC_EMERGENCY_STOP"
