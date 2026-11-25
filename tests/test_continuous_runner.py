"""Offline tests for white-text Entries OCR, unbiased CUSUM, bet snapping, 4-tuple seat geometry, runner, and simulator."""

from __future__ import annotations

from pathlib import Path
import random
import time

import numpy as np

from budget.policy import BudgetPolicyEngine, DEFAULT_ALLOWED_BETS, snap_to_turret_bet
from capture.dxgi import FrameCapturer
from capture.window_hook import WindowHooker
from config.profiles import get_default_profile
from harness.live_loop import ContinuousSessionRunner
from harness.types import BalanceRead, SessionState, TargetState
from policy.cusum import PageHinkleyCusum
from policy.pacing import HumanPacingScheduler
from safety.session_fsm import JoeFishSessionFsm
from telemetry.history_store import CusumLogRecord, PersistentHistoryStore
from tools.sim_1000_real_tables import (
    moving_block_bootstrap,
    run_benchmark,
    simulate_model_h_table,
)
from vision.box_store import PersistedBoxStore, SavedBoxes
from vision.live_vision import (
    LiveGoldChannelOcr,
    isolate_entries_mask,
    isolate_grand_mask,
    segment_glyphs,
)
from vision.template_calibrator import DigitTemplateCalibrator


REPO_ROOT = Path(__file__).resolve().parent.parent


_WHITE_GLYPHS: dict[str, tuple[str, ...]] = {
    "0": (
        ".###.",
        "#...#",
        "#..##",
        "#.#.#",
        "##..#",
        "#...#",
        ".###.",
    ),
    "1": (
        "..#..",
        ".##..",
        "..#..",
        "..#..",
        "..#..",
        "..#..",
        ".###.",
    ),
    "2": (
        ".###.",
        "#...#",
        "....#",
        "..##.",
        ".#...",
        "#....",
        "#####",
    ),
    "3": (
        "####.",
        "....#",
        "....#",
        ".###.",
        "....#",
        "....#",
        "####.",
    ),
    "4": (
        "#...#",
        "#...#",
        "#...#",
        "#####",
        "....#",
        "....#",
        "....#",
    ),
    "5": (
        "#####",
        "#....",
        "####.",
        "....#",
        "....#",
        "#...#",
        ".###.",
    ),
    "6": (
        ".###.",
        "#....",
        "####.",
        "#...#",
        "#...#",
        "#...#",
        ".###.",
    ),
    "7": (
        "#####",
        "....#",
        "...#.",
        "..#..",
        ".#...",
        ".#...",
        ".#...",
    ),
    "8": (
        ".###.",
        "#...#",
        "#...#",
        ".###.",
        "#...#",
        "#...#",
        ".###.",
    ),
    "9": (
        ".###.",
        "#...#",
        "#...#",
        ".####",
        "....#",
        "...#.",
        ".##..",
    ),
    ",": (
        ".....",
        ".....",
        ".....",
        ".....",
        ".....",
        "..#..",
        ".##..",
    ),
}


def _render_white_pill_text(
    text: str,
    *,
    scale: int = 2,
    spacing: int = 4,
    pad: int = 6,
    fg_bgr: tuple[int, int, int] = (242, 245, 248),
    bg_bgr: tuple[int, int, int] = (45, 22, 18),
) -> np.ndarray:
    glyph_h = 7 * scale
    glyph_w = 5 * scale
    total_w = pad * 2 + len(text) * glyph_w + max(0, len(text) - 1) * spacing
    total_h = pad * 2 + glyph_h
    img = np.empty((total_h, total_w, 3), dtype=np.uint8)
    img[:, :] = bg_bgr
    x_cursor = pad
    for ch in text:
        for r_idx, row in enumerate(_WHITE_GLYPHS[ch]):
            for c_idx, cell in enumerate(row):
                if cell == "#":
                    y0 = pad + r_idx * scale
                    x0 = x_cursor + c_idx * scale
                    img[y0 : y0 + scale, x0 : x0 + scale] = fg_bgr
        x_cursor += glyph_w + spacing
    return img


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

    def __init__(
        self, *, clicks_ref: list[tuple[float, float]], target_shots: int, goal_balance: float
    ) -> None:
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
                value=19728.0,
                raw_text="19728",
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


def test_1_white_entries_mask_and_segment_glyphs_drops_comma(tmp_path: Path) -> None:
    """isolate_entries_mask + segment_glyphs parses white '1,000' cleanly with comma dropped."""
    crop = _render_white_pill_text("1,000")
    mask = isolate_entries_mask(crop)
    assert mask.shape == crop.shape[:2]
    assert np.any(mask)

    # Pure gold text must NOT pass bright low-saturation white mask, while peach passes grand mask
    gold_crop = _render_white_pill_text("1000", fg_bgr=(30, 200, 240))
    assert not np.any(isolate_entries_mask(gold_crop))
    grand_crop = _render_white_pill_text("1000", fg_bgr=(140, 145, 220))
    assert np.any(isolate_grand_mask(grand_crop))

    # Comma in "1,000" is dropped -> exactly 4 digit glyphs
    glyphs = segment_glyphs(mask)
    assert len(glyphs) == 4
    assert all(g.patch_16x12.shape == (16, 12) for g in glyphs)

    # End-to-end OCR read_balance() parses white "1,000" -> 1000.0
    cal = DigitTemplateCalibrator(tmp_path / "templates.json")
    cal.add_confirmed_crop(_render_white_pill_text("0123456789"), "0123456789")
    ocr = LiveGoldChannelOcr(cal)
    res = ocr.read_balance(crop)
    assert res.abstained is False
    assert res.is_valid is True
    assert res.value == 1000.0
    assert res.raw_text == "1000"


def test_2_unbiased_cusum_neutral_on_heavy_tail_batches_and_tracks_drift() -> None:
    """Unbiased 20-shot PageHinkleyCusum stays NEUTRAL on neutral heavy-tail batches and flips on drift."""
    cusum = PageHinkleyCusum()
    assert cusum.batch_window == 20
    assert cusum.min_samples == 40
    assert cusum.h == 0.25
    assert cusum.drift_slack == 0.08

    # Neutral 20-shot heavy-tail batches: 19 misses (0.0) + 1 uncapped 18.8x hit => mean == 0.94!
    neutral_batch = [0.0] * 19 + [18.8]
    for _ in range(4):  # 80 shots across 4 neutral 20-shot batches
        for r in neutral_batch:
            cusum.update(r)
    assert cusum.phase == "NEUTRAL"
    assert cusum.pos == 0.0
    assert cusum.neg == 0.0
    assert cusum.multiplier == 1.0

    # Sustained upward drift transitions cleanly to HOT
    for _ in range(25):
        cusum.update(2.2)
    assert cusum.phase == "HOT"
    assert 1.0 < cusum.multiplier <= 1.5

    # Sustained cold drought transitions cleanly to COLD
    cusum.reset()
    for _ in range(40):
        cusum.update(0.94)
    for _ in range(30):
        cusum.update(0.0)
    assert cusum.phase == "COLD"
    assert 0.5 <= cusum.multiplier < 1.0


def test_3_budget_policy_engine_snaps_strictly_to_allowed_bets() -> None:
    """BudgetPolicyEngine snaps every stake strictly to discrete allowed_bets steps."""
    allowed = DEFAULT_ALLOWED_BETS
    assert snap_to_turret_bet(7.4, allowed, 1000.0) == 5.0
    assert snap_to_turret_bet(7.6, allowed, 1000.0) == 10.0
    assert snap_to_turret_bet(26.0, allowed, 1000.0) == 25.0
    assert snap_to_turret_bet(20.0, allowed, 12.0) == 10.0
    assert snap_to_turret_bet(5.0, allowed, 4.0) == 0.0

    engine = BudgetPolicyEngine(
        anchor_balance=1000.0,
        base_bet=20.0,
        target_profit=1000.0,
        allowed_bets=allowed,
    )
    for mult in (0.5, 0.73, 1.0, 1.18, 1.37, 1.5):
        dec = engine.evaluate(1000.0, cusum_multiplier=mult)
        assert dec.allow_fire is True
        assert dec.stake in allowed

    # Below smallest turret step (5.0) -> INSUFFICIENT_BALANCE
    halted = engine.evaluate(4.0, cusum_multiplier=1.0)
    assert halted.allow_fire is False
    assert halted.stake == 0.0
    assert halted.reason == "INSUFFICIENT_BALANCE"


def test_4_seat_geometry_4tuple_and_hud_free_safe_playfield() -> None:
    """WindowHooker.seat_geometry() returns 4-tuple with safe_playfield_roi excluding bottom/top HUD."""
    win_rect = (0, 0, 1360, 767)
    for seat in (1, 2, 3, 4):
        turret, entries_roi, major_jp_roi, safe_pf_roi = WindowHooker.seat_geometry(win_rect, seat)
        px1, py1, px2, py2 = safe_pf_roi
        ex1, ey1, ex2, ey2 = entries_roi
        jx1, jy1, jx2, jy2 = major_jp_roi

        # Safe playfield must strictly exclude top jackpot pill AND bottom Entries/Total Win band
        assert jy2 < py1, "safe_playfield_roi must start below major_jackpot_roi"
        if seat in (1, 2):
            assert ey1 > py2, "Bottom Entries pill must sit strictly below safe_playfield_roi"
            assert turret[1] > py2, "Bottom turret must sit strictly below safe_playfield_roi"
        else:
            assert ey2 < py1, "Top Entries pill must sit strictly above safe_playfield_roi"


def test_5_persisted_box_store_atomic_roundtrip_no_tmp(tmp_path: Path) -> None:
    """PersistedBoxStore writes and reloads SavedBoxes atomically with no lingering .tmp."""
    boxes_file = tmp_path / "boxes.json"
    store = PersistedBoxStore(boxes_file)
    expected = SavedBoxes(
        seat_index=3,
        balance_roi=(54, 19, 167, 48),
        jackpot_roi=(462, 48, 552, 71),
        turret_origin=(340, 88),
        playfield_roi=(41, 88, 1319, 598),
    )
    store.save(expected)
    assert boxes_file.is_file()
    assert not boxes_file.with_name(f"{boxes_file.name}.tmp").exists()
    assert store.load() == expected


def test_6_human_pacing_scheduler_break_and_auto_resume() -> None:
    """HumanPacingScheduler triggers a scheduled break and automatically resumes active play."""
    sched = HumanPacingScheduler(seed=123, start_ts=0.0)
    play_dec = sched.evaluate(200.0, now=10.0)
    assert play_dec.should_rest is False
    assert play_dec.reason == "PLAY"
    assert 200.0 * 0.82 <= play_dec.jittered_interval_ms <= 200.0 * 1.18

    break_t = sched.next_full_break_ts
    brk = sched.evaluate(200.0, now=break_t)
    assert brk.should_rest is True
    assert brk.reason == "FULL_BREAK"
    assert 120.0 <= brk.rest_remaining_s <= 300.0

    resumed = sched.evaluate(200.0, now=break_t + brk.rest_remaining_s + 0.5)
    assert resumed.should_rest is False
    assert resumed.reason == "PLAY"
    assert resumed.rest_remaining_s == 0.0


def test_7_continuous_runner_hot_preplay_target_profit_and_debrief(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Seeded HOT Pre-Play Q-Sum -> simulated shots -> TARGET_PROFIT_REACHED -> disarmed + debrief."""
    monkeypatch.chdir(tmp_path)
    profile = get_default_profile()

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
    assert "19728.00" in debrief_text


def test_8_runner_stop_esc_emergency_stop_latches_fsm_immediately(tmp_path: Path) -> None:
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


def test_9_benchmark_simulator_models_pool_clamp_and_moving_block_bootstrap(tmp_path: Path) -> None:
    """Simulator runs Model P 90%/94% + Model H (pool >= 0) with no 97.1% scenario and MBB=50."""
    live_csv = tmp_path / "live.csv"
    # Construct alternating hot/cold streaks of 50 shots to verify block bootstrap preserves streaks
    streak_series = ([2.0] * 50) + ([0.0] * 50)
    live_csv.write_text("return_ratio\n" + "\n".join(str(v) for v in streak_series) + "\n", encoding="utf-8")

    boot = moving_block_bootstrap(streak_series, 150, block_size=50, rng=random.Random(7))
    assert len(boot) == 150
    # Verify contiguous runs of identical values exist (block integrity)
    max_run = 1
    cur = 1
    for i in range(1, len(boot)):
        cur = cur + 1 if boot[i] == boot[i - 1] else 1
        max_run = max(max_run, cur)
    assert max_run >= 25

    # Model H room_pool must NEVER go negative even under extreme initial pool depletion
    h_res = simulate_model_h_table(
        target_rtp=0.94,
        initial_room_pool=10.0,
        max_shots=400,
        rng=random.Random(99),
    )
    assert h_res.min_room_pool >= 0.0

    summaries = run_benchmark(tables=10, max_shots=200, seed=42, live_csv=live_csv, block_size=50)
    names = [s.scenario for s in summaries]
    assert not any("97.1" in name for name in names)
    assert "Model P (90%)" in names
    assert "Model P (94%)" in names
    assert "Model H (90%)" in names
    assert "Model H (94%)" in names
    assert "Live CSV MBB (block=50)" in names
    assert all(s.min_room_pool_observed >= 0.0 for s in summaries)
