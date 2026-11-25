"""Unit tests for the policy/ package (cusum, preplay_cusum, adaptive_controller, pacing, rl_policy)."""

from __future__ import annotations

from pathlib import Path

from policy.adaptive_controller import LiveAdjustment, OnTheFlyAdaptiveController
from policy.cusum import PageHinkleyCusum
from policy.pacing import HumanPacingScheduler, PacingDecision
from policy.preplay_cusum import PrePlayCusumIdentifier, PrePlayCusumReport
from policy.rl_policy import RlPolicyWrapper, RlRecommendation


def test_page_hinkley_cusum_batch_smoothing_and_phases() -> None:
    cusum = PageHinkleyCusum(
        h=0.25,
        drift_slack=0.08,
        min_samples=40,
        batch_window=20,
        expected_rtp=0.94,
    )

    # 40 neutral updates + 1 miss (0.0) MUST stay NEUTRAL (no single-miss thrashing)
    for _ in range(40):
        cusum.update(0.94)
    assert cusum.phase == "NEUTRAL"
    assert cusum.multiplier == 1.0

    cusum.update(0.0)
    assert cusum.phase == "NEUTRAL"
    assert 0.5 <= cusum.multiplier <= 1.5

    # Sustained high-return updates (2.2) MUST flip to HOT
    for _ in range(25):
        cusum.update(2.2)
    assert cusum.phase == "HOT"
    assert 1.0 < cusum.multiplier <= 1.5

    # High-multiplier boss hits are NOT truncated at 5.0 (preserves unbiased E[batch_mean])
    cusum.reset()
    for _ in range(19):
        cusum.update(0.0)
    cusum.update(18.8)
    assert abs(cusum.batch_mean - 0.94) < 1e-6

    # Sustained cold returns flip cleanly to COLD with multiplier in [0.5, 1.0)
    cusum.reset()
    for _ in range(40):
        cusum.update(0.94)
    for _ in range(30):
        cusum.update(0.0)
    assert cusum.phase == "COLD"
    assert 0.5 <= cusum.multiplier < 1.0


def test_preplay_cusum_identifier_half_life_and_jackpot_deltas() -> None:
    ident = PrePlayCusumIdentifier(
        half_life_seconds=1800.0,
        hot_threshold=0.10,
        cold_threshold=-0.10,
    )

    # No history -> NEUTRAL, 1.0
    empty = ident.identify()
    assert isinstance(empty, PrePlayCusumReport)
    assert empty.phase == "NEUTRAL"
    assert empty.opening_multiplier == 1.0

    # Fresh hot snapshot -> HOT
    fresh_hot = ident.identify(snapshots=[(0.0, 0.30, 0.0)])
    assert fresh_hot.phase == "HOT"
    assert 1.0 < fresh_hot.opening_multiplier <= 1.5

    # Very stale hot snapshot (4 half-lives = 7200s -> 1/16 weight) decays back to NEUTRAL
    stale_hot = ident.identify(snapshots=[(7200.0, 0.30, 0.0)])
    assert stale_hot.phase == "NEUTRAL"
    assert stale_hot.opening_multiplier == 1.0

    # Fresh cold snapshot -> COLD
    fresh_cold = ident.identify(snapshots=[(60.0, 0.0, 0.35)])
    assert fresh_cold.phase == "COLD"
    assert 0.5 <= fresh_cold.opening_multiplier < 1.0

    # Passive jackpot growth nudges neutral table upward; massive reset nudges downward
    jp_hot = ident.identify(snapshots=[], passive_jackpot_deltas=[60.0, 80.0, 90.0])
    assert jp_hot.jackpot_pressure > 0.0
    assert jp_hot.phase == "HOT"

    jp_cold = ident.identify(snapshots=[], passive_jackpot_deltas=[-400.0])
    assert jp_cold.jackpot_pressure < 0.0
    assert jp_cold.phase == "COLD"


def test_adaptive_controller_all_four_modes() -> None:
    ctrl = OnTheFlyAdaptiveController()

    goal_lock = ctrl.compute(progress=0.85, cusum_phase="HOT", recent_yield=1.30, cusum_multiplier=1.4)
    assert isinstance(goal_lock, LiveAdjustment)
    assert goal_lock.mode_label == "GOAL_LOCK"
    assert 0.5 <= goal_lock.stake_multiplier <= 0.75

    pressing = ctrl.compute(progress=0.40, cusum_phase="HOT", recent_yield=1.20, cusum_multiplier=1.3)
    assert pressing.mode_label == "PRESSING"
    assert 1.15 <= pressing.stake_multiplier <= 1.5
    assert pressing.shot_interval_ms < ctrl.base_shot_interval_ms

    defensive_cold = ctrl.compute(progress=0.20, cusum_phase="COLD", recent_yield=1.00, cusum_multiplier=0.7)
    assert defensive_cold.mode_label == "DEFENSIVE"
    assert 0.5 <= defensive_cold.stake_multiplier <= 0.75

    defensive_yield = ctrl.compute(progress=0.20, cusum_phase="NEUTRAL", recent_yield=0.70, cusum_multiplier=1.0)
    assert defensive_yield.mode_label == "DEFENSIVE"

    balanced = ctrl.compute(progress=0.20, cusum_phase="NEUTRAL", recent_yield=0.98, cusum_multiplier=1.0)
    assert balanced.mode_label == "BALANCED"
    assert balanced.stake_multiplier == 1.0


def test_human_pacing_scheduler_jitter_micro_cold_and_full_break_resume() -> None:
    sched = HumanPacingScheduler(seed=42, start_ts=0.0)

    # Gaussian +/-18% jitter during active play
    intervals = [sched.evaluate(200.0, now=1.0 + i * 0.1).jittered_interval_ms for i in range(100)]
    assert all(200.0 * 0.82 <= iv <= 200.0 * 1.18 for iv in intervals)
    assert min(intervals) < max(intervals)

    # Short micro-pause triggers in [150, 318]s, lasts [4, 11]s, then resumes PLAY
    micro_t = sched.next_micro_pause_ts
    assert 150.0 <= micro_t <= 318.0
    d_micro = sched.evaluate(200.0, now=micro_t)
    assert isinstance(d_micro, PacingDecision)
    assert d_micro.should_rest is True
    assert d_micro.reason == "MICRO_PAUSE"
    assert 4.0 <= d_micro.rest_remaining_s <= 11.0

    d_micro_resume = sched.evaluate(200.0, now=micro_t + d_micro.rest_remaining_s + 0.1)
    assert d_micro_resume.should_rest is False
    assert d_micro_resume.reason == "PLAY"

    # Cold-streak cooldown after 120 consecutive cold shots
    for _ in range(119):
        sched.record_shot(is_cold=True)
    assert sched.evaluate(200.0, now=micro_t + 20.0).should_rest is False
    sched.record_shot(is_cold=True)  # 120th consecutive cold shot
    d_cold = sched.evaluate(200.0, now=micro_t + 21.0)
    assert d_cold.should_rest is True
    assert d_cold.reason == "COLD_STREAK_COOLDOWN"
    d_cold_resume = sched.evaluate(200.0, now=micro_t + 21.0 + d_cold.rest_remaining_s + 0.1)
    assert d_cold_resume.should_rest is False
    assert d_cold_resume.reason == "PLAY"

    # Scheduled full break (2-5m every 18-34m) auto-resumes afterward
    full_t = sched.next_full_break_ts
    assert 1080.0 <= full_t <= 2040.0
    d_full = sched.evaluate(200.0, now=full_t)
    assert d_full.should_rest is True
    assert d_full.reason == "FULL_BREAK"
    assert 120.0 <= d_full.rest_remaining_s <= 300.0

    # Still resting mid-break
    d_mid = sched.evaluate(200.0, now=full_t + 60.0)
    assert d_mid.should_rest is True
    assert d_mid.reason == "FULL_BREAK"
    assert d_mid.rest_remaining_s > 0.0

    # Automatically resumes active play once full break completes
    resume_t = full_t + d_full.rest_remaining_s + 0.1
    d_after = sched.evaluate(200.0, now=resume_t)
    assert d_after.should_rest is False
    assert d_after.reason == "PLAY"
    assert resume_t + 1080.0 <= sched.next_full_break_ts <= resume_t + 2040.0


def test_rl_policy_wrapper_deterministic_fallbacks(tmp_path: Path) -> None:
    disabled = RlPolicyWrapper(tmp_path / "rl_policy.onnx", enabled=False)
    rec_disabled = disabled.recommend([0.1, 0.2, 0.3])
    assert rec_disabled == RlRecommendation(
        active=False, stake_multiplier=1.0, ev_bias=0.0, status="DISABLED"
    )

    missing = RlPolicyWrapper(tmp_path / "rl_policy.onnx", enabled=True)
    assert missing.available is False
    assert missing.status == "NO_MODEL_FILE"
    rec_missing = missing.recommend([0.1, 0.2, 0.3])
    assert rec_missing == RlRecommendation(
        active=False, stake_multiplier=1.0, ev_bias=0.0, status="NO_MODEL_FILE"
    )
