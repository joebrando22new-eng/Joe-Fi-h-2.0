"""On-the-fly adaptive mode controller across GOAL_LOCK, PRESSING, DEFENSIVE, and BALANCED."""

from __future__ import annotations

from dataclasses import dataclass
import math


MIN_MULTIPLIER: float = 0.5
MAX_MULTIPLIER: float = 1.5
MIN_INTERVAL_MS: float = 60.0
MIN_EV_FLOOR: float = 0.10


@dataclass(frozen=True)
class LiveAdjustment:
    """Real-time soft-parameter adjustment for shot sizing, cadence, and target selectivity."""

    stake_multiplier: float
    shot_interval_ms: float
    min_ev_threshold: float
    mode_label: str


class OnTheFlyAdaptiveController:
    """Selects operating mode and soft pacing/sizing multipliers from session progress and regime."""

    def __init__(
        self,
        base_shot_interval_ms: float = 220.0,
        base_min_ev_threshold: float = 1.0,
        goal_lock_progress: float = 0.85,
        strong_yield_threshold: float = 1.05,
        weak_yield_threshold: float = 0.85,
    ) -> None:
        if not math.isfinite(base_shot_interval_ms) or base_shot_interval_ms < MIN_INTERVAL_MS:
            raise ValueError(
                f"base_shot_interval_ms must be >= {MIN_INTERVAL_MS}, got {base_shot_interval_ms!r}"
            )
        if not math.isfinite(base_min_ev_threshold) or base_min_ev_threshold <= 0.0:
            raise ValueError(
                f"base_min_ev_threshold must be > 0, got {base_min_ev_threshold!r}"
            )
        if not math.isfinite(goal_lock_progress) or not (0.0 < goal_lock_progress <= 1.0):
            raise ValueError(
                f"goal_lock_progress must be in (0, 1], got {goal_lock_progress!r}"
            )

        self.base_shot_interval_ms: float = float(base_shot_interval_ms)
        self.base_min_ev_threshold: float = float(base_min_ev_threshold)
        self.goal_lock_progress: float = float(goal_lock_progress)
        self.strong_yield_threshold: float = float(strong_yield_threshold)
        self.weak_yield_threshold: float = float(weak_yield_threshold)

    def compute(
        self,
        progress: float,
        cusum_phase: str,
        recent_yield: float = 1.0,
        cusum_multiplier: float = 1.0,
        rl_stake_multiplier: float = 1.0,
        rl_ev_bias: float = 0.0,
    ) -> LiveAdjustment:
        """Compute a ``LiveAdjustment`` across GOAL_LOCK, PRESSING, DEFENSIVE, and BALANCED."""
        prog = float(progress) if math.isfinite(float(progress)) else 0.0
        yld = float(recent_yield) if math.isfinite(float(recent_yield)) else 1.0
        base_mult = (
            max(MIN_MULTIPLIER, min(MAX_MULTIPLIER, float(cusum_multiplier)))
            if math.isfinite(float(cusum_multiplier))
            else 1.0
        )
        rl_mult = (
            max(MIN_MULTIPLIER, min(MAX_MULTIPLIER, float(rl_stake_multiplier)))
            if math.isfinite(float(rl_stake_multiplier))
            else 1.0
        )
        ev_bias = (
            max(-0.5, min(0.5, float(rl_ev_bias)))
            if math.isfinite(float(rl_ev_bias))
            else 0.0
        )
        phase = str(cusum_phase).strip().upper()

        if prog >= self.goal_lock_progress:
            mode_label = "GOAL_LOCK"
            stake = min(0.75, base_mult * 0.75)
            interval_ms = self.base_shot_interval_ms * 1.35
            min_ev = self.base_min_ev_threshold * 1.40
        elif phase == "HOT" and yld >= self.strong_yield_threshold:
            mode_label = "PRESSING"
            stake = max(1.15, base_mult * 1.15)
            interval_ms = self.base_shot_interval_ms * 0.80
            min_ev = self.base_min_ev_threshold * 0.85
        elif phase == "COLD" or yld <= self.weak_yield_threshold:
            mode_label = "DEFENSIVE"
            stake = min(0.75, base_mult * 0.80)
            interval_ms = self.base_shot_interval_ms * 1.30
            min_ev = self.base_min_ev_threshold * 1.35
        else:
            mode_label = "BALANCED"
            stake = base_mult
            interval_ms = self.base_shot_interval_ms
            min_ev = self.base_min_ev_threshold

        final_stake = max(MIN_MULTIPLIER, min(MAX_MULTIPLIER, stake * rl_mult))
        final_interval = max(MIN_INTERVAL_MS, interval_ms)
        final_ev = max(MIN_EV_FLOOR, min_ev + ev_bias)

        return LiveAdjustment(
            stake_multiplier=round(final_stake, 6),
            shot_interval_ms=round(final_interval, 3),
            min_ev_threshold=round(final_ev, 6),
            mode_label=mode_label,
        )

    adjust = compute
