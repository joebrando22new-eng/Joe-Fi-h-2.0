"""Time-decayed pre-play Q-Sum regime estimator from historical snapshots and passive jackpot deltas."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


MIN_MULTIPLIER: float = 0.5
MAX_MULTIPLIER: float = 1.5


@dataclass(frozen=True)
class PrePlayCusumReport:
    """Estimated opening table regime prior to firing the first live shot."""

    phase: str
    opening_multiplier: float
    qsum_score: float
    decayed_pos: float
    decayed_neg: float
    jackpot_pressure: float
    snapshot_count: int
    confidence: float


class PrePlayCusumIdentifier:
    """Estimates opening Q-Sum phase and multiplier [0.5, 1.5] from time-decayed snapshots."""

    def __init__(
        self,
        half_life_seconds: float = 1800.0,
        hot_threshold: float = 0.10,
        cold_threshold: float = -0.10,
    ) -> None:
        if not math.isfinite(half_life_seconds) or half_life_seconds <= 0.0:
            raise ValueError(
                f"half_life_seconds must be finite and > 0, got {half_life_seconds!r}"
            )
        if not math.isfinite(hot_threshold) or hot_threshold <= 0.0:
            raise ValueError(f"hot_threshold must be finite and > 0, got {hot_threshold!r}")
        if not math.isfinite(cold_threshold) or cold_threshold >= 0.0:
            raise ValueError(f"cold_threshold must be finite and < 0, got {cold_threshold!r}")

        self.half_life_seconds: float = float(half_life_seconds)
        self.hot_threshold: float = float(hot_threshold)
        self.cold_threshold: float = float(cold_threshold)

    def _decay_weight(self, age_seconds: float) -> float:
        clamped_age = max(0.0, float(age_seconds))
        return math.pow(0.5, clamped_age / self.half_life_seconds)

    @staticmethod
    def _jackpot_pressure(passive_jackpot_deltas: Sequence[float] | None) -> float:
        if not passive_jackpot_deltas:
            return 0.0
        finite_deltas = [
            float(d)
            for d in passive_jackpot_deltas
            if not isinstance(d, bool)
            and isinstance(d, (int, float))
            and math.isfinite(float(d))
        ]
        if not finite_deltas:
            return 0.0
        net_delta = sum(finite_deltas)
        # Bounded smooth contribution in [-0.15, +0.15] so passive observation guides without dominating.
        return 0.15 * math.tanh(net_delta / 150.0)

    def identify(
        self,
        snapshots: Sequence[tuple[float, float, float]] | None = None,
        passive_jackpot_deltas: Sequence[float] | None = None,
    ) -> PrePlayCusumReport:
        """Compute opening phase and multiplier from ``(age_seconds, cusum_pos, cusum_neg)`` snapshots."""
        weighted_pos = 0.0
        weighted_neg = 0.0
        total_weight = 0.0
        valid_count = 0

        if snapshots:
            for item in snapshots:
                if len(item) != 3:
                    continue
                age_s, c_pos, c_neg = item
                if not (
                    math.isfinite(float(age_s))
                    and math.isfinite(float(c_pos))
                    and math.isfinite(float(c_neg))
                ):
                    continue
                weight = self._decay_weight(float(age_s))
                weighted_pos += weight * max(0.0, float(c_pos))
                weighted_neg += weight * max(0.0, float(c_neg))
                total_weight += weight
                valid_count += 1

        denom = max(1.0, total_weight)
        decayed_pos = weighted_pos / denom
        decayed_neg = weighted_neg / denom
        jp_pressure = self._jackpot_pressure(passive_jackpot_deltas)
        qsum_score = (decayed_pos - decayed_neg) + jp_pressure

        if qsum_score >= self.hot_threshold:
            phase = "HOT"
            span = max(self.hot_threshold * 4.0, 1e-6)
            raw_mult = 1.0 + 0.5 * min(1.0, qsum_score / span)
        elif qsum_score <= self.cold_threshold:
            phase = "COLD"
            span = max(abs(self.cold_threshold) * 4.0, 1e-6)
            raw_mult = 1.0 - 0.5 * min(1.0, abs(qsum_score) / span)
        else:
            phase = "NEUTRAL"
            raw_mult = 1.0

        opening_multiplier = max(MIN_MULTIPLIER, min(MAX_MULTIPLIER, raw_mult))
        confidence = min(1.0, total_weight / 3.0) if valid_count > 0 else (
            0.25 if passive_jackpot_deltas else 0.0
        )

        return PrePlayCusumReport(
            phase=phase,
            opening_multiplier=opening_multiplier,
            qsum_score=qsum_score,
            decayed_pos=decayed_pos,
            decayed_neg=decayed_neg,
            jackpot_pressure=jp_pressure,
            snapshot_count=valid_count,
            confidence=confidence,
        )

    estimate = identify
