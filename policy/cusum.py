"""Batch-smoothed two-sided Page-Hinkley CUSUM regime detector."""

from __future__ import annotations

from collections import deque
import math


MIN_RETURN_RATIO: float = 0.0
MAX_RETURN_RATIO: float = 5.0
MIN_MULTIPLIER: float = 0.5
MAX_MULTIPLIER: float = 1.5


class PageHinkleyCusum:
    """Two-sided Page-Hinkley CUSUM over rolling batch means to prevent single-miss thrashing.

    Single-shot ``return_ratio`` observations are clamped to ``[0.0, 5.0]``. Residuals are
    computed from the rolling ``batch_window`` mean minus ``expected_rtp``. Phase transitions
    are gated by ``min_samples`` and expose a stake ``multiplier`` clamped to ``[0.5, 1.5]``.
    """

    def __init__(
        self,
        h: float = 0.10,
        drift_slack: float = 0.05,
        min_samples: int = 30,
        batch_window: int = 10,
        expected_rtp: float = 0.94,
    ) -> None:
        if not math.isfinite(h) or h <= 0.0:
            raise ValueError(f"h must be finite and > 0, got {h!r}")
        if not math.isfinite(drift_slack) or drift_slack < 0.0:
            raise ValueError(f"drift_slack must be finite and >= 0, got {drift_slack!r}")
        if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
            raise ValueError(f"min_samples must be an int >= 1, got {min_samples!r}")
        if isinstance(batch_window, bool) or not isinstance(batch_window, int) or batch_window < 1:
            raise ValueError(f"batch_window must be an int >= 1, got {batch_window!r}")
        if not math.isfinite(expected_rtp) or expected_rtp <= 0.0:
            raise ValueError(f"expected_rtp must be finite and > 0, got {expected_rtp!r}")

        self.h: float = float(h)
        self.drift_slack: float = float(drift_slack)
        self.min_samples: int = min_samples
        self.batch_window: int = batch_window
        self.expected_rtp: float = float(expected_rtp)

        self._max_stat: float = max(2.0, self.h * 20.0)
        self._batch: deque[float] = deque(maxlen=self.batch_window)
        self._sample_count: int = 0
        self._cusum_pos: float = 0.0
        self._cusum_neg: float = 0.0

    @property
    def sample_count(self) -> int:
        """Total number of valid shot returns processed."""
        return self._sample_count

    @property
    def cusum_pos(self) -> float:
        """Current upper (HOT) Page-Hinkley statistic."""
        return self._cusum_pos

    @property
    def cusum_neg(self) -> float:
        """Current lower (COLD) Page-Hinkley statistic."""
        return self._cusum_neg

    @property
    def batch_mean(self) -> float:
        """Current rolling batch mean return ratio (defaults to expected_rtp when empty)."""
        if not self._batch:
            return self.expected_rtp
        return sum(self._batch) / float(len(self._batch))

    @property
    def phase(self) -> str:
        """Current detected regime: ``'HOT'``, ``'COLD'``, or ``'NEUTRAL'``."""
        if self._sample_count < self.min_samples:
            return "NEUTRAL"
        if self._cusum_pos >= self.h and self._cusum_pos > self._cusum_neg:
            return "HOT"
        if self._cusum_neg >= self.h and self._cusum_neg > self._cusum_pos:
            return "COLD"
        return "NEUTRAL"

    @property
    def multiplier(self) -> float:
        """Recommended stake multiplier strictly clamped to ``[0.5, 1.5]``."""
        current_phase = self.phase
        scale_span = max(self.h * 4.0, 1e-6)
        if current_phase == "HOT":
            intensity = min(1.0, self._cusum_pos / scale_span)
            raw = 1.0 + 0.5 * intensity
        elif current_phase == "COLD":
            intensity = min(1.0, self._cusum_neg / scale_span)
            raw = 1.0 - 0.5 * intensity
        else:
            raw = 1.0
        return max(MIN_MULTIPLIER, min(MAX_MULTIPLIER, raw))

    def update(self, return_ratio: float) -> str:
        """Observe one shot's return ratio (payout / stake) and return the updated phase."""
        if isinstance(return_ratio, bool) or not isinstance(return_ratio, (int, float)):
            raise ValueError(f"return_ratio must be numeric, got {return_ratio!r}")
        r = float(return_ratio)
        if not math.isfinite(r):
            raise ValueError(f"return_ratio must be finite, got {return_ratio!r}")

        clamped = max(MIN_RETURN_RATIO, min(MAX_RETURN_RATIO, r))
        self._batch.append(clamped)
        self._sample_count += 1

        # Wait until the rolling batch window has filled so single warm-up misses never spike.
        warmup_window = min(self.batch_window, self.min_samples)
        if len(self._batch) >= warmup_window:
            residual = self.batch_mean - self.expected_rtp
            self._cusum_pos = min(
                self._max_stat,
                max(0.0, self._cusum_pos + residual - self.drift_slack),
            )
            self._cusum_neg = min(
                self._max_stat,
                max(0.0, self._cusum_neg - residual - self.drift_slack),
            )

        return self.phase

    observe = update

    def snapshot(self) -> tuple[float, float]:
        """Return ``(cusum_pos, cusum_neg)`` for persistence or pre-play identification."""
        return self._cusum_pos, self._cusum_neg

    def reset(self) -> None:
        """Reset all samples and CUSUM statistics."""
        self._batch.clear()
        self._sample_count = 0
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0
