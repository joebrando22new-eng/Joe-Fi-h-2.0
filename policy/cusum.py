"""Unbiased batch-smoothed two-sided Page-Hinkley CUSUM regime detector."""

from __future__ import annotations

from collections import deque
import math


MIN_MULTIPLIER: float = 0.5
MAX_MULTIPLIER: float = 1.5


class PageHinkleyCusum:
    """Unbiased two-sided Page-Hinkley CUSUM over rolling 20-shot batch means.

    Single-shot ``return_ratio`` observations are kept uncapped above 0 (``max(0.0, r)``)
    so heavy-tailed boss hits preserve ``E[batch_mean] == expected_rtp`` without cold bias.
    Each rolling-window step is scaled by ``1 / len(self._window)`` and bounded to ``[0.0, 1.0]``.
    """

    def __init__(
        self,
        h: float = 0.25,
        drift_slack: float = 0.08,
        min_samples: int = 40,
        batch_window: int = 20,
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

        self._window: deque[float] = deque(maxlen=self.batch_window)
        self._sample_count: int = 0
        self.pos: float = 0.0
        self.neg: float = 0.0

    @property
    def sample_count(self) -> int:
        """Total number of valid shot returns processed."""
        return self._sample_count

    @property
    def cusum_pos(self) -> float:
        """Current upper (HOT) Page-Hinkley statistic in [0.0, 1.0]."""
        return self.pos

    @property
    def cusum_neg(self) -> float:
        """Current lower (COLD) Page-Hinkley statistic in [0.0, 1.0]."""
        return self.neg

    @property
    def batch_mean(self) -> float:
        """Current rolling batch mean return ratio (defaults to expected_rtp when empty)."""
        if not self._window:
            return self.expected_rtp
        return sum(self._window) / float(len(self._window))

    @property
    def phase(self) -> str:
        """Current detected regime: ``'HOT'``, ``'COLD'``, or ``'NEUTRAL'``."""
        if self._sample_count < self.min_samples:
            return "NEUTRAL"
        if self.pos >= self.h and self.pos > self.neg:
            return "HOT"
        if self.neg >= self.h and self.neg > self.pos:
            return "COLD"
        return "NEUTRAL"

    @property
    def multiplier(self) -> float:
        """Recommended stake multiplier strictly clamped to ``[0.5, 1.5]``."""
        current_phase = self.phase
        scale_span = max(min(1.0, self.h * 3.0), 1e-6)
        if current_phase == "HOT":
            intensity = min(1.0, self.pos / scale_span)
            raw = 1.0 + 0.5 * intensity
        elif current_phase == "COLD":
            intensity = min(1.0, self.neg / scale_span)
            raw = 1.0 - 0.5 * intensity
        else:
            raw = 1.0
        return max(MIN_MULTIPLIER, min(MAX_MULTIPLIER, raw))

    def update(self, return_ratio: float) -> str:
        """Observe one shot's uncapped return ratio (payout / stake) and return updated phase."""
        if isinstance(return_ratio, bool) or not isinstance(return_ratio, (int, float)):
            raise ValueError(f"return_ratio must be numeric, got {return_ratio!r}")
        r = float(return_ratio)
        if not math.isfinite(r):
            raise ValueError(f"return_ratio must be finite, got {return_ratio!r}")

        uncapped = max(0.0, r)
        self._window.append(uncapped)
        self._sample_count += 1

        warmup_window = min(self.batch_window, self.min_samples)
        w_len = len(self._window)
        if w_len >= warmup_window:
            batch_mean = sum(self._window) / float(w_len)
            step = (batch_mean - self.expected_rtp) / float(w_len)
            slack_step = self.drift_slack / float(w_len)
            self.pos = max(0.0, min(1.0, self.pos + step - slack_step))
            self.neg = max(0.0, min(1.0, self.neg - step - slack_step))

        return self.phase

    observe = update

    def snapshot(self) -> tuple[float, float]:
        """Return ``(pos, neg)`` for persistence or pre-play identification."""
        return self.pos, self.neg

    def reset(self) -> None:
        """Reset all samples and CUSUM statistics."""
        self._window.clear()
        self._sample_count = 0
        self.pos = 0.0
        self.neg = 0.0
