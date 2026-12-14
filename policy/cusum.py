"""Unbiased batch-smoothed two-sided Page-Hinkley CUSUM regime detector."""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Protocol


MIN_MULTIPLIER: float = 0.5
MAX_MULTIPLIER: float = 1.5


class ChangeDetector(Protocol):
    """Unified interface across sequential change-point detectors."""

    def update(self, value: float) -> Any: ...
    def reset(self) -> None: ...
    def statistics(self) -> dict[str, Any]: ...
    def export_state(self) -> dict[str, Any]: ...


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

    def statistics(self) -> dict[str, Any]:
        return {
            "detector_type": "PageHinkleyCusum",
            "observations": self._sample_count,
            "change_detected": self.phase != "NEUTRAL",
            "phase": self.phase,
            "cusum_pos": round(self.pos, 6),
            "cusum_neg": round(self.neg, 6),
            "batch_mean": round(self.batch_mean, 6),
            "expected_rtp": self.expected_rtp,
        }

    def export_state(self) -> dict[str, Any]:
        return {
            "detector_type": "PageHinkleyCusum",
            "h": self.h,
            "drift_slack": self.drift_slack,
            "min_samples": self.min_samples,
            "batch_window": self.batch_window,
            "expected_rtp": self.expected_rtp,
            "sample_count": self._sample_count,
            "pos": self.pos,
            "neg": self.neg,
            "window": list(self._window),
        }

    def reset(self) -> None:
        """Reset all samples and CUSUM statistics."""
        self._window.clear()
        self._sample_count = 0
        self.pos = 0.0
        self.neg = 0.0


class BernoulliCusum:
    """Two-sided log-likelihood-ratio CUSUM for binary (0/1) observations.

    Controls false-alarm rate cleanly via Wald's bound (P_FA ~ exp(-h)).
    Does not equate a statistical change with profitability.
    """

    def __init__(
        self,
        p0: float = 0.16,
        p1_high: float = 0.24,
        p1_low: float = 0.09,
        h: float = 6.0,
    ) -> None:
        for name, val in (("p0", p0), ("p1_high", p1_high), ("p1_low", p1_low)):
            if not math.isfinite(val) or not (0.0 < val < 1.0):
                raise ValueError(f"{name} must be in (0, 1), got {val!r}")
        if not (p1_low < p0 < p1_high):
            raise ValueError("Require 0 < p1_low < p0 < p1_high < 1")
        if not math.isfinite(h) or h <= 0.0:
            raise ValueError(f"h must be finite and > 0, got {h!r}")

        self.p0 = float(p0)
        self.p1_high = float(p1_high)
        self.p1_low = float(p1_low)
        self.h = float(h)
        self.g_high = 0.0
        self.g_low = 0.0
        self.observations = 0
        self.successes = 0
        self.change_detected = False
        self.direction: str = "NONE"

    def update(self, value: float) -> bool:
        """Observe a binary outcome (0 or 1); return True if threshold h is crossed."""
        if isinstance(value, bool):
            x = 1.0 if value else 0.0
        elif isinstance(value, (int, float)) and value in (0, 1, 0.0, 1.0):
            x = float(value)
        else:
            raise ValueError(f"BernoulliCusum requires 0 or 1, got {value!r}")

        self.observations += 1
        if x == 1.0:
            self.successes += 1
            llr_hi = math.log(self.p1_high / self.p0)
            llr_lo = math.log(self.p1_low / self.p0)
        else:
            llr_hi = math.log((1.0 - self.p1_high) / (1.0 - self.p0))
            llr_lo = math.log((1.0 - self.p1_low) / (1.0 - self.p0))

        self.g_high = max(0.0, self.g_high + llr_hi)
        self.g_low = max(0.0, self.g_low + llr_lo)

        if self.g_high >= self.h:
            self.change_detected = True
            self.direction = "INCREASE"
        elif self.g_low >= self.h:
            self.change_detected = True
            self.direction = "DECREASE"
        else:
            self.change_detected = False
            self.direction = "NONE"
        return self.change_detected

    def reset(self) -> None:
        self.g_high = 0.0
        self.g_low = 0.0
        self.observations = 0
        self.successes = 0
        self.change_detected = False
        self.direction = "NONE"

    def statistics(self) -> dict[str, Any]:
        return {
            "detector_type": "BernoulliCusum",
            "observations": self.observations,
            "observed_rate": round(self.successes / self.observations, 6) if self.observations else None,
            "baseline_p0": self.p0,
            "g_high": round(self.g_high, 6),
            "g_low": round(self.g_low, 6),
            "threshold_h": self.h,
            "change_detected": self.change_detected,
            "direction": self.direction,
        }

    def export_state(self) -> dict[str, Any]:
        return {
            "detector_type": "BernoulliCusum",
            "p0": self.p0,
            "p1_high": self.p1_high,
            "p1_low": self.p1_low,
            "h": self.h,
            "g_high": self.g_high,
            "g_low": self.g_low,
            "observations": self.observations,
            "successes": self.successes,
        }


class GaussianCusum:
    """Standardized two-sided CUSUM for continuous observations with known/calibrated (mean0, sd0)."""

    def __init__(
        self,
        mean0: float = 0.94,
        sd0: float = 3.88,
        k: float = 0.5,
        h: float = 8.0,
    ) -> None:
        if not math.isfinite(mean0):
            raise ValueError(f"mean0 must be finite, got {mean0!r}")
        if not math.isfinite(sd0) or sd0 <= 0.0:
            raise ValueError(f"sd0 must be finite and > 0, got {sd0!r}")
        if not math.isfinite(k) or k < 0.0 or not math.isfinite(h) or h <= 0.0:
            raise ValueError(f"k must be >= 0 and h > 0, got k={k!r}, h={h!r}")

        self.mean0 = float(mean0)
        self.sd0 = float(sd0)
        self.k = float(k)
        self.h = float(h)
        self.g_high = 0.0
        self.g_low = 0.0
        self.observations = 0
        self.change_detected = False
        self.direction: str = "NONE"

    def update(self, value: float) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"value must be a finite number, got {value!r}")
        self.observations += 1
        z = (float(value) - self.mean0) / self.sd0
        self.g_high = max(0.0, self.g_high + z - self.k)
        self.g_low = max(0.0, self.g_low - z - self.k)

        if self.g_high >= self.h:
            self.change_detected = True
            self.direction = "INCREASE"
        elif self.g_low >= self.h:
            self.change_detected = True
            self.direction = "DECREASE"
        else:
            self.change_detected = False
            self.direction = "NONE"
        return self.change_detected

    def reset(self) -> None:
        self.g_high = 0.0
        self.g_low = 0.0
        self.observations = 0
        self.change_detected = False
        self.direction = "NONE"

    def statistics(self) -> dict[str, Any]:
        return {
            "detector_type": "GaussianCusum",
            "observations": self.observations,
            "baseline_mean": self.mean0,
            "baseline_sd": self.sd0,
            "g_high": round(self.g_high, 6),
            "g_low": round(self.g_low, 6),
            "threshold_h": self.h,
            "change_detected": self.change_detected,
            "direction": self.direction,
        }

    def export_state(self) -> dict[str, Any]:
        return {
            "detector_type": "GaussianCusum",
            "mean0": self.mean0,
            "sd0": self.sd0,
            "k": self.k,
            "h": self.h,
            "g_high": self.g_high,
            "g_low": self.g_low,
            "observations": self.observations,
        }


class EwmaDetector:
    """Exponentially Weighted Moving Average control chart for gradual drift detection."""

    def __init__(
        self,
        mean0: float = 0.94,
        sd0: float = 3.88,
        lam: float = 0.05,
        limit_sigma: float = 3.0,
    ) -> None:
        if not math.isfinite(mean0) or not math.isfinite(sd0) or sd0 <= 0.0:
            raise ValueError("mean0 must be finite and sd0 > 0")
        if not math.isfinite(lam) or not (0.0 < lam <= 1.0):
            raise ValueError(f"lam must be in (0, 1], got {lam!r}")
        if not math.isfinite(limit_sigma) or limit_sigma <= 0.0:
            raise ValueError(f"limit_sigma must be > 0, got {limit_sigma!r}")

        self.mean0 = float(mean0)
        self.sd0 = float(sd0)
        self.lam = float(lam)
        self.limit_sigma = float(limit_sigma)
        self.ewma = float(mean0)
        self.observations = 0
        self.change_detected = False
        self.direction: str = "NONE"

    def _current_half_width(self) -> float:
        factor = (self.lam / (2.0 - self.lam)) * (1.0 - (1.0 - self.lam) ** (2 * self.observations))
        return self.limit_sigma * self.sd0 * math.sqrt(max(0.0, factor))

    def update(self, value: float) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"value must be a finite number, got {value!r}")
        self.observations += 1
        self.ewma = self.lam * float(value) + (1.0 - self.lam) * self.ewma
        hw = self._current_half_width()
        if self.ewma > self.mean0 + hw:
            self.change_detected = True
            self.direction = "INCREASE"
        elif self.ewma < self.mean0 - hw:
            self.change_detected = True
            self.direction = "DECREASE"
        else:
            self.change_detected = False
            self.direction = "NONE"
        return self.change_detected

    def reset(self) -> None:
        self.ewma = self.mean0
        self.observations = 0
        self.change_detected = False
        self.direction = "NONE"

    def statistics(self) -> dict[str, Any]:
        hw = self._current_half_width() if self.observations > 0 else 0.0
        return {
            "detector_type": "EwmaDetector",
            "observations": self.observations,
            "ewma": round(self.ewma, 6),
            "ucl": round(self.mean0 + hw, 6),
            "lcl": round(self.mean0 - hw, 6),
            "change_detected": self.change_detected,
            "direction": self.direction,
        }

    def export_state(self) -> dict[str, Any]:
        return {
            "detector_type": "EwmaDetector",
            "mean0": self.mean0,
            "sd0": self.sd0,
            "lam": self.lam,
            "limit_sigma": self.limit_sigma,
            "ewma": self.ewma,
            "observations": self.observations,
        }
