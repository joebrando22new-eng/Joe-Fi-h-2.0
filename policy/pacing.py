"""Human-like shot jitter, micro-pauses, cold-streak cooldowns, and auto-resuming full breaks."""

from __future__ import annotations

from dataclasses import dataclass
import random
import time


@dataclass(frozen=True)
class PacingDecision:
    """Scheduling output instructing whether to rest or fire with a jittered interval."""

    should_rest: bool
    rest_remaining_s: float
    jittered_interval_ms: float
    reason: str


class HumanPacingScheduler:
    """Schedules Gaussian shot jitter (+/-18%), micro-pauses, cold cooldowns, and full breaks.

    Timing ranges:
    - Gaussian shot jitter: ``+/- 18%`` around the requested interval
    - Short micro-pauses: ``4-11s`` every ``2.5-5.3m`` (``150-318s``)
    - Cold-streak cooldown: triggered after ``120`` consecutive cold shots
    - Scheduled full breaks: ``2-5m`` (``120-300s``) every ``18-34m`` (``1080-2040s``),
      automatically resuming active play once the break elapses
    """

    def __init__(
        self,
        *,
        jitter_pct: float = 0.18,
        micro_pause_min_s: float = 4.0,
        micro_pause_max_s: float = 11.0,
        micro_interval_min_s: float = 150.0,
        micro_interval_max_s: float = 318.0,
        cold_streak_limit: int = 120,
        cold_cooldown_min_s: float = 20.0,
        cold_cooldown_max_s: float = 45.0,
        full_break_min_s: float = 120.0,
        full_break_max_s: float = 300.0,
        full_break_interval_min_s: float = 1080.0,
        full_break_interval_max_s: float = 2040.0,
        seed: int | None = None,
        start_ts: float | None = None,
    ) -> None:
        if not (0.0 <= jitter_pct <= 0.5):
            raise ValueError(f"jitter_pct must be in [0.0, 0.5], got {jitter_pct!r}")
        if cold_streak_limit < 1:
            raise ValueError(f"cold_streak_limit must be >= 1, got {cold_streak_limit!r}")

        self.jitter_pct: float = float(jitter_pct)
        self.micro_pause_min_s: float = float(micro_pause_min_s)
        self.micro_pause_max_s: float = float(micro_pause_max_s)
        self.micro_interval_min_s: float = float(micro_interval_min_s)
        self.micro_interval_max_s: float = float(micro_interval_max_s)
        self.cold_streak_limit: int = int(cold_streak_limit)
        self.cold_cooldown_min_s: float = float(cold_cooldown_min_s)
        self.cold_cooldown_max_s: float = float(cold_cooldown_max_s)
        self.full_break_min_s: float = float(full_break_min_s)
        self.full_break_max_s: float = float(full_break_max_s)
        self.full_break_interval_min_s: float = float(full_break_interval_min_s)
        self.full_break_interval_max_s: float = float(full_break_interval_max_s)

        self._rng = random.Random(seed)
        self._initialized: bool = False
        self._next_micro_pause_ts: float = 0.0
        self._next_full_break_ts: float = 0.0
        self._rest_until_ts: float | None = None
        self._rest_reason: str = ""
        self._cold_streak_shots: int = 0

        if start_ts is not None:
            self._init_schedule(float(start_ts))

    def _init_schedule(self, now: float) -> None:
        self._next_micro_pause_ts = now + self._rng.uniform(
            self.micro_interval_min_s, self.micro_interval_max_s
        )
        self._next_full_break_ts = now + self._rng.uniform(
            self.full_break_interval_min_s, self.full_break_interval_max_s
        )
        self._initialized = True

    @property
    def cold_streak_shots(self) -> int:
        """Current count of consecutive shots taken during a COLD regime."""
        return self._cold_streak_shots

    @property
    def next_micro_pause_ts(self) -> float:
        return self._next_micro_pause_ts

    @property
    def next_full_break_ts(self) -> float:
        return self._next_full_break_ts

    def record_shot(self, is_cold: bool = False) -> None:
        """Track consecutive cold shots for cold-streak cooldown triggering."""
        if is_cold:
            self._cold_streak_shots += 1
        else:
            self._cold_streak_shots = 0

    def _jitter_interval(self, base_interval_ms: float) -> float:
        base = max(1.0, float(base_interval_ms))
        if self.jitter_pct <= 0.0:
            return base
        # Truncated Gaussian within [-jitter_pct, +jitter_pct].
        delta = self._rng.gauss(0.0, self.jitter_pct / 2.0)
        delta = max(-self.jitter_pct, min(self.jitter_pct, delta))
        return max(1.0, round(base * (1.0 + delta), 3))

    def evaluate(
        self,
        base_interval_ms: float = 220.0,
        *,
        now: float | None = None,
    ) -> PacingDecision:
        """Evaluate pacing timers and return a ``PacingDecision``."""
        ts = time.monotonic() if now is None else float(now)
        if not self._initialized:
            self._init_schedule(ts)

        # 1. Active rest window check + automatic resume once finished.
        if self._rest_until_ts is not None:
            if ts < self._rest_until_ts:
                return PacingDecision(
                    should_rest=True,
                    rest_remaining_s=round(self._rest_until_ts - ts, 3),
                    jittered_interval_ms=0.0,
                    reason=self._rest_reason,
                )

            completed_reason = self._rest_reason
            self._rest_until_ts = None
            self._rest_reason = ""

            if completed_reason == "FULL_BREAK":
                self._next_full_break_ts = ts + self._rng.uniform(
                    self.full_break_interval_min_s, self.full_break_interval_max_s
                )
                self._next_micro_pause_ts = max(
                    self._next_micro_pause_ts,
                    ts + self._rng.uniform(self.micro_interval_min_s, self.micro_interval_max_s),
                )
            elif completed_reason == "MICRO_PAUSE":
                self._next_micro_pause_ts = ts + self._rng.uniform(
                    self.micro_interval_min_s, self.micro_interval_max_s
                )

        # 2. Scheduled full break (2-5m every 18-34m).
        if ts >= self._next_full_break_ts:
            dur = self._rng.uniform(self.full_break_min_s, self.full_break_max_s)
            self._rest_until_ts = ts + dur
            self._rest_reason = "FULL_BREAK"
            return PacingDecision(
                should_rest=True,
                rest_remaining_s=round(dur, 3),
                jittered_interval_ms=0.0,
                reason="FULL_BREAK",
            )

        # 3. Cold-streak cooldown (after 120 consecutive cold shots).
        if self._cold_streak_shots >= self.cold_streak_limit:
            dur = self._rng.uniform(self.cold_cooldown_min_s, self.cold_cooldown_max_s)
            self._rest_until_ts = ts + dur
            self._rest_reason = "COLD_STREAK_COOLDOWN"
            self._cold_streak_shots = 0
            return PacingDecision(
                should_rest=True,
                rest_remaining_s=round(dur, 3),
                jittered_interval_ms=0.0,
                reason="COLD_STREAK_COOLDOWN",
            )

        # 4. Short micro-pause (4-11s every 2.5-5.3m).
        if ts >= self._next_micro_pause_ts:
            dur = self._rng.uniform(self.micro_pause_min_s, self.micro_pause_max_s)
            self._rest_until_ts = ts + dur
            self._rest_reason = "MICRO_PAUSE"
            return PacingDecision(
                should_rest=True,
                rest_remaining_s=round(dur, 3),
                jittered_interval_ms=0.0,
                reason="MICRO_PAUSE",
            )

        # 5. Active firing interval with Gaussian +/-18% jitter.
        return PacingDecision(
            should_rest=False,
            rest_remaining_s=0.0,
            jittered_interval_ms=self._jitter_interval(base_interval_ms),
            reason="PLAY",
        )

    next_decision = evaluate

    def reset(self, start_ts: float | None = None) -> None:
        """Reset all rest timers and cold-streak counters."""
        self._rest_until_ts = None
        self._rest_reason = ""
        self._cold_streak_shots = 0
        self._initialized = False
        if start_ts is not None:
            self._init_schedule(float(start_ts))
