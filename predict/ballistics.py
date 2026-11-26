"""Latency estimation and direct/1-bounce ricochet intercept solver."""

from __future__ import annotations

from collections import deque
import math
import statistics
from typing import NamedTuple

from harness.types import TargetState


MIN_RTT_MS: float = 5.0
MAX_RTT_MS: float = 500.0
MAX_FLIGHT_TIME_S: float = 3.0

Bounds = tuple[float, float, float, float]


class InterceptPoint(NamedTuple):
    """Physical screen coordinates for turret aim or 1-bounce wall impact."""

    x: float
    y: float


class RollingRttEstimator:
    """Rolling median round-trip latency estimator clamped to [5.0, 500.0] ms."""

    def __init__(self, window: int = 15, default_rtt_ms: float = 65.0) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window!r}")
        if not math.isfinite(default_rtt_ms):
            raise ValueError(f"default_rtt_ms must be finite, got {default_rtt_ms!r}")

        self._window: int = int(window)
        self._default_rtt_ms: float = self._clamp(float(default_rtt_ms))
        self._samples: deque[float] = deque(maxlen=self._window)

    @staticmethod
    def _clamp(rtt_ms: float) -> float:
        return max(MIN_RTT_MS, min(MAX_RTT_MS, rtt_ms))

    @property
    def estimate_ms(self) -> float:
        """Current rolling median RTT in milliseconds (clamped to [5.0, 500.0])."""
        if not self._samples:
            return self._default_rtt_ms
        return self._clamp(float(statistics.median(self._samples)))

    @property
    def sample_count(self) -> int:
        """Number of RTT observations currently in the rolling window."""
        return len(self._samples)

    def observe(self, dispatch_ts: float, confirmed_ts: float) -> float:
        """Record a dispatch/confirmation timestamp pair (seconds) and return median RTT ms."""
        if not (math.isfinite(dispatch_ts) and math.isfinite(confirmed_ts)):
            return self.estimate_ms
        delta_s = float(confirmed_ts) - float(dispatch_ts)
        if delta_s < 0.0:
            return self.estimate_ms
        rtt_ms = self._clamp(delta_s * 1000.0)
        self._samples.append(rtt_ms)
        return self.estimate_ms

    def reset(self) -> None:
        """Clear all recorded RTT samples."""
        self._samples.clear()


class BallisticsSolver:
    """Lead-target and 1-bounce wall-ricochet intercept solver."""

    def __init__(
        self,
        projectile_speed_px_s: float = 1200.0,
        max_bounces: int = 1,
        lead_bias_ms: float = 0.0,
    ) -> None:
        if not math.isfinite(projectile_speed_px_s) or projectile_speed_px_s <= 0.0:
            raise ValueError(
                f"projectile_speed_px_s must be finite and > 0, got {projectile_speed_px_s!r}"
            )
        if isinstance(max_bounces, bool) or not isinstance(max_bounces, int) or max_bounces < 0:
            raise ValueError(f"max_bounces must be an integer >= 0, got {max_bounces!r}")
        if not math.isfinite(lead_bias_ms):
            raise ValueError(f"lead_bias_ms must be finite, got {lead_bias_ms!r}")

        self.projectile_speed_px_s: float = float(projectile_speed_px_s)
        self.max_bounces: int = max_bounces
        self.lead_bias_ms: float = float(lead_bias_ms)

    def _flight_time_s(
        self,
        dx: float,
        dy: float,
        vx: float,
        vy: float,
    ) -> float:
        """Solve ||(D + V * t)|| = s * t for the smallest non-negative flight time t."""
        s = self.projectile_speed_px_s
        c = dx * dx + dy * dy
        if c <= 1e-12:
            return 0.0

        a = (vx * vx + vy * vy) - (s * s)
        b = 2.0 * (dx * vx + dy * vy)

        if abs(a) <= 1e-9:
            if b < -1e-9:
                return min(MAX_FLIGHT_TIME_S, -c / b)
            return min(MAX_FLIGHT_TIME_S, math.sqrt(c) / s)

        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            return min(MAX_FLIGHT_TIME_S, math.sqrt(c) / s)

        sqrt_disc = math.sqrt(disc)
        r1 = (-b - sqrt_disc) / (2.0 * a)
        r2 = (-b + sqrt_disc) / (2.0 * a)
        non_neg = [r for r in (r1, r2) if r >= 0.0]
        if not non_neg:
            return min(MAX_FLIGHT_TIME_S, math.sqrt(c) / s)
        return min(MAX_FLIGHT_TIME_S, min(non_neg))

    @staticmethod
    def _clamp_to_bounds(x: float, y: float, bounds: Bounds) -> tuple[float, float]:
        x1, y1, x2, y2 = bounds
        return max(x1, min(x2, x)), max(y1, min(y2, y))

    def _solve_single_bounce(
        self,
        origin_x: float,
        origin_y: float,
        px_tau: float,
        py_tau: float,
        vx: float,
        vy: float,
        direct_aim_x: float,
        direct_aim_y: float,
        bounds: Bounds,
    ) -> InterceptPoint | None:
        """Mirror target trajectory across the closest valid side/top wall and solve exact 1-bounce hit."""
        x1, y1, x2, y2 = (float(v) for v in bounds)
        if x2 <= x1 or y2 <= y1:
            return None

        # Rank side/top walls by distance to predicted direct intercept.
        candidates: list[tuple[float, str]] = [
            (abs(direct_aim_x - x1), "left"),
            (abs(x2 - direct_aim_x), "right"),
            (abs(direct_aim_y - y1), "top"),
        ]
        candidates.sort(key=lambda item: item[0])

        for _, wall in candidates:
            if wall == "left":
                if origin_x <= x1 + 1e-6:
                    continue
                m_px = 2.0 * x1 - px_tau
                t_b = self._flight_time_s(m_px - origin_x, py_tau - origin_y, -vx, vy)
                ix, iy = self._clamp_to_bounds(px_tau + vx * t_b, py_tau + vy * t_b, bounds)
                mirror_x = 2.0 * x1 - ix
                denom = mirror_x - origin_x
                if abs(denom) <= 1e-9:
                    continue
                u = (x1 - origin_x) / denom
                if u < 0.0 or u > 1.0:
                    continue
                hit_y = max(y1, min(y2, origin_y + u * (iy - origin_y)))
                return InterceptPoint(x1, hit_y)

            if wall == "right":
                if origin_x >= x2 - 1e-6:
                    continue
                m_px = 2.0 * x2 - px_tau
                t_b = self._flight_time_s(m_px - origin_x, py_tau - origin_y, -vx, vy)
                ix, iy = self._clamp_to_bounds(px_tau + vx * t_b, py_tau + vy * t_b, bounds)
                mirror_x = 2.0 * x2 - ix
                denom = mirror_x - origin_x
                if abs(denom) <= 1e-9:
                    continue
                u = (x2 - origin_x) / denom
                if u < 0.0 or u > 1.0:
                    continue
                hit_y = max(y1, min(y2, origin_y + u * (iy - origin_y)))
                return InterceptPoint(x2, hit_y)

            if wall == "top":
                if origin_y <= y1 + 1e-6:
                    continue
                m_py = 2.0 * y1 - py_tau
                t_b = self._flight_time_s(px_tau - origin_x, m_py - origin_y, vx, -vy)
                ix, iy = self._clamp_to_bounds(px_tau + vx * t_b, py_tau + vy * t_b, bounds)
                mirror_y = 2.0 * y1 - iy
                denom = mirror_y - origin_y
                if abs(denom) <= 1e-9:
                    continue
                u = (y1 - origin_y) / denom
                if u < 0.0 or u > 1.0:
                    continue
                hit_x = max(x1, min(x2, origin_x + u * (ix - origin_x)))
                return InterceptPoint(hit_x, y1)

        return None

    @staticmethod
    def scaled_speed_for_width(playfield_width: float, base_speed_1360: float = 1200.0) -> float:
        """Scale projectile speed linearly to current playfield width relative to 1360px baseline."""
        w = max(320.0, float(playfield_width))
        return max(300.0, float(base_speed_1360) * (w / 1360.0))

    def solve_bounce_candidates(
        self,
        origin_x: float,
        origin_y: float,
        target: TargetState,
        rtt_ms: float,
        bounds: Bounds,
    ) -> list[tuple[str, InterceptPoint, InterceptPoint, float]]:
        """Return valid 1-bounce ``(wall, wall_pt, target_impact_pt, total_dist)`` options sorted shortest-first."""
        if self.max_bounces < 1:
            return []
        x1, y1, x2, y2 = (float(v) for v in bounds)
        if x2 <= x1 or y2 <= y1:
            return []
        norm_bounds = (x1, y1, x2, y2)

        ox, oy = float(origin_x), float(origin_y)
        vx, vy = float(target.vx), float(target.vy)
        latency_s = max(0.0, (float(rtt_ms) + self.lead_bias_ms) / 1000.0)
        px_tau = float(target.x) + vx * latency_s
        py_tau = float(target.y) + vy * latency_s

        results: list[tuple[str, InterceptPoint, InterceptPoint, float]] = []
        for wall in ("left", "right", "top", "bottom"):
            if wall == "left":
                if ox <= x1 + 1e-6:
                    continue
                m_px = 2.0 * x1 - px_tau
                t_b = self._flight_time_s(m_px - ox, py_tau - oy, -vx, vy)
                ix, iy = self._clamp_to_bounds(px_tau + vx * t_b, py_tau + vy * t_b, norm_bounds)
                denom = (2.0 * x1 - ix) - ox
                if abs(denom) <= 1e-9:
                    continue
                u = (x1 - ox) / denom
                if not (0.0 <= u <= 1.0):
                    continue
                wall_pt = InterceptPoint(x1, max(y1, min(y2, oy + u * (iy - oy))))
            elif wall == "right":
                if ox >= x2 - 1e-6:
                    continue
                m_px = 2.0 * x2 - px_tau
                t_b = self._flight_time_s(m_px - ox, py_tau - oy, -vx, vy)
                ix, iy = self._clamp_to_bounds(px_tau + vx * t_b, py_tau + vy * t_b, norm_bounds)
                denom = (2.0 * x2 - ix) - ox
                if abs(denom) <= 1e-9:
                    continue
                u = (x2 - ox) / denom
                if not (0.0 <= u <= 1.0):
                    continue
                wall_pt = InterceptPoint(x2, max(y1, min(y2, oy + u * (iy - oy))))
            elif wall == "top":
                if oy <= y1 + 1e-6:
                    continue
                m_py = 2.0 * y1 - py_tau
                t_b = self._flight_time_s(px_tau - ox, m_py - oy, vx, -vy)
                ix, iy = self._clamp_to_bounds(px_tau + vx * t_b, py_tau + vy * t_b, norm_bounds)
                denom = (2.0 * y1 - iy) - oy
                if abs(denom) <= 1e-9:
                    continue
                u = (y1 - oy) / denom
                if not (0.0 <= u <= 1.0):
                    continue
                wall_pt = InterceptPoint(max(x1, min(x2, ox + u * (ix - ox))), y1)
            else:
                if oy >= y2 - 1e-6:
                    continue
                m_py = 2.0 * y2 - py_tau
                t_b = self._flight_time_s(px_tau - ox, m_py - oy, vx, -vy)
                ix, iy = self._clamp_to_bounds(px_tau + vx * t_b, py_tau + vy * t_b, norm_bounds)
                denom = (2.0 * y2 - iy) - oy
                if abs(denom) <= 1e-9:
                    continue
                u = (y2 - oy) / denom
                if not (0.0 <= u <= 1.0):
                    continue
                wall_pt = InterceptPoint(max(x1, min(x2, ox + u * (ix - ox))), y2)

            impact_pt = InterceptPoint(ix, iy)
            total_dist = math.hypot(wall_pt.x - ox, wall_pt.y - oy) + math.hypot(
                impact_pt.x - wall_pt.x, impact_pt.y - wall_pt.y
            )
            results.append((wall, wall_pt, impact_pt, total_dist))

        results.sort(key=lambda item: item[3])
        return results

    def solve_intercept(
        self,
        origin_x: float,
        origin_y: float,
        target: TargetState,
        rtt_ms: float,
        bounds: Bounds | None = None,
        prefer_ricochet: bool = False,
    ) -> InterceptPoint:
        """Compute direct aim point or exact 1-bounce wall impact point for a moving target."""
        ox = float(origin_x)
        oy = float(origin_y)
        vx = float(target.vx)
        vy = float(target.vy)
        latency_s = max(0.0, (float(rtt_ms) + self.lead_bias_ms) / 1000.0)

        px_tau = float(target.x) + vx * latency_s
        py_tau = float(target.y) + vy * latency_s

        flight_s = self._flight_time_s(px_tau - ox, py_tau - oy, vx, vy)
        aim_x = px_tau + vx * flight_s
        aim_y = py_tau + vy * flight_s

        if bounds is not None:
            x1, y1, x2, y2 = (float(v) for v in bounds)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid bounds (must satisfy x2 > x1 and y2 > y1): {bounds!r}")
            norm_bounds = (x1, y1, x2, y2)
            aim_x, aim_y = self._clamp_to_bounds(aim_x, aim_y, norm_bounds)

            if prefer_ricochet and self.max_bounces >= 1:
                bounce_pt = self._solve_single_bounce(
                    ox, oy, px_tau, py_tau, vx, vy, aim_x, aim_y, norm_bounds
                )
                if bounce_pt is not None:
                    return bounce_pt

        return InterceptPoint(aim_x, aim_y)
