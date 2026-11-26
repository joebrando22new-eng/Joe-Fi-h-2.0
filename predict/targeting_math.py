"""Line-of-sight (LOS) obstruction analysis, dynamic ricochet routing, and ETK/TTE cutoff."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from harness.types import TargetState
from predict.ballistics import BallisticsSolver, Bounds, InterceptPoint


@dataclass(frozen=True)
class LosAssessment:
    """Line-of-sight and dynamic ricochet bank decision for a shot."""

    clear_direct: bool
    blocker_id: int | None
    aim_point: InterceptPoint
    used_ricochet: bool
    ricochet_clear: bool
    ricochet_wall: str | None = None
    aim_blocked_by_forbidden: bool = False


@dataclass(frozen=True)
class KillFeasibility:
    """Geometric Time-to-Exit (TTE) vs. Estimated Time to Kill (ETK) sunk-cost assessment."""

    time_to_exit_s: float
    estimated_ttk_s: float
    kill_prob: float
    should_engage: bool
    reason: str


def point_in_forbidden_zones(
    x: float,
    y: float,
    forbidden_zones: Sequence[Bounds],
    *,
    margin_px: float = 0.0,
) -> bool:
    """Return True if ``(x, y)`` lies inside (or within ``margin_px`` of) any forbidden zone."""
    if not forbidden_zones:
        return False
    px, py = float(x), float(y)
    m = max(0.0, float(margin_px))
    for zone in forbidden_zones:
        x1, y1, x2, y2 = (float(v) for v in zone)
        if (x1 - m) <= px <= (x2 + m) and (y1 - m) <= py <= (y2 + m):
            return True
    return False


def segment_intersects_circle(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    radius: float,
) -> bool:
    """Return True if line segment AB intersects or lies inside circle (C, radius)."""
    r = max(0.0, float(radius))
    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return math.hypot(cx - ax, cy - ay) <= r
    t = ((cx - ax) * dx + (cy - ay) * dy) / seg_len_sq
    t = max(0.0, min(1.0, t))
    px = ax + t * dx
    py = ay + t * dy
    return math.hypot(cx - px, cy - py) <= r


class LosAnalyzer:
    """Checks direct LOS against foreground blockers and dynamically banks 1-bounce ricochets."""

    def __init__(self, bullet_radius_px: float = 10.0) -> None:
        self.bullet_radius_px: float = max(1.0, float(bullet_radius_px))

    def _first_blocker(
        self,
        ax: float,
        ay: float,
        bx: float,
        by: float,
        *,
        target_id: int,
        obstacles: Sequence[TargetState],
    ) -> int | None:
        for obs in obstacles:
            if obs.target_id == target_id:
                continue
            r = max(10.0, float(obs.hitbox_radius_px)) + self.bullet_radius_px
            if segment_intersects_circle(ax, ay, bx, by, float(obs.x), float(obs.y), r):
                return int(obs.target_id)
        return None

    def resolve_aim(
        self,
        origin_x: float,
        origin_y: float,
        target: TargetState,
        obstacles: Sequence[TargetState],
        *,
        solver: BallisticsSolver,
        rtt_ms: float,
        bounds: Bounds | None = None,
        prefer_ricochet: bool = False,
        forbidden_zones: Sequence[Bounds] = (),
    ) -> LosAssessment:
        """Compute direct aim; if blocked or forbidden, bank off the clearest safe 1-bounce wall."""
        ox, oy = float(origin_x), float(origin_y)
        direct_aim = solver.solve_intercept(
            ox, oy, target, rtt_ms=rtt_ms, bounds=bounds, prefer_ricochet=False
        )
        direct_forbidden = point_in_forbidden_zones(
            direct_aim.x, direct_aim.y, forbidden_zones, margin_px=6.0
        )
        blocker = self._first_blocker(
            ox, oy, direct_aim.x, direct_aim.y, target_id=target.target_id, obstacles=obstacles
        )

        # Direct line of sight is unobstructed, safe from forbidden HUD zones, and ricochet not forced.
        if blocker is None and not direct_forbidden and not prefer_ricochet:
            return LosAssessment(
                clear_direct=True,
                blocker_id=None,
                aim_point=direct_aim,
                used_ricochet=False,
                ricochet_clear=False,
                aim_blocked_by_forbidden=False,
            )

        # Evaluate 1-bounce wall reflections skipping any wall bounce inside forbidden HUD zones.
        if bounds is not None and solver.max_bounces >= 1:
            candidates = solver.solve_bounce_candidates(ox, oy, target, rtt_ms=rtt_ms, bounds=bounds)
            for wall, wall_pt, impact_pt, _ in candidates:
                if point_in_forbidden_zones(wall_pt.x, wall_pt.y, forbidden_zones, margin_px=6.0):
                    continue
                b1 = self._first_blocker(
                    ox, oy, wall_pt.x, wall_pt.y, target_id=target.target_id, obstacles=obstacles
                )
                if b1 is not None:
                    continue
                b2 = self._first_blocker(
                    wall_pt.x,
                    wall_pt.y,
                    impact_pt.x,
                    impact_pt.y,
                    target_id=target.target_id,
                    obstacles=obstacles,
                )
                if b2 is None:
                    return LosAssessment(
                        clear_direct=(blocker is None and not direct_forbidden),
                        blocker_id=blocker,
                        aim_point=wall_pt,
                        used_ricochet=True,
                        ricochet_clear=True,
                        ricochet_wall=wall,
                        aim_blocked_by_forbidden=False,
                    )

        return LosAssessment(
            clear_direct=(blocker is None and not direct_forbidden),
            blocker_id=blocker,
            aim_point=direct_aim,
            used_ricochet=False,
            ricochet_clear=False,
            aim_blocked_by_forbidden=direct_forbidden,
        )


class EtkEvaluator:
    """Estimates geometric Time-to-Exit (TTE) vs. Estimated Time to Kill (ETK) for sunk-cost cutoff."""

    def __init__(
        self,
        *,
        safety_margin_ratio: float = 0.85,
        default_stationary_tte_s: float = 10.0,
    ) -> None:
        self.safety_margin_ratio: float = max(0.1, min(1.0, float(safety_margin_ratio)))
        self.default_stationary_tte_s: float = max(1.0, float(default_stationary_tte_s))

    def estimate_time_to_exit_s(
        self,
        target: TargetState,
        bounds: Bounds,
    ) -> float:
        """Compute exact ray time (seconds) until a moving target exits ``bounds``."""
        x1, y1, x2, y2 = (float(v) for v in bounds)
        px, py = float(target.x), float(target.y)
        vx, vy = float(target.vx), float(target.vy)

        if px < x1 or px > x2 or py < y1 or py > y2:
            return 0.0

        times: list[float] = []
        if vx > 1e-3:
            times.append((x2 - px) / vx)
        elif vx < -1e-3:
            times.append((x1 - px) / vx)
        if vy > 1e-3:
            times.append((y2 - py) / vy)
        elif vy < -1e-3:
            times.append((y1 - py) / vy)

        if not times:
            return self.default_stationary_tte_s
        return max(0.0, min(times))

    def evaluate(
        self,
        target: TargetState,
        bounds: Bounds,
        *,
        cadence_ms: float = 220.0,
        bullets_already_fired: int = 0,
        max_bullets: int = 12,
        hit_probability: float = 0.82,
        free_aoe_active: bool = False,
    ) -> KillFeasibility:
        """Assess whether ``target`` can realistically be killed before exiting the playfield."""
        tte = self.estimate_time_to_exit_s(target, bounds)
        if free_aoe_active:
            return KillFeasibility(
                time_to_exit_s=round(tte, 3),
                estimated_ttk_s=0.0,
                kill_prob=1.0,
                should_engage=True,
                reason="FREE_AOE_OVERRIDE",
            )

        # Estimate remaining hits required from species multiplier + observed softening.
        mult = max(1.0, float(target.multiplier))
        if target.is_boss:
            est_total_hits = max(6.0, min(float(max_bullets) * 1.4, math.sqrt(mult) * 1.15))
        else:
            est_total_hits = max(1.5, min(float(max_bullets), math.sqrt(mult) * 0.95))

        softened_hits = float(bullets_already_fired) + float(target.external_damage_score) * 0.75
        remaining_hits = max(1.0, est_total_hits - softened_hits)

        shots_per_sec = 1000.0 / max(60.0, float(cadence_ms))
        effective_hits_per_sec = max(0.25, shots_per_sec * max(0.2, min(1.0, float(hit_probability))))
        etk = remaining_hits / effective_hits_per_sec

        budget_tte = tte * self.safety_margin_ratio
        if tte <= 0.05 or etk > budget_tte:
            kill_prob = max(0.0, min(1.0, budget_tte / max(etk, 1e-6)))
            return KillFeasibility(
                time_to_exit_s=round(tte, 3),
                estimated_ttk_s=round(etk, 3),
                kill_prob=round(kill_prob, 3),
                should_engage=False,
                reason="UNREACHABLE_BEFORE_EXIT",
            )

        kill_prob = min(0.99, max(0.15, 1.0 - 0.45 * (etk / max(budget_tte, 1e-6))))
        return KillFeasibility(
            time_to_exit_s=round(tte, 3),
            estimated_ttk_s=round(etk, 3),
            kill_prob=round(kill_prob, 3),
            should_engage=True,
            reason="FEASIBLE",
        )
