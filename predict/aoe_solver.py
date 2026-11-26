"""Optimal AoE splash-cluster and Drill/Laser beam-angle aim solvers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from harness.types import TargetState
from predict.ballistics import Bounds


@dataclass(frozen=True)
class AoeSolution:
    """Optimal aim coordinate and covered cluster metrics for AoE/beam weapons."""

    aim_x: float
    aim_y: float
    covered_count: int
    total_ev: float
    mode: str


class AoeClusterSolver:
    """Computes splash-radius circle centers (Bomb/Vortex) and max-EV ray sweeps (Laser/Drill)."""

    @staticmethod
    def best_splash_point(
        targets: Sequence[TargetState],
        *,
        splash_radius_px: float = 135.0,
        bounds: Bounds | None = None,
    ) -> AoeSolution | None:
        """Select aim coordinate maximizing sum of ``ev_score`` within ``splash_radius_px``."""
        if not targets:
            return None

        r = max(10.0, float(splash_radius_px))
        # Candidate centers: every target position + pairwise midpoints within 2*R.
        candidates: list[tuple[float, float]] = [(float(t.x), float(t.y)) for t in targets]
        n = len(targets)
        for i in range(n):
            ti = targets[i]
            for j in range(i + 1, n):
                tj = targets[j]
                if math.hypot(ti.x - tj.x, ti.y - tj.y) <= 2.0 * r:
                    candidates.append(((ti.x + tj.x) * 0.5, (ti.y + tj.y) * 0.5))

        best_ev = -1.0
        best_count = 0
        best_pt = (float(targets[0].x), float(targets[0].y))

        for cx, cy in candidates:
            if bounds is not None:
                x1, y1, x2, y2 = bounds
                cx = max(x1, min(x2, cx))
                cy = max(y1, min(y2, cy))
            ev_sum = 0.0
            cnt = 0
            wx = 0.0
            wy = 0.0
            for t in targets:
                if math.hypot(float(t.x) - cx, float(t.y) - cy) <= r:
                    w = max(0.01, float(t.ev_score))
                    ev_sum += w
                    cnt += 1
                    wx += float(t.x) * w
                    wy += float(t.y) * w
            if ev_sum > best_ev or (abs(ev_sum - best_ev) <= 1e-9 and cnt > best_count):
                chosen_pt = (cx, cy)
                chosen_ev = ev_sum
                chosen_cnt = cnt
                # Only refine to EV-weighted centroid if it preserves or improves actual covered EV & count.
                if ev_sum > 0.0:
                    rx, ry = wx / ev_sum, wy / ev_sum
                    if bounds is not None:
                        x1, y1, x2, y2 = bounds
                        rx = max(x1, min(x2, rx))
                        ry = max(y1, min(y2, ry))
                    ref_ev = 0.0
                    ref_cnt = 0
                    for t in targets:
                        if math.hypot(float(t.x) - rx, float(t.y) - ry) <= r:
                            ref_ev += max(0.01, float(t.ev_score))
                            ref_cnt += 1
                    if ref_ev >= ev_sum - 1e-9 and ref_cnt >= cnt:
                        chosen_pt = (rx, ry)
                        chosen_ev = ref_ev
                        chosen_cnt = ref_cnt
                best_ev = chosen_ev
                best_count = chosen_cnt
                best_pt = chosen_pt

        return AoeSolution(
            aim_x=round(best_pt[0], 2),
            aim_y=round(best_pt[1], 2),
            covered_count=best_count,
            total_ev=round(best_ev, 4),
            mode="SPLASH_CLUSTER",
        )

    @staticmethod
    def best_beam_angle(
        origin_x: float,
        origin_y: float,
        targets: Sequence[TargetState],
        *,
        beam_half_width_px: float = 38.0,
        bounds: Bounds | None = None,
    ) -> AoeSolution | None:
        """Select beam aim coordinate maximizing total EV intercepted along a Laser/Drill ray."""
        if not targets:
            return None

        ox, oy = float(origin_x), float(origin_y)
        hw = max(5.0, float(beam_half_width_px))
        best_ev = -1.0
        best_count = 0
        best_pt = (float(targets[0].x), float(targets[0].y))

        for anchor in targets:
            dx = float(anchor.x) - ox
            dy = float(anchor.y) - oy
            norm = math.hypot(dx, dy)
            if norm <= 1e-6:
                continue
            ux, uy = dx / norm, dy / norm

            ev_sum = 0.0
            cnt = 0
            for t in targets:
                tx = float(t.x) - ox
                ty = float(t.y) - oy
                proj = tx * ux + ty * uy
                if proj < 0.0:
                    continue
                perp = abs(tx * (-uy) + ty * ux)
                if perp <= hw + max(8.0, float(t.hitbox_radius_px) * 0.5):
                    ev_sum += max(0.01, float(t.ev_score))
                    cnt += 1

            if ev_sum > best_ev or (abs(ev_sum - best_ev) <= 1e-9 and cnt > best_count):
                best_ev = ev_sum
                best_count = cnt
                ax, ay = float(anchor.x), float(anchor.y)
                if bounds is not None:
                    x1, y1, x2, y2 = bounds
                    ax = max(x1, min(x2, ax))
                    ay = max(y1, min(y2, ay))
                best_pt = (ax, ay)

        return AoeSolution(
            aim_x=round(best_pt[0], 2),
            aim_y=round(best_pt[1], 2),
            covered_count=best_count,
            total_ev=round(best_ev, 4),
            mode="BEAM_SWEEP",
        )
