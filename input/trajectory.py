"""Smooth user-space turret cursor trajectory kinematics (standard Win32 APIs only).

Uses only standard user-space ``user32.SetCursorPos`` and ``input.emit.click_screen``
for smooth cubic Bezier cursor traversal, angular velocity limiting around the turret
pivot, target-switch reaction pacing, and bounded inner-hitbox dispersion.
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import math
import random
import sys
import threading
import time
from typing import Callable

from input.emit import click_screen

Bounds = tuple[float, float, float, float]


@dataclass(frozen=True)
class CursorPoint:
    """Single waypoint along a smooth cursor trajectory."""

    x: float
    y: float
    dt_s: float


def set_cursor_pos(x: int | float, y: int | float) -> bool:
    """Move cursor to physical screen coordinates using standard user-space Win32 SetCursorPos."""
    if isinstance(x, bool) or isinstance(y, bool):
        return False
    if not (math.isfinite(float(x)) and math.isfinite(float(y))):
        return False
    if sys.platform != "win32":
        return False
    try:
        from ctypes import wintypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        user32.SetCursorPos.restype = wintypes.BOOL
        return bool(user32.SetCursorPos(int(round(float(x))), int(round(float(y)))))
    except (AttributeError, OSError, ValueError):
        return False


def _get_cursor_pos() -> tuple[float, float] | None:
    if sys.platform != "win32":
        return None
    try:
        from ctypes import wintypes

        pt = wintypes.POINT()
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user32.GetCursorPos.restype = wintypes.BOOL
        if user32.GetCursorPos(ctypes.byref(pt)):
            return (float(pt.x), float(pt.y))
    except (AttributeError, OSError, ValueError):
        return None
    return None


class TurretCursorController:
    """Computes and executes smooth user-space cursor arcs toward moving fish targets."""

    def __init__(
        self,
        *,
        max_angular_vel_deg_s: float = 240.0,
        switch_delay_ms: tuple[float, float] = (65.0, 140.0),
        hitbox_jitter_sigma: float = 0.22,
        steps: int = 8,
        max_move_duration_s: float = 0.16,
        min_move_duration_s: float = 0.014,
        seed: int | None = None,
    ) -> None:
        self.max_angular_vel_deg_s: float = max(30.0, float(max_angular_vel_deg_s))
        lo_ms, hi_ms = float(switch_delay_ms[0]), float(switch_delay_ms[1])
        self.switch_delay_ms: tuple[float, float] = (max(0.0, min(lo_ms, hi_ms)), max(0.0, max(lo_ms, hi_ms)))
        self.hitbox_jitter_sigma: float = max(0.0, float(hitbox_jitter_sigma))
        self.steps: int = max(2, int(steps))
        self.max_move_duration_s: float = max(0.02, float(max_move_duration_s))
        self.min_move_duration_s: float = max(0.004, min(float(min_move_duration_s), self.max_move_duration_s))

        self._rng = random.Random(seed)
        self._current_pos: tuple[float, float] | None = None
        self._last_target_id: int | None = None

    def reset(self) -> None:
        self._current_pos = None
        self._last_target_id = None

    @property
    def current_pos(self) -> tuple[float, float] | None:
        return self._current_pos

    @staticmethod
    def _in_forbidden(
        x: float,
        y: float,
        forbidden_zones: tuple[Bounds, ...] | list[Bounds],
    ) -> bool:
        for z in forbidden_zones:
            if float(z[0]) <= x <= float(z[2]) and float(z[1]) <= y <= float(z[3]):
                return True
        return False

    def jitter_target_point(
        self,
        aim_x: float,
        aim_y: float,
        *,
        hitbox_radius_px: float = 20.0,
        bounds: Bounds | None = None,
        forbidden_zones: tuple[Bounds, ...] | list[Bounds] = (),
    ) -> tuple[float, float]:
        """Apply bounded Gaussian dispersion strictly within the inner 65% of the target hitbox."""
        ax, ay = float(aim_x), float(aim_y)
        r = max(0.0, float(hitbox_radius_px))
        if self.hitbox_jitter_sigma <= 0.0 or r <= 1.0:
            jx, jy = ax, ay
        else:
            sigma = r * self.hitbox_jitter_sigma
            dx = self._rng.gauss(0.0, sigma)
            dy = self._rng.gauss(0.0, sigma)
            max_offset = r * 0.65
            mag = math.hypot(dx, dy)
            if mag > max_offset and mag > 1e-6:
                scale = max_offset / mag
                dx *= scale
                dy *= scale
            jx, jy = ax + dx, ay + dy

        if bounds is not None:
            x1, y1, x2, y2 = (float(v) for v in bounds)
            jx = max(x1, min(x2, jx))
            jy = max(y1, min(y2, jy))
            ax = max(x1, min(x2, ax))
            ay = max(y1, min(y2, ay))

        if forbidden_zones and self._in_forbidden(jx, jy, forbidden_zones):
            jx, jy = ax, ay
        return (round(jx, 2), round(jy, 2))

    def compute_switch_delay_s(self, target_id: int | None) -> float:
        """Return a natural target-switch reaction pause when acquiring a new target ID."""
        if (
            target_id is None
            or self._last_target_id is None
            or int(target_id) == self._last_target_id
        ):
            return 0.0
        lo, hi = self.switch_delay_ms
        if hi <= 0.0:
            return 0.0
        mid = 0.5 * (lo + hi)
        sigma = max(1.0, (hi - lo) / 4.0)
        delay_ms = max(lo, min(hi, self._rng.gauss(mid, sigma)))
        return delay_ms / 1000.0

    def plan_trajectory(
        self,
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        *,
        turret_origin: tuple[float, float] | None = None,
        steps: int | None = None,
    ) -> list[CursorPoint]:
        """Generate cubic Bezier waypoints with angular velocity clamping around ``turret_origin``."""
        sx, sy = float(start_x), float(start_y)
        ex, ey = float(end_x), float(end_y)
        n = max(2, int(steps if steps is not None else self.steps))

        dx = ex - sx
        dy = ey - sy
        dist = math.hypot(dx, dy)
        if dist < 2.0:
            return [CursorPoint(x=ex, y=ey, dt_s=0.0)]

        # Compute angular slew around turret pivot if provided, else linear speed fallback.
        if turret_origin is not None:
            ox, oy = float(turret_origin[0]), float(turret_origin[1])
            a0 = math.atan2(sy - oy, sx - ox)
            a1 = math.atan2(ey - oy, ex - ox)
            delta_rad = abs(math.atan2(math.sin(a1 - a0), math.cos(a1 - a0)))
            delta_deg = math.degrees(delta_rad)
            ang_dur = delta_deg / self.max_angular_vel_deg_s
        else:
            ang_dur = 0.0

        lin_dur = dist / 2400.0
        total_dur = max(self.min_move_duration_s, min(self.max_move_duration_s, max(ang_dur, lin_dur)))

        # Subtle curved arc via cubic Bezier control points with bounded perpendicular bow.
        nx, ny = -dy / dist, dx / dist
        bow_mag = min(28.0, dist * 0.12) * self._rng.uniform(-1.0, 1.0)
        c1x = sx + dx * 0.33 + nx * bow_mag
        c1y = sy + dy * 0.33 + ny * bow_mag
        c2x = sx + dx * 0.67 + nx * (bow_mag * 0.6)
        c2y = sy + dy * 0.67 + ny * (bow_mag * 0.6)

        waypoints: list[CursorPoint] = []
        prev_u = 0.0
        for idx in range(1, n + 1):
            raw_t = idx / n
            # Smoothstep ease-in-out parameterization.
            u = raw_t * raw_t * (3.0 - 2.0 * raw_t)
            omt = 1.0 - u
            px = (
                (omt ** 3) * sx
                + 3.0 * (omt ** 2) * u * c1x
                + 3.0 * omt * (u ** 2) * c2x
                + (u ** 3) * ex
            )
            py = (
                (omt ** 3) * sy
                + 3.0 * (omt ** 2) * u * c1y
                + 3.0 * omt * (u ** 2) * c2y
                + (u ** 3) * ey
            )
            step_dt = total_dur * max(0.01, (u - prev_u))
            prev_u = u
            if idx == n:
                px, py = ex, ey
            waypoints.append(CursorPoint(x=round(px, 2), y=round(py, 2), dt_s=round(step_dt, 5)))
        return waypoints

    @staticmethod
    def _interruptible_sleep(
        duration_s: float,
        stop_event: threading.Event | None,
        sleep_fn: Callable[[float], None],
    ) -> bool:
        """Sleep up to ``duration_s`` in <=10ms chunks; return False if aborted by ``stop_event``."""
        remaining = max(0.0, float(duration_s))
        while remaining > 0.0:
            if stop_event is not None and stop_event.is_set():
                return False
            chunk = min(0.01, remaining)
            sleep_fn(chunk)
            remaining -= chunk
        return not (stop_event is not None and stop_event.is_set())

    def move_and_click(
        self,
        aim_x: float,
        aim_y: float,
        *,
        target_id: int | None = None,
        hitbox_radius_px: float = 20.0,
        turret_origin: tuple[float, float] | None = None,
        bounds: Bounds | None = None,
        forbidden_zones: tuple[Bounds, ...] | list[Bounds] = (),
        hold_s: float = 0.015,
        stop_event: threading.Event | None = None,
        click_fn: Callable[[float, float, float], bool] | None = None,
        move_fn: Callable[[float, float], bool] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> tuple[bool, float, float]:
        """Smoothly traverse cursor to jittered aim point and emit a user-space left click."""
        if stop_event is not None and stop_event.is_set():
            return (False, float(aim_x), float(aim_y))

        fx, fy = self.jitter_target_point(
            aim_x,
            aim_y,
            hitbox_radius_px=hitbox_radius_px,
            bounds=bounds,
            forbidden_zones=forbidden_zones,
        )
        # Hard last-line safety gate: never click inside any forbidden HUD / weapon / whirlpool zone.
        if forbidden_zones and self._in_forbidden(fx, fy, forbidden_zones):
            return (False, fx, fy)

        switch_s = self.compute_switch_delay_s(target_id)
        if switch_s > 0.0:
            if not self._interruptible_sleep(switch_s, stop_event, sleep_fn):
                return (False, fx, fy)

        start = self._current_pos or _get_cursor_pos()
        mover = move_fn if move_fn is not None else set_cursor_pos
        if start is not None:
            waypoints = self.plan_trajectory(
                start[0],
                start[1],
                fx,
                fy,
                turret_origin=turret_origin,
            )
            for pt in waypoints[:-1]:
                if stop_event is not None and stop_event.is_set():
                    return (False, fx, fy)
                mover(pt.x, pt.y)
                if pt.dt_s > 0.0:
                    if not self._interruptible_sleep(pt.dt_s, stop_event, sleep_fn):
                        return (False, fx, fy)

        if stop_event is not None and stop_event.is_set():
            return (False, fx, fy)

        clicker = click_fn if click_fn is not None else click_screen
        clicked = bool(clicker(fx, fy, hold_s))
        self._current_pos = (fx, fy)
        if target_id is not None:
            self._last_target_id = int(target_id)
        return (clicked, fx, fy)
