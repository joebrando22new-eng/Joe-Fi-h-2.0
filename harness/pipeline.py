"""Decoupled async input execution pipeline so smooth cursor arcs never block 30 FPS vision."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable

from input.trajectory import Bounds, TurretCursorController
from safety.session_fsm import JoeFishSessionFsm


class _CompositeAbortEvent:
    """duck-typed Event checking executor shutdown, runner stop, and FSM E-stop / firing gate."""

    def __init__(
        self,
        shutdown_event: threading.Event,
        fsm: JoeFishSessionFsm,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._shutdown = shutdown_event
        self._fsm = fsm
        self._stop = stop_event

    def is_set(self) -> bool:
        if self._shutdown.is_set():
            return True
        if self._stop is not None and self._stop.is_set():
            return True
        if self._fsm.is_estop_latched or not self._fsm.is_firing_allowed:
            return True
        return False


@dataclass(frozen=True)
class FireCommand:
    """Timestamped shot execution request consumed by ``AsyncInputExecutor``."""

    aim_x: float
    aim_y: float
    target_id: int | None
    created_ts: float
    hitbox_radius_px: float = 20.0
    turret_origin: tuple[float, float] | None = None
    bounds: Bounds | None = None
    forbidden_zones: tuple[Bounds, ...] = ()
    expiry_s: float = 0.15
    hold_s: float = 0.015
    pre_clicks: tuple[tuple[float, float], ...] = ()
    on_executed: Callable[[bool, float, float], None] | None = None


def _in_forbidden_zones(x: float, y: float, zones: tuple[Bounds, ...]) -> bool:
    for z in zones:
        if float(z[0]) <= x <= float(z[2]) and float(z[1]) <= y <= float(z[3]):
            return True
    return False


class AsyncInputExecutor:
    """Single-slot latest-wins worker thread for smooth cursor movement and click emission.

    Older pending commands are overwritten rather than queued so aim latency stays bounded,
    stale commands older than ``expiry_s`` are dropped, and E-stop aborts immediately.
    """

    def __init__(
        self,
        *,
        fsm: JoeFishSessionFsm,
        click_fn: Callable[[float, float], bool],
        cursor_controller: TurretCursorController | None = None,
        smooth_cursor: bool = True,
        dry_run: bool = False,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._fsm = fsm
        self._click_fn = click_fn
        self._cursor = cursor_controller if cursor_controller is not None else TurretCursorController()
        self._smooth_cursor = bool(smooth_cursor)
        self._dry_run = bool(dry_run)
        self._stop_event = stop_event

        self._shutdown = threading.Event()
        self._abort_view = _CompositeAbortEvent(self._shutdown, self._fsm, self._stop_event)
        self._cond = threading.Condition()
        self._latest_cmd: FireCommand | None = None
        self._in_flight: bool = False
        self._thread: threading.Thread | None = None

        self.executed_count: int = 0
        self.expired_count: int = 0
        self.aborted_count: int = 0
        self.overwritten_count: int = 0

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_busy(self) -> bool:
        """Return True while a command is pending or currently being executed."""
        with self._cond:
            return self._in_flight or self._latest_cmd is not None

    def start(self) -> None:
        if self.is_running:
            return
        self._shutdown.clear()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="AsyncInputExecutor",
            daemon=True,
        )
        self._thread.start()

    def submit(self, cmd: FireCommand) -> bool:
        """Enqueue latest fire command (overwrites any unstarted older command)."""
        if self._shutdown.is_set() or self._fsm.is_estop_latched:
            self.aborted_count += 1
            return False
        with self._cond:
            if self._latest_cmd is not None:
                self.overwritten_count += 1
            self._latest_cmd = cmd
            self._cond.notify()
        return True

    def flush_pending(self) -> None:
        """Discard any pending unexecuted command."""
        with self._cond:
            self._latest_cmd = None

    def stop(self, timeout: float = 1.5) -> None:
        """Shut down the worker thread promptly and discard pending commands."""
        self._shutdown.set()
        with self._cond:
            self._latest_cmd = None
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def _worker_loop(self) -> None:
        while not self._shutdown.is_set():
            with self._cond:
                while self._latest_cmd is None and not self._shutdown.is_set():
                    self._cond.wait(timeout=0.05)
                if self._shutdown.is_set():
                    break
                cmd = self._latest_cmd
                self._latest_cmd = None
                self._in_flight = True

            try:
                if cmd is None:
                    continue

                if self._abort_view.is_set():
                    self.aborted_count += 1
                    if cmd.on_executed is not None:
                        try:
                            cmd.on_executed(False, cmd.aim_x, cmd.aim_y)
                        except Exception:
                            pass
                    continue

                age_s = time.monotonic() - float(cmd.created_ts)
                if age_s > max(0.0, float(cmd.expiry_s)):
                    self.expired_count += 1
                    if cmd.on_executed is not None:
                        try:
                            cmd.on_executed(False, cmd.aim_x, cmd.aim_y)
                        except Exception:
                            pass
                    continue

                # Hard safety check on target aim point before any click emission.
                if cmd.forbidden_zones and _in_forbidden_zones(
                    cmd.aim_x, cmd.aim_y, cmd.forbidden_zones
                ):
                    self.aborted_count += 1
                    if cmd.on_executed is not None:
                        try:
                            cmd.on_executed(False, cmd.aim_x, cmd.aim_y)
                        except Exception:
                            pass
                    continue

                # Optional pre-clicks (e.g., turret bet steps or Lock-On button) before shot.
                aborted = False
                if not self._dry_run and cmd.pre_clicks:
                    for px, py in cmd.pre_clicks:
                        if self._abort_view.is_set():
                            aborted = True
                            break
                        self._click_fn(float(px), float(py))
                        if self._shutdown.wait(0.03):
                            aborted = True
                            break
                if aborted or self._abort_view.is_set():
                    self.aborted_count += 1
                    if cmd.on_executed is not None:
                        try:
                            cmd.on_executed(False, cmd.aim_x, cmd.aim_y)
                        except Exception:
                            pass
                    continue

                if self._dry_run:
                    ok, fx, fy = True, cmd.aim_x, cmd.aim_y
                elif self._smooth_cursor:
                    ok, fx, fy = self._cursor.move_and_click(
                        cmd.aim_x,
                        cmd.aim_y,
                        target_id=cmd.target_id,
                        hitbox_radius_px=cmd.hitbox_radius_px,
                        turret_origin=cmd.turret_origin,
                        bounds=cmd.bounds,
                        forbidden_zones=cmd.forbidden_zones,
                        hold_s=cmd.hold_s,
                        stop_event=self._abort_view,  # type: ignore[arg-type]
                        click_fn=lambda x, y, _h: bool(self._click_fn(x, y)),
                    )
                else:
                    ok = bool(self._click_fn(cmd.aim_x, cmd.aim_y))
                    fx, fy = cmd.aim_x, cmd.aim_y

                if ok:
                    self.executed_count += 1
                else:
                    self.aborted_count += 1

                if cmd.on_executed is not None:
                    try:
                        cmd.on_executed(ok, fx, fy)
                    except Exception:
                        pass
            finally:
                with self._cond:
                    self._in_flight = False
