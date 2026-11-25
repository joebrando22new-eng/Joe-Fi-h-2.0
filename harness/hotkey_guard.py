"""Win32 GetAsyncKeyState daemon guard for Esc emergency stop, F9 disarm, and F8 start."""

from __future__ import annotations

import ctypes
import sys
import threading
from typing import Any, Callable

from safety.session_fsm import JoeFishSessionFsm


VK_ESCAPE: int = 0x1B
VK_F8: int = 0x77
VK_F9: int = 0x78


def _win32_get_async_key_state(vk_code: int) -> int:
    if sys.platform != "win32":
        return 0
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short
        return int(user32.GetAsyncKeyState(int(vk_code)))
    except (AttributeError, OSError):
        return 0


class HotkeyEmergencyGuard:
    """Daemon thread polling Win32 GetAsyncKeyState for Esc (E-stop), F9 (disarm), and F8 (start)."""

    def __init__(
        self,
        fsm: JoeFishSessionFsm,
        *,
        on_start: Callable[[], None] | None = None,
        on_disarm: Callable[[], None] | None = None,
        on_estop: Callable[[], None] | None = None,
        poll_interval_s: float = 0.02,
        key_state_fn: Callable[[int], int] | None = None,
    ) -> None:
        self._fsm: JoeFishSessionFsm = fsm
        self._on_start = on_start
        self._on_disarm = on_disarm
        self._on_estop = on_estop
        self._poll_interval_s: float = max(0.005, float(poll_interval_s))
        self._key_state_fn: Callable[[int], int] = key_state_fn or _win32_get_async_key_state

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._prev_down: dict[int, bool] = {
            VK_ESCAPE: False,
            VK_F8: False,
            VK_F9: False,
        }

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _is_key_down(self, vk_code: int) -> bool:
        return bool(self._key_state_fn(vk_code) & 0x8000)

    def poll_once(self) -> None:
        """Perform a single poll iteration across Esc, F9, and F8."""
        # 1. Esc: highest-priority atomic emergency stop latch.
        esc_down = self._is_key_down(VK_ESCAPE)
        if esc_down and not self._prev_down[VK_ESCAPE]:
            self._fsm.trigger_emergency_stop("Esc hotkey emergency stop")
            if self._on_estop is not None:
                try:
                    self._on_estop()
                except Exception:
                    pass
        self._prev_down[VK_ESCAPE] = esc_down

        # 2. F9: clean disarm without latching E-stop.
        f9_down = self._is_key_down(VK_F9)
        if f9_down and not self._prev_down[VK_F9]:
            self._fsm.disarm("F9 hotkey clean disarm")
            if self._on_disarm is not None:
                try:
                    self._on_disarm()
                except Exception:
                    pass
        self._prev_down[VK_F9] = f9_down

        # 3. F8: operator start trigger (never arms if E-stop is latched).
        f8_down = self._is_key_down(VK_F8)
        if f8_down and not self._prev_down[VK_F8]:
            if self._on_start is not None:
                try:
                    self._on_start()
                except Exception:
                    pass
        self._prev_down[VK_F8] = f8_down

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self.poll_once()
            self._stop_event.wait(self._poll_interval_s)

    def start(self) -> None:
        """Start polling hotkeys in a daemon thread (idempotent)."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="HotkeyEmergencyGuard",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 1.0) -> None:
        """Stop the daemon hotkey thread cleanly."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._thread = None

    def __enter__(self) -> HotkeyEmergencyGuard:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
