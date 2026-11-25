"""User-space Win32 mouse click emission via user32.SetCursorPos and mouse_event."""

from __future__ import annotations

import ctypes
import math
import sys
import time


MOUSEEVENTF_LEFTDOWN: int = 0x0002
MOUSEEVENTF_LEFTUP: int = 0x0004


def click_screen(x: int | float, y: int | float, hold_s: float = 0.015) -> bool:
    """Move cursor to physical screen coordinates (x, y) and emit a Win32 left click.

    Uses standard Win32 user-space ``user32.SetCursorPos`` and ``user32.mouse_event``
    with no kernel drivers or interception hooks. Returns ``False`` cleanly on
    non-Windows platforms or invalid coordinates.
    """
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
        user32.mouse_event.argtypes = [
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
        ]
        user32.mouse_event.restype = None

        px = int(round(float(x)))
        py = int(round(float(y)))
        if not user32.SetCursorPos(px, py):
            return False

        user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, None)
        if hold_s > 0.0:
            time.sleep(float(hold_s))
        user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, None)
        return True
    except (AttributeError, OSError, ValueError):
        return False
