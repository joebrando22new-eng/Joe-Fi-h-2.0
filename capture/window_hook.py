"""Win32 game-window discovery, cycling hook, and 4-seat geometry helpers."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
from typing import Callable, Sequence


MIN_WINDOW_WIDTH: int = 320
MIN_WINDOW_HEIGHT: int = 200
_SELF_TITLE_EXCLUDES: tuple[str, ...] = ("joefish", "joe-fi-h", "joe fish")

Rect = tuple[int, int, int, int]
Point = tuple[int, int]


@dataclass(frozen=True)
class HookedWindow:
    """A candidate or currently hooked top-level game window."""

    hwnd: int
    title: str
    rect: Rect

    @property
    def left(self) -> int:
        return self.rect[0]

    @property
    def top(self) -> int:
        return self.rect[1]

    @property
    def right(self) -> int:
        return self.rect[2]

    @property
    def bottom(self) -> int:
        return self.rect[3]

    @property
    def width(self) -> int:
        return max(0, self.rect[2] - self.rect[0])

    @property
    def height(self) -> int:
        return max(0, self.rect[3] - self.rect[1])

    @property
    def area(self) -> int:
        return self.width * self.height


def _is_self_window(title: str) -> bool:
    lowered = title.strip().lower()
    return any(token in lowered for token in _SELF_TITLE_EXCLUDES)


def _hint_priority_key(
    window: HookedWindow,
    hints: Sequence[str] | None,
) -> tuple[int, int, int, int, int]:
    """Return descending-friendly sort key prioritizing platform hints then area."""
    if not hints:
        return (0, 0, 0, window.area, -window.hwnd)

    title_lower = window.title.lower()
    match_count = 0
    best_hint_rank = 0
    total_hints = len(hints)

    for idx, hint in enumerate(hints):
        cleaned = hint.strip().lower()
        if not cleaned:
            continue
        if cleaned in title_lower:
            match_count += 1
            rank = total_hints - idx
            if rank > best_hint_rank:
                best_hint_rank = rank

    matched_flag = 1 if match_count > 0 else 0
    return (matched_flag, match_count, best_hint_rank, window.area, -window.hwnd)


def _enum_win32_windows() -> list[HookedWindow]:
    """Enumerate visible, non-minimized top-level Win32 windows with their rects."""
    if sys.platform != "win32":
        return []

    from ctypes import wintypes

    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    wnd_enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    user32.EnumWindows.argtypes = [wnd_enum_proc, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL

    discovered: list[HookedWindow] = []

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        if user32.IsIconic(hwnd):
            return True

        text_len = user32.GetWindowTextLengthW(hwnd)
        if text_len <= 0:
            return True

        buffer = ctypes.create_unicode_buffer(text_len + 1)
        user32.GetWindowTextW(hwnd, buffer, text_len + 1)
        title = buffer.value.strip()
        if not title:
            return True

        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True

        discovered.append(
            HookedWindow(
                hwnd=int(hwnd),
                title=title,
                rect=(int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)),
            )
        )
        return True

    user32.EnumWindows(wnd_enum_proc(_callback), 0)
    return discovered


class WindowHooker:
    """Discovers, filters, prioritizes, and cycles through candidate game windows."""

    def __init__(
        self,
        *,
        min_width: int = MIN_WINDOW_WIDTH,
        min_height: int = MIN_WINDOW_HEIGHT,
        enumerator: Callable[[], list[HookedWindow]] | None = None,
    ) -> None:
        self._min_width = int(min_width)
        self._min_height = int(min_height)
        self._enumerator: Callable[[], list[HookedWindow]] = enumerator or _enum_win32_windows
        self._current: HookedWindow | None = None

    @property
    def current(self) -> HookedWindow | None:
        """Currently hooked window, if any."""
        return self._current

    def clear_hook(self) -> None:
        """Clear the currently hooked window reference."""
        self._current = None

    def list_windows(self, hints: Sequence[str] | None = None) -> list[HookedWindow]:
        """List visible non-JoeFish windows >= 320x200 prioritized by hints then area."""
        candidates: list[HookedWindow] = []
        for win in self._enumerator():
            if not win.title or not win.title.strip():
                continue
            if _is_self_window(win.title):
                continue
            if win.width < self._min_width or win.height < self._min_height:
                continue
            candidates.append(win)

        candidates.sort(key=lambda w: _hint_priority_key(w, hints), reverse=True)
        return candidates

    def hook_best(self, hints: Sequence[str] | None = None) -> HookedWindow | None:
        """Hook the highest-priority candidate window."""
        candidates = self.list_windows(hints=hints)
        self._current = candidates[0] if candidates else None
        return self._current

    def cycle_hook(self, hints: Sequence[str] | None = None) -> HookedWindow | None:
        """Cycle cleanly through prioritized candidate windows."""
        candidates = self.list_windows(hints=hints)
        if not candidates:
            self._current = None
            return None

        if self._current is None:
            self._current = candidates[0]
            return self._current

        hwnds = [w.hwnd for w in candidates]
        if self._current.hwnd in hwnds:
            next_idx = (hwnds.index(self._current.hwnd) + 1) % len(candidates)
            self._current = candidates[next_idx]
        else:
            self._current = candidates[0]
        return self._current

    @staticmethod
    def get_window_rect(hwnd: int) -> Rect | None:
        """Query the live physical bounding rect for a Win32 HWND."""
        if sys.platform != "win32":
            return None
        from ctypes import wintypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetWindowRect.restype = wintypes.BOOL

        rect = wintypes.RECT()
        if not user32.GetWindowRect(int(hwnd), ctypes.byref(rect)):
            return None
        if rect.right <= rect.left or rect.bottom <= rect.top:
            return None
        return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))

    @staticmethod
    def is_foreground_and_rect(hwnd: int | None) -> tuple[bool, Rect | None]:
        """Return ``(is_foreground, current_rect)`` for a Win32 HWND (always True on non-Windows)."""
        if hwnd is None:
            return True, None
        if sys.platform != "win32":
            return True, None
        try:
            from ctypes import wintypes

            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.IsIconic.argtypes = [wintypes.HWND]
            user32.IsIconic.restype = wintypes.BOOL
            user32.IsWindow.argtypes = [wintypes.HWND]
            user32.IsWindow.restype = wintypes.BOOL

            h = int(hwnd)
            if not user32.IsWindow(h) or user32.IsIconic(h):
                return False, None
            fg = int(user32.GetForegroundWindow() or 0)
            rect = WindowHooker.get_window_rect(h)
            return (fg == h and rect is not None), rect
        except (AttributeError, OSError, ValueError):
            return False, None

    @staticmethod
    def seat_geometry(
        window_rect: Rect,
        seat_index: int,
    ) -> tuple[Point, Rect, Rect, Rect]:
        """Compute (turret_origin, entries_roi, major_jackpot_roi, safe_playfield_roi).

        Ratios are calibrated against the live 1360x767 Chrome Web Golden Toad layout:
          1: Bottom-Left
          2: Bottom-Right
          3: Top-Left
          4: Top-Right
        """
        if seat_index not in (1, 2, 3, 4):
            raise ValueError(f"seat_index must be 1, 2, 3, or 4; got {seat_index!r}")

        left, top, right, bottom = (int(v) for v in window_rect)
        width = right - left
        height = bottom - top
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid window_rect with non-positive dimensions: {window_rect!r}")

        def _px(fx: float, fy: float) -> Point:
            return (int(round(left + fx * width)), int(round(top + fy * height)))

        def _roi(fx1: float, fy1: float, fx2: float, fy2: float) -> Rect:
            x1 = int(round(left + fx1 * width))
            y1 = int(round(top + fy1 * height))
            x2 = max(x1 + 1, int(round(left + fx2 * width)))
            y2 = max(y1 + 1, int(round(top + fy2 * height)))
            return (x1, y1, x2, y2)

        major_jackpot_roi = _roi(0.340, 0.062, 0.406, 0.092)
        safe_playfield_roi = _roi(0.030, 0.115, 0.970, 0.780)

        if seat_index == 1:  # Bottom-Left (strictly above Total Win)
            turret_origin = _px(0.250, 0.885)
            entries_roi = _roi(0.040, 0.818, 0.123, 0.855)
        elif seat_index == 2:  # Bottom-Right
            turret_origin = _px(0.750, 0.885)
            entries_roi = _roi(0.877, 0.818, 0.960, 0.855)
        elif seat_index == 3:  # Top-Left
            turret_origin = _px(0.250, 0.115)
            entries_roi = _roi(0.040, 0.025, 0.123, 0.062)
        else:  # seat_index == 4, Top-Right
            turret_origin = _px(0.750, 0.115)
            entries_roi = _roi(0.877, 0.025, 0.960, 0.062)

        return turret_origin, entries_roi, major_jackpot_roi, safe_playfield_roi
