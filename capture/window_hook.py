"""Win32 game-window discovery, cycling hook, and 4-seat geometry helpers."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
from typing import Any, Callable, Sequence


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

    @staticmethod
    def detect_game_canvas(frame_bgr: Any, window_rect: Rect) -> Rect:
        """Detect colorful game canvas inside a dark web wrapper frame (e.g., Golden Dragon chrome).

        Returns screen-space ``(x1, y1, x2, y2)`` of the active game canvas, or ``window_rect``
        unchanged when the frame is already fullscreen or uniform.
        """
        left, top, right, bottom = (int(v) for v in window_rect)
        if frame_bgr is None:
            return (left, top, right, bottom)
        try:
            import numpy as np

            arr = np.asarray(frame_bgr)
            if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] < 120 or arr.shape[1] < 200:
                return (left, top, right, bottom)
            fh, fw = arr.shape[:2]
            sub = arr[:, :, :3]
            sat = sub.max(axis=2).astype(np.int16) - sub.min(axis=2).astype(np.int16)
            row_sat = (sat > 25).mean(axis=1)
            active_rows = np.flatnonzero(row_sat > 0.35)
            if active_rows.size < int(fh * 0.50):
                return (left, top, right, bottom)
            cy1 = int(active_rows[0])
            cy2 = int(active_rows[-1]) + 1

            col_sat = (sat[cy1:cy2, :] > 25).mean(axis=0)
            active_cols = np.flatnonzero(col_sat > 0.35)
            if active_cols.size < int(fw * 0.50):
                return (left, top, right, bottom)
            cx1 = int(active_cols[0])
            cx2 = int(active_cols[-1]) + 1

            # Scale detected local bounds to screen window_rect cleanly.
            sx = float(right - left) / float(fw)
            sy = float(bottom - top) / float(fh)
            sx1 = int(round(left + cx1 * sx))
            sy1 = int(round(top + cy1 * sy))
            sx2 = max(sx1 + 320, int(round(left + cx2 * sx)))
            sy2 = max(sy1 + 200, int(round(top + cy2 * sy)))
            return (sx1, sy1, min(right, sx2), min(bottom, sy2))
        except Exception:
            return (left, top, right, bottom)

    @staticmethod
    def golden_dragon_fkj_layout(
        canvas_rect: Rect,
        seat_index: int = 1,
    ) -> dict[str, Any]:
        """Exact HUD ROIs and forbidden click zones for Golden Dragon — Fortune King Jackpot.

        Calibrated pixel-for-pixel across 5 live Fortune King Jackpot frames so:
        - Balance ROI tightly frames the gold ``1,942.90`` digits (excluding the gold coin icon).
        - Safe playfield stays strictly inside open water (left of right-side weapons/whirlpool).
        - Explicit forbidden zones block Tiger Power (1.5), Dragon Power (2.1), Whirlpool,
          Settings Gear, AUTO MODE, TARGET LOCK, Bet -/+, and the MEGA/MAJOR/MINI jackpot bar.
        """
        if seat_index not in (1, 2, 3, 4):
            raise ValueError(f"seat_index must be 1, 2, 3, or 4; got {seat_index!r}")

        left, top, right, bottom = (int(v) for v in canvas_rect)
        w = max(1, right - left)
        h = max(1, bottom - top)

        def _px(fx: float, fy: float) -> Point:
            return (int(round(left + fx * w)), int(round(top + fy * h)))

        def _roi(fx1: float, fy1: float, fx2: float, fy2: float) -> Rect:
            x1 = int(round(left + fx1 * w))
            y1 = int(round(top + fy1 * h))
            x2 = max(x1 + 1, int(round(left + fx2 * w)))
            y2 = max(y1 + 1, int(round(top + fy2 * h)))
            return (x1, y1, x2, y2)

        named_forbidden: dict[str, Rect] = {
            "tiger_power_weapon": _roi(0.880, 0.235, 1.000, 0.445),
            "dragon_power_weapon": _roi(0.880, 0.445, 1.000, 0.650),
            "whirlpool_ability": _roi(0.875, 0.650, 1.000, 0.865),
            "settings_gear": _roi(0.000, 0.560, 0.055, 0.740),
            "bottom_hud_bar": _roi(0.000, 0.818, 1.000, 1.000),
            "top_jackpot_bar": _roi(0.330, 0.000, 0.655, 0.220),
        }

        safe_playfield = _roi(0.055, 0.220, 0.875, 0.815)
        mega_jackpot = _roi(0.460, 0.062, 0.542, 0.105)
        lock_on = _px(0.555, 0.907)

        if seat_index == 1:
            turret = _px(0.295, 0.910)
            balance_roi = _roi(0.062, 0.942, 0.150, 0.992)
            bet_down = _px(0.229, 0.950)
            bet_badge = _roi(0.268, 0.915, 0.320, 0.990)
            bet_up = _px(0.356, 0.950)
        elif seat_index == 2:
            turret = _px(0.705, 0.910)
            balance_roi = _roi(0.885, 0.942, 0.975, 0.992)
            bet_down = _px(0.644, 0.950)
            bet_badge = _roi(0.680, 0.915, 0.732, 0.990)
            bet_up = _px(0.771, 0.950)
        elif seat_index == 3:
            turret = _px(0.295, 0.090)
            balance_roi = _roi(0.062, 0.008, 0.150, 0.058)
            bet_down = _px(0.229, 0.050)
            bet_badge = _roi(0.268, 0.010, 0.320, 0.085)
            bet_up = _px(0.356, 0.050)
        else:
            turret = _px(0.705, 0.090)
            balance_roi = _roi(0.885, 0.008, 0.975, 0.058)
            bet_down = _px(0.644, 0.050)
            bet_badge = _roi(0.680, 0.010, 0.732, 0.085)
            bet_up = _px(0.771, 0.050)

        return {
            "seat_index": seat_index,
            "turret_origin": turret,
            "balance_roi": balance_roi,
            "jackpot_roi": mega_jackpot,
            "playfield_roi": safe_playfield,
            "bet_down_origin": bet_down,
            "bet_badge_roi": bet_badge,
            "bet_up_origin": bet_up,
            "lock_on_origin": lock_on,
            "named_forbidden_zones": named_forbidden,
            "forbidden_zones": tuple(named_forbidden.values()),
        }

    @staticmethod
    def default_forbidden_zones(canvas_rect: Rect, layout: str = "standard") -> tuple[Rect, ...]:
        """Return default no-click exclusion rectangles protecting weapons, whirlpool, and HUD."""
        if str(layout).strip().lower() == "golden_dragon_fkj":
            return WindowHooker.golden_dragon_fkj_layout(canvas_rect, seat_index=1)["forbidden_zones"]
        left, top, right, bottom = (int(v) for v in canvas_rect)
        w = max(1, right - left)
        h = max(1, bottom - top)

        def _roi(fx1: float, fy1: float, fx2: float, fy2: float) -> Rect:
            x1 = int(round(left + fx1 * w))
            y1 = int(round(top + fy1 * h))
            x2 = max(x1 + 1, int(round(left + fx2 * w)))
            y2 = max(y1 + 1, int(round(top + fy2 * h)))
            return (x1, y1, x2, y2)

        return (
            _roi(0.000, 0.818, 1.000, 1.000),  # bottom turret/auto/lock/balance HUD bar
            _roi(0.320, 0.000, 0.680, 0.115),  # top jackpot header pills
        )
