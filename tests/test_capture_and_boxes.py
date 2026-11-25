"""Unit tests for capture/dxgi.py, capture/window_hook.py, and vision/box_store.py."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

from capture.dxgi import FrameCapturer, get_system_dpi_scale
from capture.window_hook import HookedWindow, WindowHooker
from vision.box_store import PersistedBoxStore, SavedBoxes


class _FakeDxcam:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.released = False
        self.grab_calls = 0

    def grab(self, region: tuple[int, int, int, int] | None = None) -> object:
        self.grab_calls += 1
        item = self._responses.pop(0) if self._responses else None
        if isinstance(item, Exception):
            raise item
        return item

    def release(self) -> None:
        self.released = True


class _FakeMss:
    def __init__(self, bgra_frame: np.ndarray) -> None:
        self._frame = bgra_frame
        self.monitors = [
            {"left": 0, "top": 0, "width": 1280, "height": 720},
            {"left": 0, "top": 0, "width": 1280, "height": 720},
        ]
        self.grab_calls = 0
        self.closed = False

    def grab(self, monitor: dict[str, int]) -> np.ndarray:
        self.grab_calls += 1
        return self._frame

    def close(self) -> None:
        self.closed = True


def test_get_system_dpi_scale_non_windows() -> None:
    if sys.platform != "win32":
        assert get_system_dpi_scale() == 1.0


def test_frame_capturer_mss_live_grab_and_close() -> None:
    capturer = FrameCapturer(use_dxgi=True)
    if sys.platform != "win32":
        assert capturer.backend == "mss"
    frame = capturer.grab(region=(0, 0, 64, 32))
    assert frame is not None
    assert frame.shape == (32, 64, 3)
    assert frame.dtype == np.uint8
    capturer.close()
    assert capturer.grab(region=(0, 0, 64, 32)) is None
    # Idempotent close
    capturer.close()


def test_frame_capturer_dxgi_reuses_unchanged_frame_up_to_2s_then_fails_over() -> None:
    dxgi_frame = np.full((24, 32, 3), 77, dtype=np.uint8)
    mss_bgra = np.full((24, 32, 4), 123, dtype=np.uint8)
    fake_dxcam = _FakeDxcam([dxgi_frame, None, None, None])
    fake_mss = _FakeMss(mss_bgra)
    now = [100.0]

    capturer = FrameCapturer(
        use_dxgi=True,
        stale_frame_timeout_s=2.0,
        _dxcam_camera=fake_dxcam,
        _mss_factory=lambda: fake_mss,
        _clock=lambda: now[0],
    )
    assert capturer.backend == "dxgi"

    region = (10, 20, 42, 44)
    f0 = capturer.grab(region=region)
    assert f0 is not None
    assert int(f0[0, 0, 0]) == 77
    assert capturer.backend == "dxgi"

    # Unchanged frame at +0.8s -> reused, still dxgi
    now[0] = 100.8
    f1 = capturer.grab(region=region)
    assert f1 is not None
    assert np.array_equal(f1, f0)
    assert capturer.backend == "dxgi"
    assert fake_mss.grab_calls == 0

    # Unchanged frame at +2.0s (inclusive boundary) -> still reused
    now[0] = 102.0
    f2 = capturer.grab(region=region)
    assert f2 is not None
    assert np.array_equal(f2, f0)
    assert capturer.backend == "dxgi"
    assert fake_mss.grab_calls == 0

    # Past 2.0s (+2.05s) -> fail over to mss and return 3-channel BGR frame
    now[0] = 102.05
    f3 = capturer.grab(region=region)
    assert capturer.backend == "mss"
    assert fake_dxcam.released is True
    assert fake_mss.grab_calls == 1
    assert f3 is not None
    assert f3.shape == (24, 32, 3)
    assert int(f3[0, 0, 0]) == 123

    capturer.close()
    assert fake_mss.closed is True


def test_frame_capturer_dxgi_exception_fails_over_immediately() -> None:
    mss_bgra = np.full((16, 16, 4), 42, dtype=np.uint8)
    fake_dxcam = _FakeDxcam([RuntimeError("DXGI access lost")])
    fake_mss = _FakeMss(mss_bgra)

    capturer = FrameCapturer(
        use_dxgi=True,
        _dxcam_camera=fake_dxcam,
        _mss_factory=lambda: fake_mss,
    )
    frame = capturer.grab(region=(0, 0, 16, 16))
    assert capturer.backend == "mss"
    assert fake_dxcam.released is True
    assert frame is not None
    assert frame.shape == (16, 16, 3)
    capturer.close()


def test_window_hooker_filters_prioritizes_and_cycles() -> None:
    windows = [
        HookedWindow(hwnd=1, title="JoeFish 2.0 Control", rect=(0, 0, 1000, 800)),
        HookedWindow(hwnd=2, title="Tiny Popup", rect=(0, 0, 200, 150)),
        HookedWindow(hwnd=3, title="Browser - Notepad", rect=(0, 0, 1920, 1080)),
        HookedWindow(hwnd=4, title="VBlink Client", rect=(100, 100, 1000, 700)),
        HookedWindow(hwnd=5, title="VBlink - Dragon Fury Golden Toad", rect=(50, 50, 1330, 770)),
    ]
    hooker = WindowHooker(enumerator=lambda: list(windows))
    hints = ("VBlink", "Dragon Fury", "Golden Toad")

    listed = hooker.list_windows(hints=hints)
    # Excludes JoeFish (hwnd=1) and Tiny Popup < 320x200 (hwnd=2)
    assert [w.hwnd for w in listed] == [5, 4, 3]

    # Cycle cleanly through all candidates and wrap around
    assert hooker.cycle_hook(hints=hints).hwnd == 5  # type: ignore[union-attr]
    assert hooker.cycle_hook(hints=hints).hwnd == 4  # type: ignore[union-attr]
    assert hooker.cycle_hook(hints=hints).hwnd == 3  # type: ignore[union-attr]
    assert hooker.cycle_hook(hints=hints).hwnd == 5  # type: ignore[union-attr]
    assert hooker.current is not None and hooker.current.hwnd == 5


def test_seat_geometry_for_all_four_seats() -> None:
    win_rect = (0, 0, 1360, 767)  # Live Chrome Web Golden Toad layout
    cx = (win_rect[0] + win_rect[2]) // 2
    cy = (win_rect[1] + win_rect[3]) // 2

    jackpots: set[tuple[int, int, int, int]] = set()
    playfields: set[tuple[int, int, int, int]] = set()
    for seat in (1, 2, 3, 4):
        turret, entries_roi, jp_roi, safe_pf = WindowHooker.seat_geometry(win_rect, seat)
        tx, ty = turret
        bx1, by1, bx2, by2 = entries_roi
        jx1, jy1, jx2, jy2 = jp_roi
        px1, py1, px2, py2 = safe_pf
        jackpots.add(jp_roi)
        playfields.add(safe_pf)

        # All coordinates must stay inside window_rect
        assert win_rect[0] <= tx <= win_rect[2]
        assert win_rect[1] <= ty <= win_rect[3]
        assert win_rect[0] <= bx1 < bx2 <= win_rect[2]
        assert win_rect[1] <= by1 < by2 <= win_rect[3]
        assert win_rect[0] <= jx1 < jx2 <= win_rect[2]
        assert win_rect[1] <= jy1 < jy2 <= win_rect[3]
        assert win_rect[0] <= px1 < px2 <= win_rect[2]
        assert win_rect[1] <= py1 < py2 <= win_rect[3]

        # Safe playfield excludes top jackpot bar and bottom HUD pills
        assert jy2 < py1

        # Quadrant checks
        if seat == 1:  # Bottom-Left
            assert tx < cx and ty > cy
            assert bx2 < cx and by1 > py2
        elif seat == 2:  # Bottom-Right
            assert tx > cx and ty > cy
            assert bx1 > cx and by1 > py2
        elif seat == 3:  # Top-Left
            assert tx < cx and ty < cy
            assert bx2 < cx and by2 < py1
        elif seat == 4:  # Top-Right
            assert tx > cx and ty < cy
            assert bx1 > cx and by2 < py1

    assert len(jackpots) == 1
    assert len(playfields) == 1

    with pytest.raises(ValueError):
        WindowHooker.seat_geometry(win_rect, 0)
    with pytest.raises(ValueError):
        WindowHooker.seat_geometry(win_rect, 5)
    with pytest.raises(ValueError):
        WindowHooker.seat_geometry((100, 100, 100, 200), 1)


def test_persisted_box_store_atomic_roundtrip(tmp_path: Path) -> None:
    store_path = tmp_path / "boxes.json"
    store = PersistedBoxStore(store_path)

    # Missing file loads defaults cleanly
    assert store.exists() is False
    assert store.load() == SavedBoxes()

    original = SavedBoxes(
        seat_index=2,
        balance_roi=(1020, 680, 1240, 710),
        jackpot_roi=(460, 10, 820, 65),
        turret_origin=(960, 665),
        playfield_roi=(10, 70, 1270, 650),
    )
    saved_file = store.save(original)
    assert saved_file == store_path
    assert store.exists() is True
    assert not (tmp_path / "boxes.json.tmp").exists()

    reloaded = store.load()
    assert reloaded == original

    # Keyed table entry coexists cleanly without clobbering default
    keyed = SavedBoxes(seat_index=4, turret_origin=(960, 60))
    store.save(keyed, key="dragon_fury_golden_toad_newbie_bet5")
    assert not (tmp_path / "boxes.json.tmp").exists()
    assert store.load() == original
    assert store.load(key="dragon_fury_golden_toad_newbie_bet5") == keyed

    with pytest.raises(ValueError):
        SavedBoxes(seat_index=9)
    with pytest.raises(ValueError):
        SavedBoxes(balance_roi=(200, 100, 100, 200))
