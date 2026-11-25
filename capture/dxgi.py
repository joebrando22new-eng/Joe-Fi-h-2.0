"""Windows DXGI GPU screen capture with unchanged-frame reuse and mss failover."""

from __future__ import annotations

import ctypes
import sys
import time
from typing import Any, Callable

import mss
import numpy as np


DEFAULT_STALE_FRAME_TIMEOUT_S: float = 2.0


def get_system_dpi_scale() -> float:
    """Return Windows system DPI scale factor (DPI / 96.0), or 1.0 on non-Windows."""
    if sys.platform != "win32":
        return 1.0
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        dpi = int(user32.GetDpiForSystem())
        if dpi > 0:
            return dpi / 96.0
    except (AttributeError, OSError, ValueError):
        pass
    return 1.0


def _normalize_region(
    region: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int] | None:
    """Validate and normalize a (left, top, right, bottom) capture region."""
    if region is None:
        return None
    if len(region) != 4:
        raise ValueError(f"region must be a 4-tuple (left, top, right, bottom), got {region!r}")
    left, top, right, bottom = (int(v) for v in region)
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def _to_bgr_ndarray(frame: Any) -> np.ndarray | None:
    """Convert a capture result into a contiguous 3-channel uint8 BGR ndarray."""
    if frame is None:
        return None
    arr = np.asarray(frame, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return None
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.shape[2] != 3:
        return None
    return np.ascontiguousarray(arr)


def _create_mss_instance() -> Any:
    """Create an mss capture context without triggering deprecation warnings on mss>=10.2."""
    factory = getattr(mss, "MSS", mss.mss)
    return factory()


class FrameCapturer:
    """BGR screen capturer preferring DXGI (dxcam) on Windows with seamless mss fallback.

    Per project Windows rules, when ``dxcam.grab()`` returns ``None`` because the
    screen has not changed, the previous frame for the same region is reused for up
    to ``stale_frame_timeout_s`` seconds (default ``2.0s``) before failing over to
    ``mss``.
    """

    def __init__(
        self,
        use_dxgi: bool = True,
        stale_frame_timeout_s: float = DEFAULT_STALE_FRAME_TIMEOUT_S,
        *,
        _dxcam_camera: Any | None = None,
        _mss_factory: Callable[[], Any] | None = None,
        _clock: Callable[[], float] | None = None,
    ) -> None:
        if stale_frame_timeout_s < 0.0:
            raise ValueError("stale_frame_timeout_s must be >= 0.0")

        self._stale_frame_timeout_s: float = float(stale_frame_timeout_s)
        self._mss_factory: Callable[[], Any] = _mss_factory or _create_mss_instance
        self._clock: Callable[[], float] = _clock or time.monotonic

        self._camera: Any | None = None
        self._sct: Any | None = None
        self._backend: str = "mss"
        self._closed: bool = False

        self._last_frame: np.ndarray | None = None
        self._last_frame_ts: float | None = None
        self._last_region: tuple[int, int, int, int] | None = None
        self._dxgi_none_since: float | None = None

        if _dxcam_camera is not None and use_dxgi:
            self._camera = _dxcam_camera
            self._backend = "dxgi"
        elif use_dxgi and sys.platform == "win32":
            camera = self._try_create_dxcam()
            if camera is not None:
                self._camera = camera
                self._backend = "dxgi"

    @property
    def backend(self) -> str:
        """Active capture backend: ``'dxgi'`` or ``'mss'``."""
        return self._backend

    @staticmethod
    def _try_create_dxcam() -> Any | None:
        try:
            import dxcam  # type: ignore[import-not-found]

            camera = dxcam.create(output_color="BGR")
            return camera
        except Exception:
            return None

    def _ensure_mss(self) -> Any | None:
        if self._sct is None:
            try:
                self._sct = self._mss_factory()
            except Exception:
                return None
        return self._sct

    def _release_dxcam(self) -> None:
        camera = self._camera
        self._camera = None
        if camera is None:
            return
        for method_name in ("stop", "release", "close"):
            fn = getattr(camera, method_name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass

    def _failover_to_mss(self) -> None:
        self._release_dxcam()
        self._backend = "mss"
        self._dxgi_none_since = None

    def _grab_mss(self, region: tuple[int, int, int, int] | None) -> np.ndarray | None:
        sct = self._ensure_mss()
        if sct is None:
            return None
        try:
            if region is None:
                monitors = sct.monitors
                monitor = monitors[1] if len(monitors) > 1 else monitors[0]
            else:
                left, top, right, bottom = region
                monitor = {
                    "left": left,
                    "top": top,
                    "width": right - left,
                    "height": bottom - top,
                }
            shot = sct.grab(monitor)
            return _to_bgr_ndarray(shot)
        except Exception:
            return None

    def _grab_dxgi(self, region: tuple[int, int, int, int] | None) -> np.ndarray | None:
        if self._camera is None:
            self._failover_to_mss()
            return self._grab_mss(region)

        now = self._clock()
        try:
            raw = self._camera.grab(region=region) if region is not None else self._camera.grab()
        except Exception:
            self._failover_to_mss()
            return self._grab_mss(region)

        frame = _to_bgr_ndarray(raw)
        if frame is not None:
            self._last_frame = frame
            self._last_frame_ts = now
            self._last_region = region
            self._dxgi_none_since = None
            return frame

        # dxcam.grab() returned None (unchanged screen): reuse last frame up to 2.0s.
        if self._dxgi_none_since is None:
            self._dxgi_none_since = now

        can_reuse = (
            self._last_frame is not None
            and self._last_frame_ts is not None
            and self._last_region == region
        )
        reference_ts = self._last_frame_ts if can_reuse else self._dxgi_none_since
        elapsed = now - (reference_ts if reference_ts is not None else now)

        if elapsed <= self._stale_frame_timeout_s:
            return self._last_frame if can_reuse else None

        # Exceeded stale timeout (default 2.0s): fail over cleanly to mss.
        self._failover_to_mss()
        return self._grab_mss(region)

    def grab(self, region: tuple[int, int, int, int] | None = None) -> np.ndarray | None:
        """Capture a BGR frame for the given ``(left, top, right, bottom)`` region or full screen."""
        if self._closed:
            return None

        if region is not None:
            norm_region = _normalize_region(region)
            if norm_region is None:
                return None
        else:
            norm_region = None

        if self._backend == "dxgi":
            return self._grab_dxgi(norm_region)
        return self._grab_mss(norm_region)

    def close(self) -> None:
        """Release DXGI and mss resources idempotently."""
        if self._closed:
            return
        self._closed = True
        self._release_dxcam()
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None
        self._last_frame = None
        self._last_frame_ts = None
        self._last_region = None
        self._dxgi_none_since = None

    def __enter__(self) -> FrameCapturer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
