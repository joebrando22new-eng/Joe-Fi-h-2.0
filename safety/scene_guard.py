"""Live scene, focus, popup/disconnect, and OCR-staleness failsafe guard (zero sibling imports)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import time

import numpy as np


class SceneState(str, Enum):
    """Classified live-table runtime scene state."""

    IN_GAME = "IN_GAME"
    POPUP_MODAL = "POPUP_MODAL"
    DISCONNECTED = "DISCONNECTED"
    LOBBY = "LOBBY"
    WINDOW_UNFOCUSED = "WINDOW_UNFOCUSED"
    OCR_STALE = "OCR_STALE"


@dataclass(frozen=True)
class SceneCheckResult:
    """Fail-closed action recommendation emitted by ``SceneGuard``."""

    state: SceneState
    allow_fire: bool
    should_disarm: bool
    reason: str


class SceneGuard:
    """Monitors focus, sustained OCR abstention, frozen screens, and dimmed modal overlays."""

    def __init__(
        self,
        *,
        max_consecutive_ocr_abstains: int = 15,
        ocr_stale_timeout_s: float = 4.0,
        static_frame_timeout_s: float = 8.0,
        dim_luma_threshold: float = 22.0,
        static_diff_threshold: float = 1.5,
        popup_hysteresis_frames: int = 5,
    ) -> None:
        self.max_consecutive_ocr_abstains: int = max(1, int(max_consecutive_ocr_abstains))
        self.ocr_stale_timeout_s: float = max(0.25, float(ocr_stale_timeout_s))
        self.static_frame_timeout_s: float = max(0.5, float(static_frame_timeout_s))
        self.dim_luma_threshold: float = float(dim_luma_threshold)
        self.static_diff_threshold: float = max(0.1, float(static_diff_threshold))
        self.popup_hysteresis_frames: int = max(1, int(popup_hysteresis_frames))

        self._consecutive_ocr_abstains: int = 0
        self._ocr_abstain_since_ts: float | None = None
        self._prev_thumb: np.ndarray | None = None
        self._static_since_ts: float | None = None
        self._popup_streak: int = 0

    def reset(self) -> None:
        self._consecutive_ocr_abstains = 0
        self._ocr_abstain_since_ts = None
        self._prev_thumb = None
        self._static_since_ts = None
        self._popup_streak = 0

    @property
    def consecutive_ocr_abstains(self) -> int:
        return self._consecutive_ocr_abstains

    def evaluate(
        self,
        *,
        frame_bgr: np.ndarray | None,
        timestamp: float | None = None,
        window_focused: bool = True,
        auto_sync_balance: bool = False,
        ocr_abstained: bool = False,
        ocr_valid_reads: int = 0,
        last_valid_ocr_ts: float | None = None,
    ) -> SceneCheckResult:
        """Evaluate current frame + focus + OCR telemetry and return a fail-closed decision."""
        ts = time.monotonic() if timestamp is None else float(timestamp)

        # 1. Foreground window focus guard: pause firing immediately if target window loses focus.
        if not window_focused:
            return SceneCheckResult(
                state=SceneState.WINDOW_UNFOCUSED,
                allow_fire=False,
                should_disarm=False,
                reason="TARGET_WINDOW_UNFOCUSED",
            )

        # 2. Sustained OCR abstention fail-closed guard (active only when auto_sync_balance=True).
        if auto_sync_balance:
            if ocr_abstained:
                self._consecutive_ocr_abstains += 1
                if self._ocr_abstain_since_ts is None:
                    self._ocr_abstain_since_ts = ts
                ref_ts = last_valid_ocr_ts if last_valid_ocr_ts is not None else self._ocr_abstain_since_ts
                stale_s = max(0.0, ts - ref_ts)
                if (
                    self._consecutive_ocr_abstains >= self.max_consecutive_ocr_abstains
                    and stale_s >= self.ocr_stale_timeout_s
                ):
                    return SceneCheckResult(
                        state=SceneState.OCR_STALE,
                        allow_fire=False,
                        should_disarm=True,
                        reason=(
                            f"OCR_STALE_DISARM: {self._consecutive_ocr_abstains} abstains "
                            f"over {stale_s:.1f}s (valid_reads={ocr_valid_reads})"
                        ),
                    )
            else:
                self._consecutive_ocr_abstains = 0
                self._ocr_abstain_since_ts = None
        else:
            self._consecutive_ocr_abstains = 0
            self._ocr_abstain_since_ts = None

        # 3. Frame visual anomaly guard (frozen disconnect / dimmed popup modal).
        if frame_bgr is not None and frame_bgr.ndim == 3 and frame_bgr.size > 0:
            h, w = frame_bgr.shape[:2]
            step_y = max(1, h // 48)
            step_x = max(1, w // 64)
            thumb = frame_bgr[::step_y, ::step_x].mean(axis=2, dtype=np.float32)
            mean_luma = float(thumb.mean())

            is_static = False
            if self._prev_thumb is not None and self._prev_thumb.shape == thumb.shape:
                diff = float(np.mean(np.abs(thumb - self._prev_thumb)))
                if diff <= self.static_diff_threshold:
                    is_static = True
            self._prev_thumb = thumb

            if is_static:
                if self._static_since_ts is None:
                    self._static_since_ts = ts
                frozen_s = max(0.0, ts - self._static_since_ts)
                if frozen_s >= self.static_frame_timeout_s:
                    if mean_luma < self.dim_luma_threshold:
                        return SceneCheckResult(
                            state=SceneState.DISCONNECTED,
                            allow_fire=False,
                            should_disarm=True,
                            reason=f"DARK_FROZEN_SCREEN_{frozen_s:.1f}s",
                        )
                    return SceneCheckResult(
                        state=SceneState.POPUP_MODAL,
                        allow_fire=False,
                        should_disarm=False,
                        reason=f"STATIC_FRAME_MODAL_{frozen_s:.1f}s",
                    )
            else:
                self._static_since_ts = None

            # Centered bright dialog over dimmed static backdrop (e.g., disconnect / daily bonus popup).
            th, tw = thumb.shape
            if th >= 8 and tw >= 8:
                center = thumb[th // 4 : (3 * th) // 4, tw // 4 : (3 * tw) // 4]
                border_vals = np.concatenate(
                    [thumb[: max(1, th // 6), :].ravel(), thumb[-max(1, th // 6) :, :].ravel()]
                )
                center_luma = float(center.mean())
                border_luma = float(border_vals.mean())
                if is_static and border_luma < 35.0 and (center_luma - border_luma) >= 75.0:
                    self._popup_streak += 1
                else:
                    self._popup_streak = 0

                if self._popup_streak >= self.popup_hysteresis_frames:
                    return SceneCheckResult(
                        state=SceneState.POPUP_MODAL,
                        allow_fire=False,
                        should_disarm=False,
                        reason="DIMMED_CENTER_POPUP_MODAL",
                    )

        return SceneCheckResult(
            state=SceneState.IN_GAME,
            allow_fire=True,
            should_disarm=False,
            reason="OK",
        )
