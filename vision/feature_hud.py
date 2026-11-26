"""Special-weapon HUD detection (Drill/Laser/Bomb/Free-AOE) and rival-fire boss softening detector."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Sequence

import numpy as np

from harness.types import TargetState
from vision.live_vision import Rect, _crop_bgr


@dataclass(frozen=True)
class ActiveFeatureState:
    """Detected free special-weapon / AoE feature state around the active player seat."""

    active: bool = False
    weapon_type: str = "NONE"
    remaining_s: float = 0.0
    is_free: bool = False
    confidence: float = 0.0


class FeatureWeaponDetector:
    """Monitors the player's seat HUD banner for sustained glowing free AoE weapon indicators.

    Uses multi-frame hysteresis so brief coin-explosion flashes never trigger false AoE mode.
    """

    def __init__(
        self,
        *,
        activation_frames: int = 3,
        deactivation_frames: int = 4,
        glow_ratio_threshold: float = 0.26,
        default_weapon_duration_s: float = 12.0,
    ) -> None:
        self.activation_frames: int = max(1, int(activation_frames))
        self.deactivation_frames: int = max(1, int(deactivation_frames))
        self.glow_ratio_threshold: float = float(glow_ratio_threshold)
        self.default_weapon_duration_s: float = float(default_weapon_duration_s)

        self._on_streak: int = 0
        self._off_streak: int = 0
        self._active: bool = False
        self._weapon_type: str = "NONE"
        self._activated_ts: float = 0.0

    def reset(self) -> None:
        self._on_streak = 0
        self._off_streak = 0
        self._active = False
        self._weapon_type = "NONE"
        self._activated_ts = 0.0

    @staticmethod
    def seat_feature_roi(frame_shape: tuple[int, ...], seat_index: int) -> Rect:
        """Compute local HUD zone directly above/beside the active seat's turret for weapon banners."""
        h, w = int(frame_shape[0]), int(frame_shape[1])
        if seat_index == 1:
            return (int(0.18 * w), int(0.78 * h), int(0.33 * w), int(0.87 * h))
        if seat_index == 2:
            return (int(0.67 * w), int(0.78 * h), int(0.82 * w), int(0.87 * h))
        if seat_index == 3:
            return (int(0.18 * w), int(0.13 * h), int(0.33 * w), int(0.22 * h))
        return (int(0.67 * w), int(0.13 * h), int(0.82 * w), int(0.22 * h))

    def detect(
        self,
        frame_bgr: np.ndarray,
        seat_index: int = 1,
        *,
        feature_roi: Rect | None = None,
        timestamp: float | None = None,
    ) -> ActiveFeatureState:
        """Evaluate the seat weapon banner ROI and return hysteretic ``ActiveFeatureState``."""
        ts = time.monotonic() if timestamp is None else float(timestamp)
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
            return ActiveFeatureState()

        roi = feature_roi or self.seat_feature_roi(frame_bgr.shape, seat_index)
        crop, _, _ = _crop_bgr(frame_bgr, roi)
        if crop.size == 0:
            return ActiveFeatureState()

        sub = crop[::2, ::2]
        b = sub[:, :, 0].astype(np.int16)
        g = sub[:, :, 1].astype(np.int16)
        r = sub[:, :, 2].astype(np.int16)
        n = float(max(1, r.size))

        # High-chroma neon signatures typical of Laser (cyan), Drill (gold-orange), Bomb (crimson).
        cyan_ratio = float(np.count_nonzero((b >= 195) & (g >= 195) & (r <= 110))) / n
        gold_ratio = float(np.count_nonzero((r >= 215) & (g >= 170) & (b <= 85))) / n
        crimson_ratio = float(np.count_nonzero((r >= 215) & (g <= 85) & (b <= 95))) / n

        best_ratio, best_kind = max(
            (cyan_ratio, "LASER"),
            (gold_ratio, "DRILL"),
            (crimson_ratio, "BOMB"),
            key=lambda item: item[0],
        )

        if best_ratio >= self.glow_ratio_threshold:
            self._on_streak += 1
            self._off_streak = 0
            if not self._active and self._on_streak >= self.activation_frames:
                self._active = True
                self._weapon_type = best_kind
                self._activated_ts = ts
            elif self._active:
                self._weapon_type = best_kind
        else:
            self._off_streak += 1
            self._on_streak = 0
            if self._active and self._off_streak >= self.deactivation_frames:
                self._active = False
                self._weapon_type = "NONE"

        if not self._active:
            return ActiveFeatureState(
                active=False,
                weapon_type="NONE",
                remaining_s=0.0,
                is_free=False,
                confidence=round(min(1.0, best_ratio / max(self.glow_ratio_threshold, 1e-6)), 3),
            )

        elapsed = max(0.0, ts - self._activated_ts)
        rem = max(0.0, self.default_weapon_duration_s - elapsed)
        return ActiveFeatureState(
            active=True,
            weapon_type=self._weapon_type,
            remaining_s=round(rem, 2),
            is_free=True,
            confidence=round(min(1.0, best_ratio / max(self.glow_ratio_threshold, 1e-6)), 3),
        )


class RivalFireDetector:
    """Detects opponent-seat turret activity and hit-flash brightness spikes on boss targets."""

    def __init__(
        self,
        *,
        decay_per_second: float = 0.25,
        flash_delta_threshold: float = 28.0,
    ) -> None:
        self.decay_per_second: float = max(0.0, float(decay_per_second))
        self.flash_delta_threshold: float = float(flash_delta_threshold)
        self._prev_boss_luma: dict[int, float] = {}
        self._damage_scores: dict[int, float] = {}
        self._last_ts: float | None = None
        self._prev_rival_patch: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        self._prev_boss_luma.clear()
        self._damage_scores.clear()
        self._prev_rival_patch.clear()
        self._last_ts = None

    @staticmethod
    def _rival_seat_muzzle_roi(frame_shape: tuple[int, ...], seat_index: int) -> Rect:
        h, w = int(frame_shape[0]), int(frame_shape[1])
        if seat_index == 1:
            return (int(0.18 * w), int(0.75 * h), int(0.32 * w), int(0.88 * h))
        if seat_index == 2:
            return (int(0.68 * w), int(0.75 * h), int(0.82 * w), int(0.88 * h))
        if seat_index == 3:
            return (int(0.18 * w), int(0.12 * h), int(0.32 * w), int(0.25 * h))
        return (int(0.68 * w), int(0.12 * h), int(0.82 * w), int(0.25 * h))

    def _active_rival_seats(self, frame_bgr: np.ndarray, own_seat: int) -> int:
        active_rivals = 0
        for seat in (1, 2, 3, 4):
            if seat == own_seat:
                continue
            roi = self._rival_seat_muzzle_roi(frame_bgr.shape, seat)
            crop, _, _ = _crop_bgr(frame_bgr, roi)
            if crop.size == 0:
                continue
            gray = crop[::4, ::4].mean(axis=2, dtype=np.float32)
            prev = self._prev_rival_patch.get(seat)
            self._prev_rival_patch[seat] = gray
            if prev is not None and prev.shape == gray.shape:
                bright_muzzle = (gray >= 150.0) & (np.abs(gray - prev) >= 25.0)
                diff_ratio = float(np.count_nonzero(bright_muzzle)) / float(gray.size)
                if diff_ratio >= 0.08:
                    active_rivals += 1
        return active_rivals

    def update(
        self,
        frame_bgr: np.ndarray,
        targets: Sequence[TargetState],
        *,
        own_seat: int = 1,
        win_origin: tuple[int, int] = (0, 0),
        timestamp: float | None = None,
    ) -> dict[int, float]:
        """Update and return per-target ``external_damage_score`` map (for vulture sniping)."""
        ts = time.monotonic() if timestamp is None else float(timestamp)
        dt = max(0.0, ts - self._last_ts) if self._last_ts is not None else 0.0
        self._last_ts = ts

        if frame_bgr is None or frame_bgr.ndim != 3:
            return dict(self._damage_scores)

        active_rivals = self._active_rival_seats(frame_bgr, own_seat)
        h_img, w_img = frame_bgr.shape[:2]
        ox, oy = win_origin

        active_ids: set[int] = set()
        for t in targets:
            tid = int(t.target_id)
            active_ids.add(tid)
            score = self._damage_scores.get(tid, 0.0)
            if dt > 0.0 and score > 0.0:
                score = max(0.0, score - self.decay_per_second * dt)

            # Sample local target crop for hit-flash brightness spikes.
            lx = t.x - ox
            ly = t.y - oy
            r = max(12.0, t.hitbox_radius_px)
            x1 = max(0, int(lx - r))
            y1 = max(0, int(ly - r))
            x2 = min(w_img, int(lx + r))
            y2 = min(h_img, int(ly + r))
            if x2 > x1 and y2 > y1:
                patch = frame_bgr[y1:y2:4, x1:x2:4]
                if patch.size > 0:
                    luma = float(patch.mean())
                    prev_luma = self._prev_boss_luma.get(tid)
                    self._prev_boss_luma[tid] = luma
                    if prev_luma is not None and (luma - prev_luma) >= self.flash_delta_threshold:
                        # Hit flash spike; boosted when rival seats are actively firing.
                        score += 1.25 if active_rivals > 0 else 0.35

            if active_rivals > 0 and (t.is_boss or t.multiplier >= 25.0):
                score += 0.35 * float(active_rivals) * min(dt, 0.2)

            score = round(min(25.0, score), 4)
            self._damage_scores[tid] = score
            t.external_damage_score = score

        # Prune vanished targets.
        for old_tid in list(self._damage_scores.keys()):
            if old_tid not in active_ids:
                self._damage_scores.pop(old_tid, None)
                self._prev_boss_luma.pop(old_tid, None)

        return dict(self._damage_scores)
