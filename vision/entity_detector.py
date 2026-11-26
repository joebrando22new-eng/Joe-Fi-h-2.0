"""Semantic fish/boss classification, VFX rejection, optional ONNX detector, and Kalman tracking."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from harness.types import TargetState
from vision.live_vision import MotionTargetDetector, Rect, _crop_bgr


@dataclass(frozen=True)
class EntitySpec:
    """Species/archetype metadata linking detected sprites to HP, multiplier, and hitbox."""

    species_id: str
    label: str
    archetype: str
    base_multiplier: float
    hp_estimate: float
    hitbox_radius_px: float
    speed_prior_px_s: float
    area_px_min: float
    area_px_max: float
    is_boss: bool = False
    is_feature_weapon: bool = False


DEFAULT_ENTITY_SPECS: dict[str, EntitySpec] = {
    "small_schooling": EntitySpec(
        "small_schooling", "Small Schooling Fish", "schooling_farm", 2.0, 3.0, 14.0, 170.0, 120.0, 1200.0, False, False
    ),
    "medium_cruiser": EntitySpec(
        "medium_cruiser", "Medium Cruiser Fish", "schooling_farm", 8.0, 10.0, 24.0, 135.0, 1200.0, 3600.0, False, False
    ),
    "high_value_gold": EntitySpec(
        "high_value_gold", "High-Value Gold Target", "progressive_jackpot_boss", 25.0, 26.0, 34.0, 115.0, 3600.0, 8000.0, False, False
    ),
    "feature_crab_drill": EntitySpec(
        "feature_crab_drill", "Drill Crab", "feature_crab_weapon", 40.0, 38.0, 38.0, 105.0, 2800.0, 7500.0, False, True
    ),
    "feature_crab_laser": EntitySpec(
        "feature_crab_laser", "Laser Crab", "feature_crab_weapon", 45.0, 42.0, 38.0, 105.0, 2800.0, 7500.0, False, True
    ),
    "feature_crab_bomb": EntitySpec(
        "feature_crab_bomb", "Bomb Crab", "feature_crab_weapon", 50.0, 45.0, 40.0, 100.0, 3000.0, 8500.0, False, True
    ),
    "chain_lightning_fish": EntitySpec(
        "chain_lightning_fish", "Chain Lightning Trigger", "chain_and_vortex", 35.0, 30.0, 32.0, 120.0, 2400.0, 6800.0, False, True
    ),
    "vortex_trigger": EntitySpec(
        "vortex_trigger", "Vortex Ring Target", "chain_and_vortex", 30.0, 28.0, 34.0, 115.0, 2600.0, 7200.0, False, True
    ),
    "progressive_boss": EntitySpec(
        "progressive_boss", "Progressive Jackpot Boss", "progressive_jackpot_boss", 120.0, 95.0, 64.0, 85.0, 8000.0, 28000.0, True, False
    ),
    "mega_raid_boss": EntitySpec(
        "mega_raid_boss", "Mega Raid Boss", "mega_boss_raid", 250.0, 160.0, 86.0, 65.0, 28000.0, 120000.0, True, False
    ),
}


def _resolve_asset_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_file() or candidate.is_absolute():
        return candidate
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / candidate
        if bundled.is_file():
            return bundled
    repo_root = Path(__file__).resolve().parent.parent
    repo_candidate = repo_root / candidate
    if repo_candidate.is_file():
        return repo_candidate
    return candidate


def load_entity_catalog(path: str | Path = "config/entity_catalog.json") -> dict[str, EntitySpec]:
    """Load multi-class entity species specs from JSON, falling back to embedded defaults."""
    resolved = _resolve_asset_path(path)
    if not resolved.is_file():
        return dict(DEFAULT_ENTITY_SPECS)

    raw_text = resolved.read_text(encoding="utf-8")
    if "apex" in raw_text.lower():
        raise ValueError(f"Banned token 'Apex' detected in {resolved}")
    payload = json.loads(raw_text)
    entities = payload.get("entities") if isinstance(payload, Mapping) else None
    if not isinstance(entities, Mapping):
        return dict(DEFAULT_ENTITY_SPECS)

    loaded: dict[str, EntitySpec] = {}
    for species_id, row in entities.items():
        if not isinstance(row, Mapping):
            continue
        sid = str(species_id).strip()
        loaded[sid] = EntitySpec(
            species_id=sid,
            label=str(row.get("label", sid)),
            archetype=str(row.get("archetype", "schooling_farm")),
            base_multiplier=float(row.get("base_multiplier", 2.0)),
            hp_estimate=float(row.get("hp_estimate", 4.0)),
            hitbox_radius_px=float(row.get("hitbox_radius_px", 20.0)),
            speed_prior_px_s=float(row.get("speed_prior_px_s", 120.0)),
            area_px_min=float(row.get("area_px_min", 100.0)),
            area_px_max=float(row.get("area_px_max", 20000.0)),
            is_boss=bool(row.get("is_boss", False)),
            is_feature_weapon=bool(row.get("is_feature_weapon", False)),
        )
    return loaded or dict(DEFAULT_ENTITY_SPECS)


def _bbox_iou(
    ax: float,
    ay: float,
    aw: float,
    ah: float,
    bx: float,
    by: float,
    bw: float,
    bh: float,
) -> float:
    ax1, ay1, ax2, ay2 = ax - aw * 0.5, ay - ah * 0.5, ax + aw * 0.5, ay + ah * 0.5
    bx1, by1, bx2, by2 = bx - bw * 0.5, by - bh * 0.5, bx + bw * 0.5, by + bh * 0.5
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = max(1e-6, aw * ah + bw * bh - inter)
    return inter / union


class _KalmanTrack:
    """4-state constant-velocity Kalman filter [x, y, vx, vy] for occlusion-resilient tracking."""

    def __init__(
        self,
        target_id: int,
        measurement: TargetState,
        ts: float,
        *,
        process_noise: float = 25.0,
        measurement_noise: float = 16.0,
    ) -> None:
        self.target_id: int = target_id
        self.state = np.array(
            [float(measurement.x), float(measurement.y), float(measurement.vx), float(measurement.vy)],
            dtype=np.float64,
        )
        self.cov = np.diag([measurement_noise, measurement_noise, 400.0, 400.0]).astype(np.float64)
        self._q_scale = float(process_noise)
        self._r_mat = np.diag([measurement_noise, measurement_noise]).astype(np.float64)
        self.width: float = float(measurement.width)
        self.height: float = float(measurement.height)
        self.ev_score: float = float(measurement.ev_score)
        self.confidence: float = float(measurement.confidence)
        self.label: str = measurement.label
        self.species_id: str = measurement.species_id
        self.multiplier: float = float(measurement.multiplier)
        self.is_boss: bool = bool(measurement.is_boss)
        self.is_feature_weapon: bool = bool(measurement.is_feature_weapon)
        self.hitbox_radius_px: float = float(measurement.hitbox_radius_px)
        self.external_damage_score: float = float(measurement.external_damage_score)
        self.last_ts: float = float(ts)
        self.age_frames: int = 1
        self.missed_frames: int = 0

    def predict(self, ts: float) -> tuple[float, float]:
        dt = max(1e-3, min(0.5, float(ts) - self.last_ts))
        f_mat = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dt2 = dt * dt
        dt3 = dt2 * dt * 0.5
        dt4 = dt2 * dt2 * 0.25
        q_mat = self._q_scale * np.array(
            [
                [dt4, 0.0, dt3, 0.0],
                [0.0, dt4, 0.0, dt3],
                [dt3, 0.0, dt2, 0.0],
                [0.0, dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        self.state = f_mat @ self.state
        self.cov = f_mat @ self.cov @ f_mat.T + q_mat
        self.last_ts = float(ts)
        return float(self.state[0]), float(self.state[1])

    def correct(self, measurement: TargetState) -> None:
        z = np.array([float(measurement.x), float(measurement.y)], dtype=np.float64)
        h_mat = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        y = z - (h_mat @ self.state)
        s_mat = h_mat @ self.cov @ h_mat.T + self._r_mat
        k_mat = self.cov @ h_mat.T @ np.linalg.inv(s_mat)
        self.state = self.state + (k_mat @ y)
        eye = np.eye(4, dtype=np.float64)
        ikh = eye - (k_mat @ h_mat)
        self.cov = (ikh @ self.cov @ ikh.T) + (k_mat @ self._r_mat @ k_mat.T)

        # Blend bounding box & metadata smoothly so transient overlap doesn't distort dimensions.
        self.width = 0.7 * self.width + 0.3 * float(measurement.width)
        self.height = 0.7 * self.height + 0.3 * float(measurement.height)
        self.ev_score = float(measurement.ev_score)
        self.confidence = float(measurement.confidence)
        if measurement.species_id != "unknown":
            self.species_id = measurement.species_id
            self.label = measurement.label
            self.multiplier = float(measurement.multiplier)
            self.is_boss = bool(measurement.is_boss)
            self.is_feature_weapon = bool(measurement.is_feature_weapon)
            self.hitbox_radius_px = float(measurement.hitbox_radius_px)
        self.age_frames += 1
        self.missed_frames = 0

    def to_target_state(self) -> TargetState:
        # Clamp runaway predicted velocities to physical arcade bounds.
        vx = max(-900.0, min(900.0, float(self.state[2])))
        vy = max(-900.0, min(900.0, float(self.state[3])))
        return TargetState(
            target_id=self.target_id,
            x=float(self.state[0]),
            y=float(self.state[1]),
            vx=vx,
            vy=vy,
            ev_score=self.ev_score,
            width=self.width,
            height=self.height,
            confidence=self.confidence,
            label=self.label,
            multiplier=self.multiplier,
            is_boss=self.is_boss,
            timestamp=self.last_ts,
            track_age_frames=self.age_frames,
            species_id=self.species_id,
            hitbox_radius_px=self.hitbox_radius_px,
            missed_frames=self.missed_frames,
            external_damage_score=self.external_damage_score,
            is_feature_weapon=self.is_feature_weapon,
        )


class KalmanTargetTracker:
    """Multi-object constant-velocity Kalman tracker with occlusion coasting."""

    def __init__(
        self,
        *,
        max_missed_frames: int = 6,
        max_match_distance: float = 125.0,
        iou_bonus_px: float = 55.0,
        process_noise: float = 25.0,
        measurement_noise: float = 16.0,
        max_targets: int = 16,
    ) -> None:
        self.max_missed_frames: int = max(0, int(max_missed_frames))
        self.max_match_distance: float = float(max_match_distance)
        self.iou_bonus_px: float = float(iou_bonus_px)
        self._process_noise: float = float(process_noise)
        self._measurement_noise: float = float(measurement_noise)
        self.max_targets: int = max(1, int(max_targets))
        self._tracks: dict[int, _KalmanTrack] = {}
        self._next_id: int = 1

    def reset(self) -> None:
        self._tracks.clear()

    def update(
        self,
        detections: Sequence[TargetState],
        *,
        timestamp: float | None = None,
        bounds: Rect | None = None,
    ) -> list[TargetState]:
        """Predict existing tracks, associate new detections, and coast occluded tracks."""
        ts = time.monotonic() if timestamp is None else float(timestamp)

        for track in self._tracks.values():
            track.predict(ts)

        # Build min-cost pairs combining Euclidean distance and IoU overlap bonus.
        pairs: list[tuple[float, int, int]] = []
        for det_idx, det in enumerate(detections):
            for tid, track in self._tracks.items():
                px, py = float(track.state[0]), float(track.state[1])
                dist = math.hypot(float(det.x) - px, float(det.y) - py)
                if dist > self.max_match_distance:
                    continue
                iou = _bbox_iou(
                    float(det.x),
                    float(det.y),
                    max(8.0, float(det.width)),
                    max(8.0, float(det.height)),
                    px,
                    py,
                    max(8.0, track.width),
                    max(8.0, track.height),
                )
                cost = dist - self.iou_bonus_px * iou
                pairs.append((cost, det_idx, tid))
        pairs.sort(key=lambda item: item[0])

        matched_dets: set[int] = set()
        matched_tids: set[int] = set()
        for _, det_idx, tid in pairs:
            if det_idx in matched_dets or tid in matched_tids:
                continue
            self._tracks[tid].correct(detections[det_idx])
            matched_dets.add(det_idx)
            matched_tids.add(tid)

        # Spawn tracks for unmatched detections.
        spawned_tids: set[int] = set()
        for det_idx, det in enumerate(detections):
            if det_idx in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            spawned_tids.add(tid)
            self._tracks[tid] = _KalmanTrack(
                tid,
                det,
                ts,
                process_noise=self._process_noise,
                measurement_noise=self._measurement_noise,
            )

        # Coast unmatched tracks up to max_missed_frames (survives brief boss occlusions).
        to_delete: list[int] = []
        for tid, track in self._tracks.items():
            if tid in matched_tids or tid in spawned_tids:
                continue
            track.missed_frames += 1
            if track.missed_frames > self.max_missed_frames:
                to_delete.append(tid)
            elif bounds is not None:
                x1, y1, x2, y2 = bounds
                px, py = float(track.state[0]), float(track.state[1])
                if px < x1 - 40 or px > x2 + 40 or py < y1 - 40 or py > y2 + 40:
                    to_delete.append(tid)
        for tid in to_delete:
            del self._tracks[tid]

        out = [track.to_target_state() for track in self._tracks.values()]
        out.sort(key=lambda t: t.ev_score, reverse=True)
        return out[: self.max_targets]


def _classify_golden_dragon_blob(
    frame_bgr: np.ndarray,
    det: TargetState,
    catalog: Mapping[str, EntitySpec],
) -> EntitySpec:
    """Classify a detected Golden Dragon — Fortune King Jackpot sprite into one of 18 species."""
    h_img, w_img = frame_bgr.shape[:2]
    bw = max(1.0, float(det.width))
    bh = max(1.0, float(det.height))
    area = bw * bh
    norm_area = area * (1024.0 * 575.0) / max(1.0, float(w_img * h_img))
    aspect = max(bw, bh) / max(1.0, min(bw, bh))

    x1 = max(0, int(det.x - bw * 0.5))
    y1 = max(0, int(det.y - bh * 0.5))
    x2 = min(w_img, int(det.x + bw * 0.5))
    y2 = min(h_img, int(det.y + bh * 0.5))

    gold = pink = orange = red = blue = green = purple = dark = 0.0
    if x2 > x1 and y2 > y1:
        patch = frame_bgr[y1:y2:2, x1:x2:2]
        if patch.size > 0:
            b = patch[:, :, 0].astype(np.int16)
            g = patch[:, :, 1].astype(np.int16)
            r = patch[:, :, 2].astype(np.int16)
            n = max(1.0, float(r.size))
            mx = np.maximum(np.maximum(r, g), b)
            gold = float(np.count_nonzero((r >= 180) & (g >= 140) & (b <= 105))) / n
            pink = (
                float(np.count_nonzero((r >= 175) & (b >= 120) & (r > g + 35) & (b > g + 15))) / n
            )
            orange = (
                float(np.count_nonzero((r >= 185) & (g >= 70) & (g <= 165) & (b <= 85))) / n
            )
            red = float(np.count_nonzero((r >= 165) & (g <= 85) & (b <= 85))) / n
            blue = float(np.count_nonzero((b >= 170) & (r <= 100) & (b > g + 25))) / n
            green = float(np.count_nonzero((g >= 125) & (g > r + 20) & (g > b + 20))) / n
            purple = float(np.count_nonzero((r >= 110) & (b >= 130) & (g <= 95))) / n
            dark = float(np.count_nonzero(mx <= 75)) / n

    def _pick(sid: str, fallback: str = "small_clownfish") -> EntitySpec:
        if sid in catalog:
            return catalog[sid]
        if fallback in catalog:
            return catalog[fallback]
        return next(iter(catalog.values()))

    if norm_area >= 48000.0:
        if green >= 0.04:
            return _pick("emerald_dragon_boss")
        if dark >= 0.14 and gold < 0.12:
            return _pick("flame_orca_boss")
        if orange >= 0.08 and red >= 0.015:
            return _pick("lucky_buddha_koi_boss")
        if norm_area >= 95000.0 and gold >= 0.12:
            return _pick("fire_phoenix_boss")
        return _pick("golden_shark_boss")

    if norm_area >= 14000.0:
        if pink >= 0.14:
            return _pick("giant_pufferfish")
        if blue >= 0.18 and pink < 0.08:
            return _pick("blue_manta_ray")
        if green >= 0.06:
            return _pick("emerald_dragon_boss")
        if dark >= 0.14 and gold < 0.22 and orange < 0.15:
            return _pick("flame_orca_boss")
        if gold >= 0.20 and norm_area < 42000.0 and orange < 0.12:
            return _pick("golden_jellyfish_feature")
        if norm_area >= 32000.0 and gold >= 0.14:
            return _pick("golden_shark_boss")
        if orange >= 0.11:
            return _pick("giant_clownfish")
        if norm_area >= 28000.0:
            return _pick("golden_shark_boss")
        return _pick("giant_clownfish")

    if norm_area >= 6200.0:
        if pink >= 0.14:
            return _pick("giant_pufferfish")
        if blue >= 0.18:
            return _pick("blue_manta_ray")
        if green >= 0.05:
            return _pick("green_sea_turtle")
        if orange >= 0.14:
            return _pick("giant_clownfish")
        if dark >= 0.16:
            return _pick("flame_orca_boss")
        return _pick("green_sea_turtle")

    if norm_area >= 1900.0:
        if pink >= 0.12 and norm_area <= 2600.0:
            return _pick("pink_pufferfish_small")
        if pink >= 0.07:
            return _pick("pink_octopus")
        if red >= 0.06:
            return _pick("red_lobster")
        if purple >= 0.08 and aspect >= 2.2:
            return _pick("purple_swordfish")
        if purple >= 0.04 or (blue >= 0.18 and norm_area >= 3200.0):
            return _pick("purple_striped_fish")
        if norm_area <= 2950.0 and (orange >= 0.04 or gold >= 0.05):
            return _pick("small_orange_koi")
        return _pick("red_lobster")

    if pink >= 0.12:
        return _pick("pink_pufferfish_small")
    if norm_area < 700.0 and orange < 0.08:
        return _pick("tiny_butterfly_fish")
    if norm_area >= 1200.0 and (orange >= 0.04 or gold >= 0.05):
        return _pick("small_orange_koi")
    if orange >= 0.05:
        return _pick("small_clownfish")
    return _pick("tiny_butterfly_fish")


def _classify_blob_heuristic(
    frame_bgr: np.ndarray,
    det: TargetState,
    catalog: Mapping[str, EntitySpec],
) -> EntitySpec:
    """Classify a detected moving sprite into an EntitySpec using area, aspect, and color."""
    if "lucky_buddha_koi_boss" in catalog:
        return _classify_golden_dragon_blob(frame_bgr, det, catalog)

    area = max(1.0, float(det.width) * float(det.height))
    h_img, w_img = frame_bgr.shape[:2]
    x1 = max(0, int(det.x - det.width * 0.5))
    y1 = max(0, int(det.y - det.height * 0.5))
    x2 = min(w_img, int(det.x + det.width * 0.5))
    y2 = min(h_img, int(det.y + det.height * 0.5))

    gold_ratio = 0.0
    cyan_ratio = 0.0
    red_ratio = 0.0
    if x2 > x1 and y2 > y1:
        patch = frame_bgr[y1:y2:2, x1:x2:2]
        if patch.size > 0:
            b = patch[:, :, 0].astype(np.int16)
            g = patch[:, :, 1].astype(np.int16)
            r = patch[:, :, 2].astype(np.int16)
            n = float(r.size)
            gold_ratio = float(np.count_nonzero((r >= 180) & (g >= 140) & (b <= 100))) / n
            cyan_ratio = float(np.count_nonzero((b >= 175) & (g >= 175) & (r <= 115))) / n
            red_ratio = float(np.count_nonzero((r >= 180) & (g <= 95) & (b <= 95))) / n

    if area >= 28000.0 and "mega_raid_boss" in catalog:
        return catalog["mega_raid_boss"]
    if area >= 8000.0 and "progressive_boss" in catalog:
        return catalog["progressive_boss"]
    if 2400.0 <= area <= 8500.0:
        if cyan_ratio >= 0.18 and "chain_lightning_fish" in catalog:
            return catalog["chain_lightning_fish"]
        if red_ratio >= 0.20 and "feature_crab_bomb" in catalog:
            return catalog["feature_crab_bomb"]
        if gold_ratio >= 0.18 and "high_value_gold" in catalog:
            return catalog["high_value_gold"]
    if area >= 3600.0 and "high_value_gold" in catalog:
        return catalog["high_value_gold"]
    if area >= 1200.0 and "medium_cruiser" in catalog:
        return catalog["medium_cruiser"]
    return catalog.get("small_schooling", DEFAULT_ENTITY_SPECS["small_schooling"])


def _is_vfx_explosion_or_bullet(frame_bgr: np.ndarray, det: TargetState) -> bool:
    """Reject obvious particle bursts, coin flashes, dark broadcast toasts, and bullet dots."""
    w = float(det.width)
    h = float(det.height)
    area = w * h
    if area < 96.0:
        return True
    aspect = max(w, h) / max(1.0, min(w, h))
    if aspect > 8.5 and area < 900.0:
        # Thin fast bullet streak.
        return True

    h_img, w_img = frame_bgr.shape[:2]
    x1 = max(0, int(det.x - w * 0.5))
    y1 = max(0, int(det.y - h * 0.5))
    x2 = min(w_img, int(det.x + w * 0.5))
    y2 = min(h_img, int(det.y + h * 0.5))
    if x2 > x1 and y2 > y1:
        patch = frame_bgr[y1:y2:2, x1:x2:2]
        if patch.size > 0:
            min_ch = np.minimum(np.minimum(patch[:, :, 0], patch[:, :, 1]), patch[:, :, 2])
            if float(np.count_nonzero(min_ch >= 235)) / float(min_ch.size) > 0.78:
                return True
            # Reject wide dark semi-transparent broadcast toast banners (e.g. "...obtained 177 Bonus!").
            if w >= 240.0 and h <= 56.0 and (w / max(1.0, h)) >= 5.5:
                max_ch = np.maximum(np.maximum(patch[:, :, 0], patch[:, :, 1]), patch[:, :, 2])
                if float(np.count_nonzero(max_ch <= 115)) / float(max_ch.size) >= 0.45:
                    return True
    return False


class OnnxFishDetector:
    """Semantic fish/boss detector with optional ONNX Runtime backend + Kalman tracking.

    Strictly obeys ANTIGRAVITY_RULES.md: NEVER fabricates dummy ML weights. When no
    real ``.onnx`` model file exists on disk, transparently runs motion segmentation
    with VFX rejection, ``entity_catalog.json`` classification, and 4-state Kalman
    multi-object tracking.
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        catalog_path: str | Path = "config/entity_catalog.json",
        conf_threshold: float = 0.55,
        iou_threshold: float = 0.45,
        max_missed_frames: int = 6,
        max_targets: int = 12,
    ) -> None:
        self.catalog: dict[str, EntitySpec] = load_entity_catalog(catalog_path)
        self.conf_threshold: float = float(conf_threshold)
        self.iou_threshold: float = float(iou_threshold)
        self.max_targets: int = max(1, int(max_targets))

        self._motion = MotionTargetDetector(max_targets=max_targets * 2)
        self.tracker = KalmanTargetTracker(
            max_missed_frames=max_missed_frames,
            max_targets=max_targets,
        )
        self._session: Any | None = None
        self._backend: str = "heuristic_kalman"
        self._load_error: str | None = None

        if model_path is not None:
            resolved = _resolve_asset_path(model_path)
            if resolved.is_file():
                try:
                    import onnxruntime as ort  # type: ignore[import-not-found]

                    self._session = ort.InferenceSession(
                        str(resolved), providers=["CPUExecutionProvider"]
                    )
                    self._backend = "onnx_kalman"
                except Exception as exc:
                    self._load_error = f"{type(exc).__name__}: {exc}"
            else:
                self._load_error = "no_model_file"

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def reset(self) -> None:
        self._motion.reset()
        self.tracker.reset()

    def _nms(
        self,
        boxes: list[tuple[float, float, float, float, float, int]],
    ) -> list[tuple[float, float, float, float, float, int]]:
        """Greedy non-maximum suppression over ``(cx, cy, w, h, conf, cls_idx)`` tuples."""
        ordered = sorted(boxes, key=lambda item: item[4], reverse=True)
        kept: list[tuple[float, float, float, float, float, int]] = []
        for cand in ordered:
            cx, cy, cw, ch, _, _ = cand
            if all(
                _bbox_iou(cx, cy, cw, ch, k[0], k[1], k[2], k[3]) < self.iou_threshold
                for k in kept
            ):
                kept.append(cand)
        return kept

    def _infer_onnx(
        self,
        crop_bgr: np.ndarray,
        origin_x: int,
        origin_y: int,
        ts: float,
    ) -> list[TargetState] | None:
        """Run loaded ONNX session on ``crop_bgr``; returns ``None`` if unsupported/failed."""
        if self._session is None:
            return None
        try:
            inp = self._session.get_inputs()[0]
            shape = inp.shape
            in_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0 else 640
            in_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) and shape[3] > 0 else 640

            ch, cw = crop_bgr.shape[:2]
            ys = np.linspace(0, max(0, ch - 1), in_h).astype(np.int32)
            xs = np.linspace(0, max(0, cw - 1), in_w).astype(np.int32)
            resized = crop_bgr[ys][:, xs, ::-1].astype(np.float32) / 255.0  # BGR -> RGB
            tensor = np.transpose(resized, (2, 0, 1))[None, ...]

            outputs = self._session.run(None, {inp.name: tensor})
            if not outputs:
                return None
            raw = np.asarray(outputs[0], dtype=np.float32)
            if raw.ndim == 3 and raw.shape[0] == 1:
                raw = raw[0]
            if raw.ndim != 2:
                return None

            # YOLOv8 raw head emits (4+C, num_anchors) where num_anchors >= 64 >> attrs.
            # Never transpose end-to-end (N, 6) detection arrays even when N < 6.
            if (
                raw.shape[1] != 6
                and raw.shape[0] >= 5
                and raw.shape[0] < raw.shape[1]
                and raw.shape[1] >= 64
            ):
                raw = raw.T
            if raw.shape[1] < 5:
                return None

            sx = float(cw) / float(in_w)
            sy = float(ch) / float(in_h)
            candidates: list[tuple[float, float, float, float, float, int]] = []
            if raw.shape[1] == 6:
                # End-to-end NMS format: [x1, y1, x2, y2, score, class_id]
                for row in raw:
                    conf = float(row[4])
                    if conf < self.conf_threshold:
                        continue
                    x1, y1, x2, y2 = float(row[0]) * sx, float(row[1]) * sy, float(row[2]) * sx, float(row[3]) * sy
                    bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)
                    candidates.append((origin_x + x1 + bw * 0.5, origin_y + y1 + bh * 0.5, bw, bh, conf, int(row[5])))
            else:
                # Standard YOLOv8 [cx, cy, w, h, cls0, cls1, ...]
                cls_scores = raw[:, 4:]
                cls_ids = np.argmax(cls_scores, axis=1)
                confs = cls_scores[np.arange(raw.shape[0]), cls_ids]
                mask = confs >= self.conf_threshold
                for row, conf, cls_id in zip(raw[mask], confs[mask], cls_ids[mask]):
                    cx = origin_x + float(row[0]) * sx
                    cy = origin_y + float(row[1]) * sy
                    bw = max(4.0, float(row[2]) * sx)
                    bh = max(4.0, float(row[3]) * sy)
                    candidates.append((cx, cy, bw, bh, float(conf), int(cls_id)))

            kept = self._nms(candidates)
            spec_list = list(self.catalog.values())
            results: list[TargetState] = []
            for idx, (cx, cy, bw, bh, conf, cls_id) in enumerate(kept, start=1):
                spec = spec_list[cls_id % len(spec_list)] if spec_list else DEFAULT_ENTITY_SPECS["small_schooling"]
                ev = (
                    math.log1p(spec.base_multiplier)
                    * (1.35 if spec.is_feature_weapon else 1.0)
                    * (1.25 if spec.is_boss else 1.0)
                    * max(0.35, conf)
                )
                hitbox_r = max(spec.hitbox_radius_px, min(bw, bh) * 0.45)
                results.append(
                    TargetState(
                        target_id=idx,
                        x=cx,
                        y=cy,
                        vx=0.0,
                        vy=0.0,
                        ev_score=round(ev, 4),
                        width=bw,
                        height=bh,
                        confidence=round(conf, 4),
                        label=spec.label,
                        multiplier=spec.base_multiplier,
                        is_boss=spec.is_boss,
                        timestamp=ts,
                        species_id=spec.species_id,
                        hitbox_radius_px=round(hitbox_r, 2),
                        is_feature_weapon=spec.is_feature_weapon,
                    )
                )
            return results
        except Exception as exc:
            self._load_error = f"onnx_infer_fallback:{type(exc).__name__}"
            return None

    def detect(
        self,
        frame_bgr: np.ndarray,
        playfield_roi: Rect | None = None,
        *,
        timestamp: float | None = None,
    ) -> list[TargetState]:
        """Detect, filter VFX, classify into EntitySpecs, and Kalman-track targets."""
        ts = time.monotonic() if timestamp is None else float(timestamp)
        crop, origin_x, origin_y = _crop_bgr(frame_bgr, playfield_roi)
        if crop.size == 0:
            return []

        bounds = playfield_roi or (origin_x, origin_y, origin_x + crop.shape[1], origin_y + crop.shape[0])

        if self._session is not None:
            onnx_dets = self._infer_onnx(crop, origin_x, origin_y, ts)
            if onnx_dets is not None:
                return self.tracker.update(onnx_dets, timestamp=ts, bounds=bounds)

        raw_motion = self._motion.detect(frame_bgr, playfield_roi, timestamp=ts)
        classified: list[TargetState] = []
        for det in raw_motion:
            if _is_vfx_explosion_or_bullet(frame_bgr, det):
                continue
            spec = _classify_blob_heuristic(frame_bgr, det, self.catalog)
            # EV integrates semantic multiplier/boss/feature priority + motion confidence.
            ev = (
                math.log1p(spec.base_multiplier)
                * (1.35 if spec.is_feature_weapon else 1.0)
                * (1.25 if spec.is_boss else 1.0)
                * max(0.35, det.confidence)
            )
            hitbox_r = max(spec.hitbox_radius_px, min(det.width, det.height) * 0.45)
            classified.append(
                TargetState(
                    target_id=det.target_id,
                    x=det.x,
                    y=det.y,
                    vx=det.vx,
                    vy=det.vy,
                    ev_score=round(ev, 4),
                    width=det.width,
                    height=det.height,
                    confidence=det.confidence,
                    label=spec.label,
                    multiplier=spec.base_multiplier,
                    is_boss=spec.is_boss,
                    timestamp=ts,
                    track_age_frames=det.track_age_frames,
                    species_id=spec.species_id,
                    hitbox_radius_px=round(hitbox_r, 2),
                    is_feature_weapon=spec.is_feature_weapon,
                )
            )

        return self.tracker.update(classified, timestamp=ts, bounds=bounds)
