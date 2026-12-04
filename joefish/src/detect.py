"""Motion-based fish detector and multi-frame centroid tracker."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class Track:
    id: int
    cls: str
    box: tuple
    velocity: tuple = (0.0, 0.0)
    shots: int = 0
    kills: int = 0
    last_seen: float = 0.0
    field_value: int = 0
    field_provenance: str = ""
    fill: float = 0.0

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def velocity_norm(self):
        return (self.velocity[0] ** 2 + self.velocity[1] ** 2) ** 0.5

    @property
    def accuracy(self):
        return self.kills / self.shots if self.shots else 0.5


class Detector:
    def __init__(self, profile, values, cannon, threshold=0.34):
        self.values, self.threshold, self.cannon = values, threshold, cannon
        self.centroids = {
            c["name"]: np.float32(c["centroid"])
            for c in profile.get("classes", [])
            if c.get("centroid")
        }
        self.bg = cv2.createBackgroundSubtractorMOG2(history=90, varThreshold=26)
        self.tracks, self._next = {}, 0

    def _assign(self, crop):
        if not self.centroids or crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h, w = crop.shape[:2]
        f = np.float32(
            [
                hsv[:, :, 0].mean() / 180,
                hsv[:, :, 1].mean() / 255,
                hsv[:, :, 2].mean() / 255,
                w / 220,
                h / 220,
            ]
        )
        best, name = 9e9, None
        for k, c in self.centroids.items():
            d = float(np.linalg.norm(f - c))
            if d < best:
                best, name = d, k
        return name if best < self.threshold else None

    def _classify_gold(self, crop):
        """No learned clusters yet: gold hue + size decides the class."""
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0].mean(), hsv[:, :, 1].mean(), hsv[:, :, 2].mean()
        hh, ww = crop.shape[:2]
        if not (s > 90 and v > 110):
            return "small_fish"
        gold = 12 <= h <= 40
        if not gold:
            return "small_fish"
        if hh * ww > 9000:
            return "golden_dragon"
        if hh * ww > 4500:
            return "golden_koi"
        return "octopus"

    def track(self, frame, now):
        mask = self.bg.apply(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
        alive, seen = {}, set()
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if not (16 < w < 260 and 16 < h < 260 and 0.3 < w / h < 3.2):
                continue
            crop = frame[y : y + h, x : x + w]
            cls = self._assign(crop) or self._classify_gold(crop)
            if cls not in self.values:
                continue
            cx, cy = x + w / 2, y + h / 2
            tid, best = None, 70.0
            for t in self.tracks.values():
                d = ((t.center[0] - cx) ** 2 + (t.center[1] - cy) ** 2) ** 0.5
                if d < best and t.id not in seen:
                    tid, best = t.id, d
            if tid is None:
                t = Track(self._next, cls, (x, y, x + w, y + h))
                self._next += 1
            else:
                t = self.tracks[tid]
            prev = t.center
            t.box, t.cls, t.last_seen = (x, y, x + w, y + h), cls, now
            t.velocity = (t.center[0] - prev[0], t.center[1] - prev[1])
            alive[t.id] = self.tracks[t.id] = t
            seen.add(t.id)
        for tid in list(self.tracks):
            if tid not in alive and now - self.tracks[tid].last_seen > 1.2:
                del self.tracks[tid]
        return list(alive.values())
