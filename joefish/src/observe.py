"""Four-cannon bullet observer and kill attribution across all four seats."""
import math
from collections import defaultdict, deque
import cv2
import numpy as np


class Observer:
    def __init__(self, our_cannon, W, H, foreign_cannons=None):
        self.ours, self.W, self.H = tuple(our_cannon), W, H
        self.prev = None
        self.cannons = {}
        self.active = {}
        self.seat_names = {}
        self.next_id = 0
        self.bullets = deque(maxlen=400)
        self.contest = defaultdict(float)

        # Register our cannon and any known corner seats (inactive until they fire)
        self.our_id = self._register_anchor(self.ours[0], self.ours[1], seat="bl")
        if isinstance(foreign_cannons, dict):
            for seat, pt in foreign_cannons.items():
                self._register_anchor(pt[0], pt[1], seat=seat)
        elif foreign_cannons:
            for idx, pt in enumerate(foreign_cannons):
                self._register_anchor(pt[0], pt[1], seat=f"f{idx}")

    def _register_anchor(self, x, y, seat=None):
        cid = self.next_id
        self.next_id += 1
        self.cannons[cid] = (float(x), float(y), 0.0)
        if seat is not None:
            self.seat_names[cid] = seat
        return cid

    def _blobs(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.prev is None:
            self.prev = g
            return []
        d = cv2.absdiff(self.prev, g)
        self.prev = g
        _, th = cv2.threshold(d, 55, 255, cv2.THRESH_BINARY)
        out = []
        for c in cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if not 3 < cv2.contourArea(c) < 160:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if w / max(h, 1) > 3.5 or h / max(w, 1) > 3.5:
                continue
            out.append((x + w / 2, y + h / 2))
        return out

    def _cannon_for(self, x, y, now):
        best, dist = None, 95.0
        for cid, (cx, cy, _) in self.cannons.items():
            d = math.hypot(cx - x, cy - y)
            if d < dist:
                best, dist = cid, d
        if best is not None:
            cx, cy, _ = self.cannons[best]
            self.cannons[best] = (cx, cy, now)
            self.active[best] = now
            return best
        if y > self.H * 0.75 or y < self.H * 0.25:
            best = self.next_id
            self.next_id += 1
            self.cannons[best] = (x, y, now)
            self.active[best] = now
            return best
        return None

    def is_ours(self, cid):
        if cid not in self.cannons:
            return False
        cx, cy, _ = self.cannons[cid]
        return math.hypot(cx - self.ours[0], cy - self.ours[1]) < 45

    def seat_of(self, cid):
        return self.seat_names.get(cid)

    def update(self, frame, tracks, now):
        events = []
        for b in self._blobs(frame):
            cid = self._cannon_for(*b, now)
            if cid is not None:
                self.bullets.append((b[0], b[1], 0.0, 0.0, cid, now))
                nearest, radial = None, 0.0
                if tracks:
                    cx, cy, _ = self.cannons[cid]
                    nearest = min(
                        tracks,
                        key=lambda t: math.hypot(t.center[0] - b[0], t.center[1] - b[1]),
                    )
                    r = max(1e-6, math.hypot(nearest.center[0] - cx, nearest.center[1] - cy))
                    radial = (
                        (nearest.center[0] - cx) * nearest.velocity[0]
                        + (nearest.center[1] - cy) * nearest.velocity[1]
                    ) / r / 25.0
                    radial = max(-1.0, min(1.0, radial))
                events.append((cid, b[0], b[1], nearest, radial, self.seat_of(cid)))
        for cid in list(self.active):
            if now - self.active[cid] > 60:
                del self.active[cid]
                if cid not in self.seat_names:
                    self.cannons.pop(cid, None)
        self.contest.clear()
        for bx, by, _, _, oid, bt in self.bullets:
            if now - bt > 0.5 or self.is_ours(oid):
                continue
            for t in tracks:
                if math.hypot(t.center[0] - bx, t.center[1] - by) < 55:
                    self.contest[t.id] += 1
        return events

    def attribute_cid(self, track, now):
        near = [
            (bt, oid)
            for bx, by, _, _, oid, bt in self.bullets
            if now - bt < 0.25 and math.hypot(bx - track.center[0], by - track.center[1]) < 70
        ]
        if not near:
            return None, None
        cid = max(near)[1]
        return ("ours" if self.is_ours(cid) else "foreign"), cid

    def attribute(self, track, now):
        who, _ = self.attribute_cid(track, now)
        return who

    def others(self):
        return sum(1 for c in self.active if not self.is_ours(c))

    def contested(self, tid):
        return self.contest.get(tid, 0.0)
