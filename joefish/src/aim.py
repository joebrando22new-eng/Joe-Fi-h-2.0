"""Target scoring, ballistic lead calculation, and hysteresis selection."""
import math
from learn import features


class Aimer:
    def __init__(self, cfg, values, model, observer, wager_fn, cannon, W, H, book):
        self.cfg, self.values, self.model = cfg, values, model
        self.observer, self.wager_fn = observer, wager_fn
        self.anchor, self.W, self.H, self.book = cannon, W, H, book
        self.current, self.since = None, 0.0

    def _lead(self, cx, cy, vx, vy):
        t, (ax, ay) = 0.0, self.anchor
        px, py = cx, cy
        for _ in range(6):
            px, py = cx + vx * t, cy + vy * t
            t = min(math.hypot(px - ax, py - ay) / self.cfg["bullet_speed_px_s"], 0.6)
        return px, py

    def value_with_provenance(self, t):
        """Field-read values beat table values beat tier guesses."""
        if getattr(t, "field_value", 0):
            return float(t.field_value), getattr(t, "field_provenance", "") or "measured"
        entry = self.values.get(t.cls)
        if entry is not None:
            if len(entry) >= 3:
                return float(entry[0]), entry[2]
            return float(entry[0]), "exact"
        return 2.0, "inferred"

    def value_of(self, t):
        v, _ = self.value_with_provenance(t)
        return v

    def score(self, t, params, now):
        if t.cls not in params["allow"] or now - t.last_seen > 0.4:
            return 0.0
        c = self.observer.contested(t.id)
        x = features(
            t, self.W, self.H, self.anchor, c, self.wager_fn(), self.model.rate(t.cls), now
        )
        s = self.model.score(x, t.cls, max(self.wager_fn(), 1e-6), self.value_of(t))
        toward = (
            (t.center[0] - self.anchor[0]) * t.velocity[0]
            + (t.center[1] - self.anchor[1]) * t.velocity[1]
        ) > 0
        s *= 1.0 + self.book.get("radial_pref") * (1 if toward else -1)
        s *= 1.0 + self.book.get("dist_pref") * (1.0 - x[3])
        tol = self.book.get("contest_tol")
        if c > tol:
            s *= 1.0 / (1.0 + 0.55 * (c - tol))
        s *= self.book.class_boost().get(t.cls, 1.0)
        s *= params["priority"].get(t.cls, 1.0)
        s *= params.get("jackpot_boost", {}).get(t.cls, 1.0)
        return s

    def choose(self, tracks, params, now):
        ranked = sorted(
            ((self.score(t, params, now), t) for t in tracks),
            key=lambda p: p[0],
            reverse=True,
        )
        if not ranked or ranked[0][0] <= 0:
            self.current = None
            return None
        top, best = ranked[0]
        hyst = params.get("hysteresis", self.cfg["hysteresis"])
        if self.current is not None and any(t.id == self.current.id for t in tracks):
            if self.score(self.current, params, now) > top * (1 - hyst):
                best = self.current
        if best is not self.current:
            self.since = now
        self.current = best
        lx, ly = self._lead(*best.center, *best.velocity)
        return (lx, ly, best, top)

    def should_abandon(self, now):
        return self.current is not None and now - self.since > self.book.get("commit_s") * 1.6

    def hold(self, best):
        return best < self.model.hold_q * 0.5
