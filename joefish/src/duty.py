"""Fire duty gate enforcing EV floor, minimum inter-shot gap, and max shots/sec."""


class Duty:
    """No shot without EV above the floor, plus gap and rate caps."""

    def __init__(self, ev_floor, min_gap_ms, max_per_s):
        self.floor, self.gap, self.cap = ev_floor, min_gap_ms, max_per_s
        self.last, self.recent = -1e9, []

    def allow(self, now, ev):
        if ev < self.floor:
            return False, f"ev {ev:.2f}"
        if (now - self.last) * 1000 < self.gap:
            return False, "gap"
        self.recent = [t for t in self.recent if now - t <= 1.0]
        if len(self.recent) >= self.cap:
            return False, "rate"
        return True, "ok"

    def fired(self, now):
        self.last = now
        self.recent.append(now)
