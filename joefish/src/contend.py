"""Track contention hit-rate estimator."""
from collections import defaultdict, deque


class Contention:
    """Estimated remaining lifetime from local hit-rate density."""

    def __init__(self, window=12):
        self.hits, self.window = defaultdict(deque), window

    def note(self, tid, now):
        q = self.hits[tid]
        q.append(now)
        while len(q) > self.window:
            q.popleft()

    def lifetime_ms(self, track, now):
        q = self.hits.get(track.id)
        if not q or len(q) < 2:
            return float("inf")
        span = now - q[0]
        if span <= 0:
            return float("inf")
        rate = len(q) / span
        return max(0.0, 1.0 - track.fill) / rate * 1000 if rate else float("inf")

    def prune(self, live_ids):
        for tid in list(self.hits):
            if tid not in live_ids:
                del self.hits[tid]
