"""Seat behavior profiler with 80-shot minimum and 95% Wilson lower-bound reputation gate."""
import math
from collections import defaultdict, deque


class Profiler:
    MIN_SHOTS = 80

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.shots = defaultdict(deque)
        self.kills = defaultdict(int)
        self.classes = defaultdict(lambda: defaultdict(int))
        self.commit = defaultdict(list)
        self.radial = defaultdict(list)
        self.dist = defaultdict(list)
        self.contest = defaultdict(list)
        self.holds = defaultdict(int)
        self.bursts = defaultdict(int)
        self.wagers = defaultdict(list)

    def on_shot(self, cid, now, track, contest, radial, wager=None):
        q = self.shots[cid]
        gap = now - q[-1] if q else 9.0
        q.append(now)
        if len(q) > 4000:
            q.popleft()
        self.holds[cid] += gap > 0.6
        self.bursts[cid] += gap <= 0.6
        if wager:
            self.wagers[cid].append(wager)
        if track:
            cx, cy = track.center
            self.radial[cid].append(radial)
            self.dist[cid].append(
                min(1.0, math.hypot(cx - self.W / 2, cy - self.H) / (self.H * 1.2))
            )
            self.classes[cid][track.cls] += 1
            self.contest[cid].append(contest)
            self.commit[cid].append(now)

    def on_kill(self, cid):
        self.kills[cid] += 1

    def shots_n(self, cid):
        return len(self.shots[cid])

    def reputation(self, cid):
        n, k = self.shots_n(cid), self.kills[cid]
        if n < self.MIN_SHOTS:
            return 0.0
        p = min(1.0, max(0.0, k / n))
        z = 1.96
        return max(
            0.0,
            (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)))
            / (1 + z * z / n),
        )

    def habits(self, cid):
        n = self.shots_n(cid)
        if n < self.MIN_SHOTS:
            return None
        span = max(1e-6, self.shots[cid][-1] - self.shots[cid][0])
        tot = self.holds[cid] + self.bursts[cid] or 1
        ct = sum(self.classes[cid].values()) or 1
        return {
            "cadence_hz": n / span,
            "hold_frac": self.holds[cid] / tot,
            "commit_s": (self.commit[cid][-1] - self.commit[cid][0])
            / max(1, len(self.commit[cid]) - 1)
            if len(self.commit[cid]) > 2
            else 1.6,
            "radial_pref": sum(self.radial[cid]) / len(self.radial[cid])
            if self.radial[cid]
            else -0.3,
            "dist_pref": sum(self.dist[cid]) / len(self.dist[cid])
            if self.dist[cid]
            else 0.45,
            "contest_tol": sum(self.contest[cid]) / len(self.contest[cid])
            if self.contest[cid]
            else 1.2,
            "class_mix": {c: k / ct for c, k in self.classes[cid].items()},
        }

    def leaderboard(self):
        return sorted(
            (
                {
                    "id": c,
                    "shots": self.shots_n(c),
                    "kills": self.kills[c],
                    "rep": round(self.reputation(c), 3),
                }
                for c in self.shots
            ),
            key=lambda r: -r["rep"],
        )
