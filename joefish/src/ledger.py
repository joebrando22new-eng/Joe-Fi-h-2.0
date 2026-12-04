"""Per-attempt shot ledger, kill attribution, RTP/z-score tracking, and JSONL persistence."""
import json
import math
import time


class Ledger:
    def __init__(self, sig, modeled, values, attempt, path="./returns.jsonl"):
        self.sig, self.modeled, self.values = sig, modeled, values
        self.attempt, self.path = attempt, path
        self.wagered = self.returned = self.n = self.r_sum = self.r_sq = 0.0
        self.by_class, self.pending = {}, {}
        self.refusals = []

    def refuse(self, stage, reason, now=None):
        msg = str(reason or "").strip()
        if not msg:
            raise ValueError("refusal reason must be non-empty")
        self.refusals.append(
            {
                "stage": str(stage),
                "reason": msg,
                "ts": time.time() if now is None else float(now),
            }
        )
        return self.refusals[-1]

    def shot(self, track, wager, x):
        track.shots += 1
        self.n += 1
        self.wagered += wager
        self.pending[track.id] = {
            "cls": track.cls,
            "box": track.box,
            "wager": wager,
            "x": x,
            "value": getattr(track, "field_value", 0),
        }

    def resolve(self, live_ids, size, model, observer, now, profiler=None):
        W, H = size
        for tid in list(self.pending):
            if tid in live_ids:
                continue
            p = self.pending.pop(tid)
            x1, y1, x2, y2 = p["box"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            killed = 40 < cx < W - 40 and 40 < cy < H - 40
            killer, killer_cid = (None, None)
            if killed:
                if hasattr(observer, "attribute_cid"):
                    killer, killer_cid = observer.attribute_cid(
                        type("T", (), {"center": (cx, cy)})(), now
                    )
                else:
                    killer = observer.attribute(
                        type("T", (), {"center": (cx, cy)})(), now
                    )
            rec = self.by_class.setdefault(p["cls"], {"shots": 0, "kills": 0})
            rec["shots"] += 1
            reward = 0.0
            if killed and killer == "ours":
                rec["kills"] += 1
                reward = 1.0
                value = p["value"] or self.values[p["cls"]][0]
                self.returned += value * p["wager"]
                self.r_sum += value
                self.r_sq += value**2
            elif killed and killer == "foreign" and profiler is not None and killer_cid is not None:
                profiler.on_kill(killer_cid)
            model.update(p["x"], p["cls"], reward, p["wager"])

    def accuracy(self, c):
        r = self.by_class.get(c)
        return (r["kills"] + 2) / (r["shots"] + 4) if r else 0.5

    def rtp(self):
        return self.r_sum / self.n if self.n else 0.0

    def sd(self):
        if self.n < 2:
            return 0.0
        m = self.r_sum / self.n
        return max(0.0, self.r_sq / self.n - m * m) ** 0.5

    def z(self):
        se = self.sd() / math.sqrt(self.n) if self.n else 0.0
        return (self.rtp() - self.modeled) / se if se else 0.0

    def summary(self):
        return {
            "sig": self.sig,
            "attempt": self.attempt,
            "ts": time.time(),
            "shots": int(self.n),
            "wagered": round(self.wagered, 2),
            "returned": round(self.returned, 2),
            "rtp": round(self.rtp(), 4),
            "r_sq": round(self.r_sq, 4),
            "modeled": self.modeled,
            "z": round(self.z(), 2),
            "refusals": len(self.refusals),
            "provenance": "measured",
        }

    def dump(self):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(self.summary()) + "\n")
