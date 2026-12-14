"""Aggregate per-attempt ledger returns into a z-scored table performance board."""
import json
import math
from collections import defaultdict
from pathlib import Path

MIN_SHOTS = 3000


def board(path="./returns.jsonl"):
    agg = defaultdict(
        lambda: {
            "shots": 0.0,
            "wagered": 0.0,
            "returned": 0.0,
            "r_sum": 0.0,
            "r_sq": 0.0,
            "modeled": 0.95,
            "attempts": 0,
        }
    )
    p = Path(path)
    if not p.exists():
        return []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        a = agg[r["sig"]]
        a["modeled"] = r["modeled"]
        a["attempts"] += 1
        a["wagered"] += r["wagered"]
        a["returned"] += r["returned"]
        a["shots"] += r["shots"]
        a["r_sum"] += r["rtp"] * r["shots"]
        if "r_sq" in r:
            a["r_sq"] += float(r["r_sq"])
        else:
            a["r_sq"] += (r["rtp"] ** 2) * r["shots"]
    out = []
    for sig, a in agg.items():
        n = a["shots"]
        mean = a["r_sum"] / n if n else 0.0
        sd = max(0.0, a["r_sq"] / n - mean * mean) ** 0.5 if n else 0.0
        z = (mean - a["modeled"]) / (sd / math.sqrt(n)) if n and sd else 0.0
        verdict = (
            "insufficient"
            if n < MIN_SHOTS
            else "drop"
            if z < -2
            else "hot"
            if z > 1
            else "as modelled"
        )
        out.append(
            {
                "sig": sig,
                "attempts": a["attempts"],
                "shots": int(n),
                "wagered": round(a["wagered"], 2),
                "returned": round(a["returned"], 2),
                "rtp": round(mean, 4),
                "modeled": a["modeled"],
                "edge": round((mean - a["modeled"]) * 100, 2),
                "z": round(z, 2),
                "verdict": verdict,
            }
        )
    return sorted(out, key=lambda r: r["z"])


def best_table(exclude=(), path="./returns.jsonl"):
    solid = [
        r for r in board(path) if r["verdict"] != "insufficient" and r["sig"] not in exclude
    ]
    if not solid:
        return None
    hot = [r for r in solid if r["verdict"] == "hot"]
    if hot:
        return max(hot, key=lambda r: r["z"])["sig"]
    viable = [r for r in solid if r["verdict"] != "drop"]
    pool = viable if viable else solid
    return max(pool, key=lambda r: r["z"])["sig"]
