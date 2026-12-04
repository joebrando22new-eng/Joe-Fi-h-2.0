"""Monte Carlo bankroll campaign simulator for proportional sizing & ratchet policy."""
import random
import sys

TIERS = [
    (2, 0.1567),
    (5, 0.0461),
    (12, 0.0138),
    (40, 0.00277),
    (150, 0.000553),
    (500, 0.0000922),
]
MIN_WAGER, MAX_WAGER = 0.20, 200.0


def draw(rtp):
    s, r, acc = rtp / 0.95, random.random(), 0.0
    for m, p in TIERS:
        acc += p * s
        if r < acc:
            return m
    return 0.0


def run(rtp, frac, start=20.0, target=1000.0, max_shots=40000):
    bal, peak = start, start
    for shot in range(1, max_shots + 1):
        wager = max(MIN_WAGER, min(MAX_WAGER, max(bal, peak * 0.30) * frac))
        m = draw(rtp)
        bal += wager * (m - 1) if m else -wager
        peak = max(peak, bal)
        if bal >= target:
            return True, shot
        if bal < MIN_WAGER:
            return False, shot
    return False, max_shots


def campaign(rtp, frac, attempts, deposit=20.0, target=1000.0):
    spend = 0.0
    for i in range(1, attempts + 1):
        spend += deposit
        ok, _ = run(rtp, frac, start=deposit, target=target)
        if ok:
            return True, spend, i
    return False, spend, attempts


def sweep(rtp=0.95, runs=500, attempts=25):
    print(f"RTP {rtp:.3f} runs {runs} attempts {attempts}")
    for frac in (0.01, 0.02, 0.04, 0.07, 0.1):
        hits = spends = lens = 0
        for _ in range(runs):
            ok, sp, n = campaign(rtp, frac, attempts)
            hits += ok
            if ok:
                spends += sp
                lens += n
        print(
            f"frac {frac:.2f} hit {100 * hits / runs:5.1f}% "
            f"spend {spends / hits if hits else 0:6.0f} "
            f"attempts {lens / hits if hits else 0:4.1f}"
        )


if __name__ == "__main__":
    for r in (0.95, 0.97):
        sweep(r, int(sys.argv[1]) if len(sys.argv) > 1 else 300)
