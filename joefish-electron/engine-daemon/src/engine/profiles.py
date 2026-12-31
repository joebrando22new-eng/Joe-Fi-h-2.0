PROFILES = {
    "NUMERIC": dict(target="finisher", theta=0.25, use_probe=False, use_cusum=False, bet_frac=0.01, note="exact HP; strict gate"),
    "ORACLE": dict(target="bossFin", theta=0.20, use_probe=False, use_cusum=False, bet_frac=0.01, note="persistent bars; drop heat logic"),
    "PROBE": dict(target="bossFinReal", theta=0.15, use_probe=True, use_cusum=True, bet_frac=0.01, note="1-chip probe to read, commit in band"),
    "NONE": dict(target="vultCold", theta=0.12, use_probe=False, use_cusum=True, bet_frac=0.005, note="heat only; 0.88-0.93 ceiling"),
}

BET_LADDER = [(150, 0.04), (100, 0.03), (50, 0.02), (0, 0.01)]


def bet_for(chips, floor=1, cap=200):
    for threshold, frac in BET_LADDER:
        if chips >= threshold:
            return max(floor, min(cap, int(chips * frac)))
    return floor


def load(verdict):
    return dict(PROFILES.get(verdict, PROFILES["PROBE"]))
