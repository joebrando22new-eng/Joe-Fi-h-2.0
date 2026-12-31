"""GENERATED from shared/rules-spec.json by tools/build/sync_rules_spec.py.

Do not edit by hand; edit the JSON spec and run the sync tool.
"""

from __future__ import annotations

DMG_CUT = 0.75
BOSS_BUDGET_MULT = 3.0

CLASSES = {
    "min": ((1.1, 2.6), 0.78),
    "mid": ((3.0, 7.0), 0.74),
    "big": ((9.0, 22.0), 0.68),
    "dragon": ((150.0, 200.0), 0.55),
    "toad": ((300.0, 300.0), 0.42),
}

PRIORS = {
    c: ((lo + hi) / 2 * DMG_CUT / r, max(1e-6, (hi - lo) / 4 * DMG_CUT / r))
    for c, ((lo, hi), r) in CLASSES.items()
}

LULL_WINDOW = 100
LULL_MIN_KILLS = 2
DEPLETION_FISH = 5
OVERKILL_SHOOTERS = 2
CONVERGE_SEATS = 3
CONVERGE_WINDOW = 5
CONVERGE_RADIUS = 60
OUTCOME_HORIZON = 40

TTL = {
    "lull": 30,
    "depletion": 20,
    "overkill": 10,
    "converge": 15,
    "refill": 25,
    "cluster": 15,
    "downgrade": 120,
    "rebuy": 120,
}
