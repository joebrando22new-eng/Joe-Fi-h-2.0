from engine.rules_engine import RulesEngine, Session, Weapon
from engine.rules_spec import BOSS_BUDGET_MULT, DMG_CUT
from engine.profiles import bet_for, load as load_profile

WEAPON_SPECS = [
    ("needle", 40, 1.0, 3),
    ("chain", 60, 1.2, 4),
    ("trip", 90, 3.0, 1),
    ("quad", 150, 4.0, 1),
    ("dyn", 120, 1.5, None),
    ("fullcatch", 200, 8.0, 1),
]


def make_weapons():
    return [Weapon(*spec) for spec in WEAPON_SPECS]


WEAPONS = make_weapons()


def boss_in_band(tank, engine):
    for f in tank:
        if f.cls not in ("toad", "dragon"):
            continue
        if f.p_kill(DMG_CUT * BOSS_BUDGET_MULT) >= engine.fresh_pk:
            return True
    return False


def run(detector, verdict, *, ticks=4000, dry_run=False, target=10000, cancel_check=None):
    prof = load_profile(verdict)
    engine = RulesEngine(theta=prof["theta"])
    weapons = make_weapons()
    start = detector.chips()
    sess = Session(start_chips=start, target_chips=target, max_ticks=ticks)
    shots = 0
    holds = {"lull": 0, "depletion": 0}
    for tick in range(ticks):
        if cancel_check is not None and tick % 25 == 0 and cancel_check():
            return {"start": start, "end": detector.chips(), "shots": shots, "holds": holds, "cancelled": True}
        tank, _, flashes, kills = detector.sample(tick)
        chips = detector.chips()
        shot = engine.step(
            tick=tick,
            tank=tank,
            weapons=weapons,
            chips=chips,
            bet=bet_for(chips),
            sess=sess,
            flashes=flashes,
            kills=kills,
            boss_in_band=boss_in_band(tank, engine),
        )
        engine.settle(tick, chips)
        if shot is None:
            for e in getattr(engine, "last_events", []):
                if e.name in holds:
                    holds[e.name] += 1
            continue
        shots += 1
        if not dry_run:
            detector.fire(shot)
        if shot.weapon:
            w = next(x for x in weapons if x.name == shot.weapon)
            w.ready_at = tick + w.cooldown
    return {"start": start, "end": detector.chips(), "shots": shots, "holds": holds, "cancelled": False}
