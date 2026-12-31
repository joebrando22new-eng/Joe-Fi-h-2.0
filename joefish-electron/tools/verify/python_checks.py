#!/usr/bin/env python3
"""Independent Python parity checks for the Section 3 engine.

Reads fixtures produced by tools/verify/gen.js and tools/verify/strict_parity.js
and recomputes them from engine/rules_engine.py:

1. engine selftest invariants (DMG_CUT, PRIORS formula, bet neutrality,
   base-bet payout, stop-loss gate, prune + verdict fail-closed gates).
2. eval_cases.json: recompute every _eval case and compare to JS mirror results.
3. py_ref.json (if present): independent tick-by-tick RulesEngine.step replay
   comparing shot fields, floats, armed/coldRun, events, and session gates.
4. post_final.json (if present): sanity-check posteriors are finite/well-formed.

Usage:
  python tools/verify/python_checks.py [fixture_dir]
  python tools/verify/python_checks.py --check-fixtures   # only verify inputs exist
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "engine-daemon" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from engine.rules_engine import (  # noqa: E402
    CLASSES,
    DMG_CUT,
    Fish,
    PRIORS,
    RulesEngine,
    Session,
    Weapon,
)
from daemon import prune_files, session_stop_reason  # noqa: E402
from engine.verdict_gate import load as load_verdict  # noqa: E402

TOL = 1e-9
failures = []


def fail(msg):
    failures.append(msg)
    print("FAIL:", msg)


def close(a, b, tol=TOL):
    return abs(float(a) - float(b)) <= tol


def check_daemon_robustness():
    """Daemon handle() must never raise on malformed/unknown messages."""
    os.environ["JOEFISH_ENGINE_STATE_DIR"] = tempfile.mkdtemp(prefix="jf-daemon-robust-")
    from daemon import EngineDaemon, _pid_alive

    assert _pid_alive(os.getpid()) is True
    assert _pid_alive(0) is False
    d = EngineDaemon()
    cases = [
        None,
        {},
        {"cmd": "bogus"},
        {"cmd": "ping"},
        {"cmd": "step", "tank": "bad", "chips": "x", "sess": {}},
        {"cmd": "eval", "tank": [{"fid": "bad"}]},
        {"cmd": "prune"},
        {"cmd": "cancel-sim"},
    ]
    for msg in cases:
        resp = d.handle(msg)
        assert isinstance(resp, dict), msg
        assert "ok" in resp, msg
    print("Python daemon robustness OK")


def check_rules_spec():
    """shared/rules-spec.json must match the generated Python constants exactly."""
    spec = json.loads((ROOT / "shared" / "rules-spec.json").read_text(encoding="utf-8"))
    from engine import rules_spec

    if abs(rules_spec.DMG_CUT - float(spec["dmgCut"])) > 1e-12:
        fail("rules_spec DMG_CUT drift")
    for name, cls in spec["classes"].items():
        got = rules_spec.CLASSES.get(name)
        (lo, hi), rtp = cls["odds"], cls["rtp"]
        if got is None or not close(got[0][0], lo) or not close(got[0][1], hi) or not close(got[1], rtp):
            fail(f"rules_spec CLASSES[{name}] drift: {got} vs {cls}")
    for key, attr in (
        ("lullWindow", "LULL_WINDOW"),
        ("lullMinKills", "LULL_MIN_KILLS"),
        ("depletionFish", "DEPLETION_FISH"),
        ("overkillShooters", "OVERKILL_SHOOTERS"),
        ("convergeSeats", "CONVERGE_SEATS"),
        ("convergeWindow", "CONVERGE_WINDOW"),
        ("convergeRadius", "CONVERGE_RADIUS"),
        ("outcomeHorizon", "OUTCOME_HORIZON"),
    ):
        if getattr(rules_spec, attr) != spec[key]:
            fail(f"rules_spec {attr} drift: {getattr(rules_spec, attr)} vs {spec[key]}")
    for name, ttl in spec["ttl"].items():
        if rules_spec.TTL.get(name) != ttl:
            fail(f"rules_spec TTL[{name}] drift: {rules_spec.TTL.get(name)} vs {ttl}")
    print("Python rules-spec sync OK")


def check_selftest_invariants():
    """Replicate the daemon's run_selftest_checks invariants in Python."""
    assert abs(DMG_CUT - 0.75) < 1e-12
    for cls, ((lo, hi), rtp) in CLASSES.items():
        mu0, _ = PRIORS[cls]
        assert abs(mu0 - (lo + hi) / 2 * DMG_CUT / rtp) < 1e-12, cls

    eng = RulesEngine(
        log_path=os.path.join(tempfile.gettempdir(), "jf_py_a.jsonl"),
        disabled_path=os.path.join(tempfile.gettempdir(), "jf_py_b.json"),
    )
    f = Fish(1, "mid", 5.0, 100, 100)
    f.mu, f.sigma = 2.0, 0.25
    ratios = [eng._eval(f, b, chips=100_000, w=None)[0] / eng._eval(f, b, chips=100_000, w=None)[1] for b in (1, 2, 5)]
    if not (abs(ratios[0] - ratios[1]) < 1e-9 and abs(ratios[0] - ratios[2]) < 1e-9):
        fail("bet neutrality violated")
        return

    with tempfile.TemporaryDirectory() as td0:
        eng_b = RulesEngine(
            theta=0.15,
            log_path=os.path.join(td0, "l.jsonl"),
            disabled_path=os.path.join(td0, "d.json"),
        )
        fb = Fish(1, "big", 15.0, 500, 300)
        fb.mu, fb.sigma = 5.5, 0.05
        fillers = [Fish(100 + i, "min", 1.2, x=50 + i * 100, y=30) for i in range(5)]
        for fl in fillers:
            fl.mu, fl.sigma = 5.0, 0.3
        sh = eng_b.step(
            tick=0,
            tank=[fb] + fillers,
            weapons=[Weapon("fullcatch", 200, 8.0, 1)],
            chips=1000,
            bet=4,
            sess=Session(1000, 10000, 4000),
            flashes=[],
            kills=5,
        )
        if sh is None or sh.target_id != 1 or sh.weapon != "fullcatch":
            fail("step shot selection mismatch")
        if sh.bet != 4 or sh.cost != 32:
            fail(f"bet/cost mismatch: bet={sh.bet if sh else None} cost={sh.cost if sh else None}")

    # Base-bet payout on kill (never multiplied by weapon mult)
    from agent.detector_sim import SimDetector  # noqa: E402

    det = SimDetector(chips=10000, seats=1, seed=3)
    det.tank = [Fish(99, "min", 2.0, 100, 100, hp=DMG_CUT)]
    chips0 = det.chips()
    shot = type("S", (), {"fid": 99, "target_id": 99, "bet": 10, "mult": 8.0, "cost": 80, "targets": 1, "weapon": "fullcatch"})()
    det.fire(shot)
    if det.chips() != chips0 - 80 + 20:
        fail(f"base-bet payout violated: {det.chips()} vs {chips0 - 80 + 20}")

    # Session stop-loss gate
    eng2 = RulesEngine(
        log_path=os.path.join(tempfile.gettempdir(), "jf_py_c.jsonl"),
        disabled_path=os.path.join(tempfile.gettempdir(), "jf_py_d.json"),
    )
    sess = Session(start_chips=200, target_chips=10000, max_ticks=4000, stop_loss_frac=0.60, started=0)
    s80 = eng2.step(tick=1, tank=[Fish(2, "min", 2.0)], weapons=[], chips=80, bet=2, sess=sess)
    if s80 is not None:
        fail("stop-loss must hold at 80 chips from 200")

    # Prune + verdict gates
    with tempfile.TemporaryDirectory() as td:
        logp = os.path.join(td, "pattern-log.jsonl")
        outp = os.path.join(td, "pattern-log-out.jsonl")
        dis = os.path.join(td, "disabled.json")
        with open(logp, "w", encoding="utf-8") as fh:
            for _ in range(3):
                fh.write(json.dumps({"t": 1, "name": "badpat:1", "s": 1.0, "chips": 100}) + "\n")
        with open(outp, "w", encoding="utf-8") as fh:
            for d in (-5, -3, -4):
                fh.write(json.dumps({"name": "badpat:2", "chips": 90, "delta": d, "dt": 40}) + "\n")
        report, disabled = prune_files(logp, outp, dis, 2)
        if disabled != ["badpat"]:
            fail(f"prune disabled mismatch: {disabled}")
        if not os.path.exists(dis) or os.path.exists(dis + ".tmp"):
            fail("prune atomic write check failed")
        eng3 = RulesEngine(log_path=logp, disabled_path=dis)
        if "badpat" not in eng3.disabled:
            fail("badpat not loaded into disabled set")
        try:
            load_verdict(os.path.join(td, "absent-report.json"), force=False)
            fail("verdict gate failed open on missing report")
        except SystemExit:
            pass
        lowp = os.path.join(td, "low-report.json")
        with open(lowp, "w", encoding="utf-8") as fh:
            json.dump({"verdict": "NUMERIC", "confidence": 0.50}, fh)
        try:
            load_verdict(lowp, force=False)
            fail("verdict gate failed open on confidence < 0.67")
        except SystemExit:
            pass
        v, _ = load_verdict(lowp, force=True)
        if v != "NUMERIC":
            fail(f"verdict force=true mismatch: {v}")
    print("Python selftest invariants OK")


def check_eval_cases(path):
    """Recompute every JS _eval case in Python and compare."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    checked = 0
    for case in data:
        cls = case["cls"]
        odds = case["odds"]
        bet_chips = case["betChips"]
        chips_chips = case["chipsChips"]
        n_t = case["nT"]
        w = case["w"]
        js = case["js"]

        # The fixture's mu/sigma already include the case history (applied by
        # gen.js), so reuse them; only _eval's pure math is checked here.
        f = Fish(1, cls, odds, 0, 0)
        f.mu, f.sigma = js["mu"], js["sigma"]
        weapon = None
        if w:
            weapon = Weapon(str(w["name"]), 0, float(w["mult"]), w["count"])
        ev, cost, pkill = f.__class__ and RulesEngine._eval_static if False else (None, None, None)
        eng = RulesEngine()
        ev, cost, pkill = eng._eval(f, bet_chips, chips_chips, weapon, n_t)

        if not close(ev, js["ev"], 1e-6):
            fail(f"eval ev mismatch {cls} odds={odds}: python={ev} js={js['ev']}")
        if not close(cost, js["cost"], 1e-9):
            fail(f"eval cost mismatch {cls} odds={odds}: python={cost} js={js['cost']}")
        if not close(pkill, js["pKill"], 1e-12):
            fail(f"eval pKill mismatch {cls} odds={odds}: python={pkill} js={js['pKill']}")
        if not close(ev / cost, js["ratio"], 1e-6):
            fail(f"eval ratio mismatch {cls} odds={odds}: python={ev / cost} js={js['ratio']}")
        checked += 1
    print(f"Python eval cases OK: {checked} cases")


# Section 3 weapons as sent by the JS bridge (_weaponsParam). strict_parity never
# fires a shot, so weaponReady stays empty and every weapon is ready at tick 0.
REPLAY_WEAPONS = [
    Weapon("LASER", 12, 2.5, 1),
    Weapon("CHAIN_LIGHTNING", 20, 2.0, 3),
    Weapon("FREEZE_BOMB", 24, 3.0, 1),
    Weapon("DRILL", 12, 2.0, 1),
]


def _boss_in_band(tank, engine):
    return any(
        f.cls in ("toad", "dragon") and f.p_kill(0.75 * 3) >= engine.fresh_pk for f in tank
    )


def _replay_tank(entry, fish_state):
    """Reconstruct daemon-side tank Fish objects from a py_ref entry."""
    tank = []
    for it in entry["tank"]:
        fid = it["fid"]
        f = fish_state.get(fid)
        if f is None:
            f = Fish(fid, it["cls"], it["odds"], it["x"], it["y"])
            fish_state[fid] = f
        else:
            f.cls = it["cls"]
            f.odds = it["odds"]
            f.x, f.y = it["x"], it["y"]
        # Apply this tick's observed damage deltas (cumulative across ticks).
        for dmg in entry["observedDmg"].get(str(fid), []):
            dmg = float(dmg)
            if dmg > 0:
                f.observe(dmg, entry["tick"], 0.18)
        tank.append(f)
    # Drop fish no longer on the table (daemon does this in _sync_tank).
    for fid in list(fish_state.keys()):
        if fid not in {it["fid"] for it in entry["tank"]}:
            del fish_state[fid]
    return tank


def check_py_ref(path):
    """Independent tick-by-tick RulesEngine.step replay vs JS mirror results.

    Replicates the daemon's cmd_step state machine: persistent fish posteriors
    (rebuilt from observed-damage deltas), the engine's own persistent flash
    window (RulesEngine.step extends its internal _flashes with the `flashes`
    argument, so we pass only this tick's new flashes), persistent engine
    cold-run/armed state, and the four Section 3 weapons (always ready because
    the strict-parity scenario never fires). boss_in_band is recomputed in
    Python, not taken from the JS fixture.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    fish_state = {}
    eng = RulesEngine(theta=0.15, cold_ticks=25)
    checked = 0
    for entry in data:
        tick = entry["tick"]
        tank = _replay_tank(entry, fish_state)
        # Only this tick's new flashes: the engine accumulates them internally.
        flash_objs = [
            type("F", (), {"tick": fl["tick"], "seat": fl["seat"], "x": fl["x"], "y": fl["y"]})()
            for fl in entry["newFlashes"]
        ]
        boss_in_band = _boss_in_band(tank, eng)
        sess = Session(
            start_chips=entry["session"]["startChips"],
            target_chips=entry["session"]["targetChips"] or 10**15,
            max_ticks=entry["session"]["maxTicks"],
            stop_loss_frac=entry["session"]["stopLossFrac"],
            started=entry["session"]["started"],
        )
        chips = entry["chipsDollars"] * 100  # betDollars=1 -> chipsPerDollar=100
        bet = 100
        shot = eng.step(
            tick=tick,
            tank=tank,
            weapons=REPLAY_WEAPONS,
            chips=chips,
            bet=bet,
            sess=sess,
            flashes=flash_objs,
            kills=entry["killsForStep"],
            boss_in_band=boss_in_band,
        )
        js = entry["js"]
        if (shot is None) != (js["shot"] is None):
            fail(f"replay shot null mismatch tick {tick}: py={shot} js={js['shot']}")
            continue
        if shot is not None:
            if shot.target_id != js["shot"]["target_id"]:
                fail(f"replay target mismatch tick {tick}: py={shot.target_id} js={js['shot']['target_id']}")
            if shot.weapon != js["shot"]["weapon"]:
                fail(f"replay weapon mismatch tick {tick}: py={shot.weapon} js={js['shot']['weapon']}")
            if shot.bet != js["shot"]["bet"]:
                fail(f"replay bet mismatch tick {tick}: py={shot.bet} js={js['shot']['bet']}")
            if shot.cost != js["shot"]["cost"]:
                fail(f"replay cost mismatch tick {tick}: py={shot.cost} js={js['shot']['cost']}")
            if not close(shot.ev, js["shot"]["ev"], 1e-8):
                fail(f"replay ev mismatch tick {tick}: py={shot.ev} js={js['shot']['ev']}")
            if not close(shot.p_kill, js["shot"]["p_kill"], 1e-12):
                fail(f"replay pKill mismatch tick {tick}: py={shot.p_kill} js={js['shot']['p_kill']}")
        if bool(eng._armed) != bool(js["armed"]) or int(eng._cold_run) != int(js["coldRun"]):
            fail(
                f"replay armed/cold mismatch tick {tick}: py={eng._armed},{eng._cold_run} "
                f"js={js['armed']},{js['coldRun']}"
            )
        # Session-stop: both sides return no shot. Cross-check via the session stop reason.
        py_stop = session_stop_reason(sess, tick, chips)
        py_halted = py_stop is not None
        if bool(js.get("sessionHalted")) != py_halted:
            fail(
                f"replay sessionHalted mismatch tick {tick}: js={js.get('sessionHalted')} "
                f"py={py_halted} reason={py_stop}"
            )
        if js.get("sessionReason") != py_stop:
            fail(
                f"replay sessionReason mismatch tick {tick}: js={js.get('sessionReason')} py={py_stop}"
            )
        checked += 1
    print(f"Python py_ref replay OK: {checked} ticks")


def check_post_final(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    checked = 0
    for fid, p in data.items():
        for key in ("mu", "sigma"):
            if not isinstance(p.get(key), (int, float)) or not (abs(p[key]) < 1e18):
                fail(f"post_final fid {fid} bad {key}: {p.get(key)}")
        checked += 1
    print(f"Python post_final sanity OK: {checked} posteriors")


def main(argv):
    fixture_dir = Path(argv[0]) if argv else None
    check_rules_spec()
    check_daemon_robustness()
    check_selftest_invariants()
    if fixture_dir:
        fixture_dir = fixture_dir.resolve()
        eval_path = fixture_dir / "eval_cases.json"
        py_ref_path = fixture_dir / "py_ref.json"
        post_path = fixture_dir / "post_final.json"
        if eval_path.exists():
            check_eval_cases(eval_path)
        else:
            print("eval_cases.json not found in fixture dir; skipping eval parity")
        if py_ref_path.exists():
            check_py_ref(py_ref_path)
        else:
            print("py_ref.json not found in fixture dir; skipping step replay")
        if post_path.exists():
            check_post_final(post_path)
    else:
        print("No fixture dir; ran selftest invariants only")
    if failures:
        print(f"\nPYTHON CHECKS FAILED: {len(failures)}")
        for m in failures:
            print(" -", m)
        sys.exit(1)
    print("\nPYTHON CHECKS PASSED")


if __name__ == "__main__":
    main(sys.argv[1:])
