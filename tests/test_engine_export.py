"""Tests for the Golden Toad rules engine / agent export (engine/, agent/, run.py)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from agent.detector_sim import SimDetector
from agent.tick import run
from engine import prune
from engine.profiles import bet_for
from engine.rules_engine import DMG_CUT, Fish, Flash, RulesEngine, Session, Shot, Weapon
from engine.verdict_gate import load as load_verdict

REPO_ROOT = Path(__file__).resolve().parent.parent


def _session(chips=200, target=10000, max_ticks=4000):
    return Session(start_chips=chips, target_chips=target, max_ticks=max_ticks)


def test_run_py_selftest_cli_passes(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-B", str(REPO_ROOT / "run.py"), "--selftest"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "selftest ok:" in proc.stdout


def test_selftest_loop_produces_shots_and_live_sim_executes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dry = run(SimDetector(seed=7), "PROBE", ticks=800, dry_run=True)
    assert dry["shots"] > 0
    live = run(SimDetector(seed=11), "NUMERIC", ticks=400, dry_run=False)
    assert live["end"] >= 0


def test_payout_on_base_bet_never_on_inflated_weapon_cost():
    det = SimDetector(chips=1000, seed=3)
    target = det.tank[0]
    target.hp = 0.5
    odds = target.odds
    before = det.chips()
    cost = 80  # bet 10 x mult 8 x 1 target
    det.fire(
        Shot(
            target_id=target.fid,
            weapon="fullcatch",
            bet=10,
            ev=0.0,
            ratio=0.0,
            p_kill=1.0,
            mult=8.0,
            cost=cost,
            targets=1,
        )
    )
    expected = before - cost + 10 * odds
    assert det.chips_ == pytest.approx(expected)
    assert det.chips() == int(expected)


def _filler_tank(n, start_fid=100):
    out = []
    for i in range(n):
        f = Fish(start_fid + i, "min", 1.2, x=50 + i * 100, y=30)
        f.mu, f.sigma = 5.0, 0.3  # full HP relative to 1 bullet -> negative EV
        out.append(f)
    return out


def test_step_keeps_shot_bet_at_base_bet(tmp_path):
    f = Fish(1, "big", 15.0, 500, 300)
    f.mu, f.sigma = 5.5, 0.05  # one fullcatch bullet (6 dmg) kills; 6 base bullets (4.5 dmg) do not
    tank = [f] + _filler_tank(5)
    eng = RulesEngine(
        theta=0.15,
        log_path=str(tmp_path / "log.jsonl"),
        disabled_path=str(tmp_path / "dis.json"),
    )
    shot = eng.step(
        tick=0,
        tank=tank,
        weapons=[Weapon("fullcatch", 200, 8.0, 1)],
        chips=1000,
        bet=4,
        sess=_session(chips=1000),
        flashes=[],
        kills=5,
    )
    assert shot is not None
    assert shot.target_id == f.fid
    assert shot.weapon == "fullcatch"
    assert shot.bet == 4  # base bet preserved for payout, never 4 * 8
    assert shot.cost == 32  # 4 * 8.0 volley cost


def test_bet_neutrality_of_eval_ratio(tmp_path):
    eng = RulesEngine(log_path=str(tmp_path / "log.jsonl"), disabled_path=str(tmp_path / "dis.json"))
    f = Fish(1, "mid", 5.0)
    f.mu, f.sigma = 2.0, 0.25
    ratios = []
    for bet in (1, 2, 5):
        e, c, p = eng._eval(f, bet, chips=100_000, w=None)
        ratios.append(e / c)
    assert ratios[0] == pytest.approx(ratios[1], abs=1e-9)
    assert ratios[0] == pytest.approx(ratios[2], abs=1e-9)


def test_weapon_damage_per_chip_is_mult_neutral():
    # Section 3: cost per chip of damage is bet / DMG_CUT regardless of weapon mult.
    mults = [1.0, 1.2, 3.0, 4.0, 8.0]
    per_chip = [(m, (10 * m) / (DMG_CUT * m)) for m in mults]
    assert all(abs(c - (10 / DMG_CUT)) < 1e-12 for _, c in per_chip)


def test_session_gates_fail_closed(tmp_path):
    eng = RulesEngine(log_path=str(tmp_path / "log.jsonl"), disabled_path=str(tmp_path / "dis.json"))
    f = Fish(1, "min", 2.0)
    f.mu, f.sigma = 0.05, 0.03
    tank = [f] + _filler_tank(5)
    common = dict(tank=tank, weapons=[], bet=1, flashes=[], kills=10, boss_in_band=True)
    assert eng.step(tick=0, chips=0, sess=_session(200), **common) is None
    assert eng.step(tick=0, chips=300, sess=_session(200, target=300), **common) is None
    # stop_loss_frac=0.60 -> stop once drawdown reaches 60% of 200, i.e. at or below 80 chips
    assert eng.step(tick=0, chips=80, sess=_session(200), **common) is None
    assert eng.step(tick=5000, chips=200, sess=_session(200, max_ticks=4000), **common) is None


def test_first_tick_events_and_disabled_patterns(tmp_path):
    log = str(tmp_path / "log.jsonl")
    dis = str(tmp_path / "disabled.json")
    tank = _filler_tank(6)
    tank[0].x, tank[0].y = 100, 100

    eng = RulesEngine(log_path=log, disabled_path=dis)
    # tick 100 with 0 kills in window -> lull must appear on its FIRST tick
    ev = eng.score_patterns(100, tank, [], kills=0)
    assert any(e.name == "lull" and e.hard for e in ev)

    # Fresh engine with lull + overkill disabled must suppress them entirely.
    Path(dis).write_text(json.dumps({"disabled": ["lull", "overkill"]}), encoding="utf-8")
    eng2 = RulesEngine(log_path=log, disabled_path=dis)
    flashes = [Flash(100, s, tank[0].x + 5, tank[0].y + 5) for s in (1, 2, 3)]
    ev2 = eng2.score_patterns(100, tank, flashes, kills=0)
    assert not any(e.name in ("lull", "depletion") for e in ev2)
    assert not any(e.name.startswith("overkill") for e in ev2)


def test_overkill_excluded_on_first_tick(tmp_path):
    eng = RulesEngine(
        theta=0.0,
        log_path=str(tmp_path / "l.jsonl"),
        disabled_path=str(tmp_path / "d.json"),
    )
    f0 = Fish(10, "min", 2.0, x=200, y=200)
    f1 = Fish(11, "min", 2.0, x=600, y=400)
    for f in (f0, f1):
        f.mu, f.sigma = 0.2, 0.05
    fillers = _filler_tank(4, start_fid=200)
    for f in fillers:
        f.mu = 4.0  # clearly weaker candidates than f1
    tank = [f0, f1] + fillers
    flashes = [Flash(0, 1, 200, 200), Flash(0, 2, 205, 205), Flash(0, 3, 195, 200)]
    shot = eng.step(
        tick=0,
        tank=tank,
        weapons=[],
        chips=500,
        bet=2,
        sess=_session(500),
        flashes=flashes,
        kills=5,
    )
    assert shot is not None
    assert shot.target_id == 11  # f0 has 2+ shooters on tick 0 -> excluded immediately


def test_log_settle_and_prune_round_trip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "pattern-log.jsonl"
    eng = RulesEngine(log_path=str(log), disabled_path=str(tmp_path / "disabled.json"))
    tank = [Fish(1, "min", 2.0, x=100, y=100)]
    eng.score_patterns(150, tank, [], kills=0, chips=200)
    # OUTCOME_HORIZON = 40 -> settles at 190, not at literal tick 40.
    eng.settle(100, 999)
    out_file = tmp_path / "pattern-log-out.jsonl"
    assert not out_file.exists()
    eng.settle(190, 150)  # lost 50 chips after the pattern fired

    row = json.loads(out_file.read_text(encoding="utf-8").strip().splitlines()[0])
    assert row["name"] == "lull"
    assert row["delta"] == 150 - 200

    logged = json.loads(log.read_text(encoding="utf-8").strip().splitlines()[0])
    assert logged["t"] == 150

    prune.main([str(log), "1"])
    saved = json.loads((tmp_path / "disabled.json").read_text(encoding="utf-8"))
    assert "lull" in saved["disabled"]
    assert not (tmp_path / "disabled.json.tmp").exists()

    eng2 = RulesEngine(log_path=str(log), disabled_path=str(tmp_path / "disabled.json"))
    ev = eng2.score_patterns(200, tank, [], kills=0)
    assert not any(e.name == "lull" for e in ev)


def test_prune_handles_missing_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        prune.main(["nope.jsonl", "5"])

    (tmp_path / "only.jsonl").write_text(
        json.dumps({"t": 1, "name": "converge:3", "s": 0.5, "chips": 100}) + "\n",
        encoding="utf-8",
    )
    prune.main(["only.jsonl", "1"])  # missing -out.jsonl must not raise
    saved = json.loads((tmp_path / "disabled.json").read_text(encoding="utf-8"))
    assert saved["disabled"] == []


def test_verdict_gate_enforces_thresholds(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(SystemExit):
        load_verdict(str(missing))

    p = tmp_path / "platform-report.json"
    p.write_text(json.dumps({"verdict": "BOGUS", "confidence": 1.0}), encoding="utf-8")
    with pytest.raises(SystemExit):
        load_verdict(str(p), force=True)

    p.write_text(json.dumps({"verdict": "PROBE", "confidence": 0.66}), encoding="utf-8")
    with pytest.raises(SystemExit):
        load_verdict(str(p))
    v, _ = load_verdict(str(p), force=True)
    assert v == "PROBE"

    p.write_text(json.dumps({"verdict": "NONE", "confidence": 0.67}), encoding="utf-8")
    v, _ = load_verdict(str(p))
    assert v == "NONE"


def test_packaging_includes_golden_toad_rules():
    import tomllib

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    includes = pyproject["tool"]["setuptools"]["packages"]["find"]["include"]
    assert "engine*" in includes and "agent*" in includes

    for spec_name in ("joefish.spec", "run.spec"):
        src = (REPO_ROOT / "tools" / spec_name).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=spec_name)
        exe_calls = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "EXE"
        ]
        collect_calls = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "COLLECT"
        ]
        assert len(exe_calls) == 1
        assert len(collect_calls) == 0
        assert "onefile" not in {kw.arg for kw in exe_calls[0].keywords}
        assert "a.binaries" in src and "a.datas" in src

    main_spec = (REPO_ROOT / "tools" / "joefish.spec").read_text(encoding="utf-8")
    assert '"engine.rules_engine"' in main_spec and '"agent.tick"' in main_spec

    iss = (REPO_ROOT / "tools" / "JoeFish_2_0_Setup.iss").read_text(encoding="utf-8")
    assert "run.exe" in iss and "JoeFish.exe" in iss


def test_profiles_bet_ladder_unchanged():
    assert bet_for(49) == 1
    assert bet_for(50) == 1  # int(50*0.02)=1
    assert bet_for(150) == 6
    assert bet_for(1000) == 40
    assert bet_for(100000, cap=200) == 200
