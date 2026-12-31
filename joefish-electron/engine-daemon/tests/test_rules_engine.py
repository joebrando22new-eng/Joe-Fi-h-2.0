"""Pytest suite for the Section 3 rules primitives (run via npm run verify)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from engine.rules_engine import CLASSES, DMG_CUT, PRIORS, Fish, Flash, RulesEngine, Session, Weapon
from engine.rules_spec import BOSS_BUDGET_MULT


def _eng(tmp_path):
    return RulesEngine(log_path=str(tmp_path / "l.jsonl"), disabled_path=str(tmp_path / "d.json"))


def test_prior_formula():
    for cls, ((lo, hi), rtp) in CLASSES.items():
        mu, _ = PRIORS[cls]
        assert abs(mu - (lo + hi) / 2 * DMG_CUT / rtp) < 1e-12


def test_pkill_monotonic_and_bounds():
    f = Fish(1, "mid", 5.0, 0, 0)
    ps = [f.p_kill(b) for b in (0, 1, 2, 5, 10, 100)]
    assert ps == sorted(ps)
    assert all(0.0 <= p <= 1.0 for p in ps)


def test_volley_cost_bankers_rounding():
    assert RulesEngine._volley_cost(100, Weapon("w", 0, 2.5, 1), 1) == 250
    assert RulesEngine._volley_cost(3, Weapon("w", 0, 1.5, 1), 1) == 4  # round(4.5) == 4 (banker's)


def test_eval_bet_neutrality(tmp_path):
    eng = _eng(tmp_path)
    f = Fish(1, "mid", 5.0, 0, 0)
    f.mu, f.sigma = 2.0, 0.25
    ratios = []
    for b in (1, 2, 5):
        e, c, _p = eng._eval(f, b, chips=100000, w=None)
        ratios.append(e / c)
    assert abs(ratios[0] - ratios[1]) < 1e-9
    assert abs(ratios[0] - ratios[2]) < 1e-9


def test_session_stop_loss(tmp_path):
    eng = _eng(tmp_path)
    sess = Session(start_chips=200, target_chips=10000, max_ticks=4000, stop_loss_frac=0.6, started=0)
    assert eng.step(tick=1, tank=[Fish(2, "min", 2.0)], weapons=[], chips=80, bet=2, sess=sess) is None


def test_lull_requires_window(tmp_path):
    eng = _eng(tmp_path)
    tank = [Fish(i, "min", 1.85, 10 * i, 10) for i in range(6)]
    ev = eng.score_patterns(50, tank, [], 0, chips=10000)
    assert not any(e.name == "lull" for e in ev)
    ev = eng.score_patterns(100, tank, [], 0, chips=10000)
    assert any(e.name == "lull" for e in ev)


def test_ttl_held_logs_once(tmp_path):
    eng = _eng(tmp_path)
    tank = [Fish(i, "min", 1.85, 10 * i, 10) for i in range(3)]
    eng.score_patterns(1, tank, [], 5, chips=10000)
    eng.score_patterns(2, tank, [], 5, chips=10000)
    lines = (tmp_path / "l.jsonl").read_text(encoding="utf-8").strip().splitlines()
    dep = [l for l in lines if "depletion" in l]
    assert len(dep) == 1


def test_boss_budget_constant_shared(tmp_path):
    assert BOSS_BUDGET_MULT == 3.0
    from agent.tick import boss_in_band

    eng = _eng(tmp_path)
    f = Fish(1, "toad", 300, 0, 0)
    f.mu, f.sigma = 0.0, 1.0
    assert boss_in_band([f], eng) is True
    f.mu = 10000.0
    assert boss_in_band([f], eng) is False


def test_seat_count_converge_threshold(tmp_path):
    eng = _eng(tmp_path)
    boss = Fish(1, "dragon", 175, 100, 100)
    flashes = [Flash(1, 1, 100, 100), Flash(1, 2, 105, 100)]
    ev_default = eng.score_patterns(1, [boss], flashes, 5, chips=10000)
    assert not any(e.name.startswith("converge") for e in ev_default)
    ev3 = eng.score_patterns(2, [boss], flashes, 5, chips=10000, converge_seats=2)
    assert any(e.name.startswith("converge") for e in ev3)
