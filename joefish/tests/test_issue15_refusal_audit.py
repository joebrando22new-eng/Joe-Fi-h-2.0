"""Issue 15 tests: audit all gate/fire-path refusal sites for zero bare returns and plain-words reasons."""
import ast
from pathlib import Path
import re

import numpy as np

from aim import Aimer
from budget import Budget
from ceiling import Ceiling
from contend import Contention
from detect import Track
from duty import Duty
from engine import Engine
from exam import Exam
from habits import HabitBook
from learn import Model
from ledger import Ledger
from observe import Observer
from readverify import Read, Verifier

ROOT = Path(__file__).resolve().parent.parent
GATE_FILES = [
    "readverify.py",
    "duty.py",
    "ceiling.py",
    "budget.py",
    "exam.py",
    "aim.py",
]


def test_zero_bare_returns_on_gate_path():
    bare_re = re.compile(r"^\s*return\s+(False|None)\s*$")
    violations = []
    for name in GATE_FILES:
        p = ROOT / "src" / name
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if bare_re.match(line):
                violations.append(f"{name}:{lineno}: {line.strip()}")

    # Also verify Engine.evaluate_fire_gates via AST
    eng_src = (ROOT / "src" / "engine.py").read_text(encoding="utf-8")
    tree = ast.parse(eng_src)
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "evaluate_fire_gates"
    )
    for node in ast.walk(fn):
        if isinstance(node, ast.Return):
            if isinstance(node.value, ast.Constant) and node.value.value in (False, None):
                violations.append(f"engine.py:{node.lineno}: bare return {node.value.value}")

    assert violations == []


def test_every_refusal_site_produces_nonempty_reason(tmp_path):
    v = Verifier([0.10, 0.20])
    r = v.read(np.zeros((20, 20, 3), np.uint8), [], 10.0, None, 0.10)
    assert r.confirmed is False and isinstance(r.reason, str) and r.reason.strip()

    assert Duty(1.0, 100.0, 5).allow(1.0, 0.2) == (False, "ev 0.20")
    assert Ceiling(100, slots=1).can_redeem(200, 1.0)[1].strip()
    assert Budget({"budget": {"max_level": 2}}, 0.0, {"stake_ladder": [0.10]}).can_arm(0.05) == (
        False,
        "below minimum stake",
    )

    ex = Exam()
    assert ex.can_fire(1.0, 1500.0) == (False, "exam idle")
    ex.set_anchor(100.0, 0.10)
    assert ex.can_fire(1.0, 1500.0) == (False, "exam anchored awaiting delta")

    # Engine gate refusal check
    eng = Engine(base_dir=tmp_path)
    eng.observer = Observer((168, 575), 1366, 625)
    eng.exam = ex
    eng.ceiling = Ceiling(500, 1, 500)
    eng.contention = Contention()
    eng.duty = Duty(0.8, 90, 8)
    model = Model(str(tmp_path / "m"))
    book = HabitBook(str(tmp_path / "h.json"))
    vals = {"mid": (20.0, 4, "exact")}
    cfg = {
        "bullet_speed_px_s": 2200,
        "hysteresis": 0.18,
        "freshness_ms": 1500,
        "latency_budget_ms": 150,
        "burst_ms": 250,
        "budget": {"max_level": 4, "refill_shots": 30},
        "goal": {"fraction": 0.01},
    }
    budget = Budget(cfg, 20.0, {"stake_ladder": [0.10, 0.20]})
    aimer = Aimer(cfg, vals, model, eng.observer, budget.wager, (168, 575), 1366, 625, book, [20, 60])
    led = Ledger("dragonfury.club", 0.95, vals, 1, path=str(tmp_path / "ret.jsonl"))

    ok, stage, reason, _ = eng.evaluate_fire_gates(
        [Track(1, "mid", (300, 200, 360, 240), last_seen=1.0)],
        {"allow": ["mid"], "priority": {}},
        1.0,
        cfg,
        {"min_seats": 5, "status": "live"},
        budget,
        aimer,
        led,
        20.0,
    )
    assert ok is False and stage == "occupancy" and reason == "seats 1/5"
