"""Issue 7 tests: remove contested() from aim.py/observe.py and enforce lifetime_ms gate."""
from pathlib import Path
from contend import Contention
from detect import Track
from observe import Observer

ROOT = Path(__file__).resolve().parent.parent


def test_contested_removed_from_aim_and_observe():
    aim_src = (ROOT / "src" / "aim.py").read_text(encoding="utf-8")
    assert "contested" not in aim_src
    assert "contest_tol" not in aim_src
    obs = Observer((168, 575), 1366, 625)
    assert not hasattr(obs, "contested")


def test_contention_lifetime_gate_refuses_3s_target_with_400ms_budget():
    c = Contention()
    # Hits 1.5s apart -> rate = 2 / 1.5 = 1.333 hits/s; fill=0.0 -> ~750ms
    # Hits 3.0s apart -> rate = 2 / 3.0 = 0.667 hits/s; fill=0.0 -> 1500ms; 6s -> 3000ms
    t = Track(1, "gold", (300, 200, 380, 260), fill=0.0)
    c.note(1, 0.0)
    c.note(1, 6.0)
    lt_ms = c.lifetime_ms(t, 6.0)
    assert lt_ms == 3000.0
    budget_ms = 150 + 250  # 400ms
    assert lt_ms > budget_ms

    # Rapidly damaged target (fill=0.8, 2 hits in 0.5s -> 0.2 / 4 * 1000 = 50ms <= 400ms)
    t_fast = Track(2, "gold", (300, 200, 380, 260), fill=0.8)
    c.note(2, 10.0)
    c.note(2, 10.5)
    assert c.lifetime_ms(t_fast, 10.5) <= budget_ms
