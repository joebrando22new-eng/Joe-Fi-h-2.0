"""Issue 10 tests: stake ladder selection and minimum stake arming guard."""
from pathlib import Path
import yaml

from budget import Budget

ROOT = Path(__file__).resolve().parent.parent


def test_20_budget_on_ladder_010_020_stakes_020_at_1_pct_and_never_zero():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["goal"]["fraction"] = 0.01  # 1% of $20 = 0.20
    prof = {"stake_ladder": [0.10, 0.20]}

    b = Budget(cfg, 20.0, prof)
    ok, reason = b.can_arm(20.0)
    assert ok is True and reason == "ok"
    assert b.wager() == 0.20

    # Even when raw wager drops below ladder[0] (0.1% of $20 = 0.02), stake is clamped to 0.10, never 0
    assert b.wager(0.02) == 0.10
    assert b.wager(0.0) == 0.10


def test_below_minimum_stake_refuses_to_arm():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    prof = {"stake_ladder": [0.10, 0.20]}
    b = Budget(cfg, 0.05, prof)
    ok, reason = b.can_arm(0.05)
    assert ok is False
    assert reason == "below minimum stake"

    ok_none, reason_none = b.can_arm(None)
    b_none = Budget(cfg, 0.0, prof)
    assert b_none.can_arm() == (False, "below minimum stake")
    assert (ok_none, reason_none) == (False, "below minimum stake")
