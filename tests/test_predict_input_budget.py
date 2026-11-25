"""Unit tests for predict/ballistics.py, input/emit.py, and budget/policy.py."""

from __future__ import annotations

import math
import sys

import pytest

from budget.policy import BudgetDecision, BudgetPolicyEngine
from harness.types import TargetState
from input.emit import click_screen
from predict.ballistics import BallisticsSolver, InterceptPoint, RollingRttEstimator


def test_rolling_rtt_estimator_median_and_clamping() -> None:
    est = RollingRttEstimator(window=5, default_rtt_ms=65.0)
    assert est.estimate_ms == 65.0
    assert est.sample_count == 0

    # Clamp floor 5.0 ms and ceiling 500.0 ms
    assert est.observe(10.0, 10.001) == 5.0  # 1ms -> clamped to 5.0ms
    assert est.observe(10.0, 10.900) == pytest.approx(252.5)  # [5, 500] -> median 252.5
    assert est.observe(10.0, 10.080) == pytest.approx(80.0)  # [5, 500, 80] -> median 80.0

    # Backwards timestamp ignored
    prev_count = est.sample_count
    assert est.observe(10.5, 10.4) == pytest.approx(80.0)
    assert est.sample_count == prev_count

    # Window eviction (window=5)
    for ms in (40.0, 42.0, 44.0, 46.0, 48.0):
        est.observe(0.0, ms / 1000.0)
    assert est.sample_count == 5
    assert est.estimate_ms == pytest.approx(44.0)


def test_ballistics_solver_direct_intercept_physics() -> None:
    solver = BallisticsSolver(projectile_speed_px_s=1000.0, max_bounces=1, lead_bias_ms=0.0)
    origin_x, origin_y = 500.0, 600.0
    target = TargetState(target_id=1, x=500.0, y=200.0, vx=200.0, vy=0.0)

    aim = solver.solve_intercept(origin_x, origin_y, target, rtt_ms=50.0)
    assert isinstance(aim, InterceptPoint)
    assert aim.x > target.x
    assert aim.y == pytest.approx(200.0)

    # Verify exact kinematic intercept equation: distance(O, I) == speed * flight_time
    latency_s = 0.050
    flight_s = (aim.x - target.x) / target.vx - latency_s
    dist = math.hypot(aim.x - origin_x, aim.y - origin_y)
    assert dist == pytest.approx(solver.projectile_speed_px_s * flight_s, rel=1e-5)


def test_ballistics_solver_single_bounce_reflection_edges() -> None:
    solver = BallisticsSolver(projectile_speed_px_s=1200.0, max_bounces=1, lead_bias_ms=0.0)
    bounds = (100.0, 50.0, 1100.0, 650.0)
    origin_x, origin_y = 600.0, 620.0

    # Closest to LEFT wall (x=100)
    left_target = TargetState(target_id=1, x=180.0, y=350.0, vx=0.0, vy=0.0)
    left_hit = solver.solve_intercept(
        origin_x, origin_y, left_target, rtt_ms=0.0, bounds=bounds, prefer_ricochet=True
    )
    assert left_hit.x == pytest.approx(bounds[0])
    assert bounds[1] <= left_hit.y <= bounds[3]
    # Verify exact specular law of reflection on left wall
    slope_in = (left_hit.y - origin_y) / abs(left_hit.x - origin_x)
    slope_out = (left_target.y - left_hit.y) / abs(left_target.x - left_hit.x)
    assert slope_in == pytest.approx(slope_out, rel=1e-6)

    # Closest to RIGHT wall (x=1100)
    right_target = TargetState(target_id=2, x=1020.0, y=350.0, vx=0.0, vy=0.0)
    right_hit = solver.solve_intercept(
        origin_x, origin_y, right_target, rtt_ms=0.0, bounds=bounds, prefer_ricochet=True
    )
    assert right_hit.x == pytest.approx(bounds[2])
    assert bounds[1] <= right_hit.y <= bounds[3]
    slope_in_r = (right_hit.y - origin_y) / abs(right_hit.x - origin_x)
    slope_out_r = (right_target.y - right_hit.y) / abs(right_target.x - right_hit.x)
    assert slope_in_r == pytest.approx(slope_out_r, rel=1e-6)

    # Closest to TOP wall (y=50)
    top_target = TargetState(target_id=3, x=550.0, y=100.0, vx=0.0, vy=0.0)
    top_hit = solver.solve_intercept(
        origin_x, origin_y, top_target, rtt_ms=0.0, bounds=bounds, prefer_ricochet=True
    )
    assert top_hit.y == pytest.approx(bounds[1])
    assert bounds[0] <= top_hit.x <= bounds[2]
    slope_in_t = (top_hit.x - origin_x) / abs(top_hit.y - origin_y)
    slope_out_t = (top_target.x - top_hit.x) / abs(top_target.y - top_hit.y)
    assert slope_in_t == pytest.approx(slope_out_t, rel=1e-6)

    # max_bounces=0 disables ricochet
    no_bounce = BallisticsSolver(max_bounces=0)
    direct = no_bounce.solve_intercept(
        origin_x, origin_y, left_target, rtt_ms=0.0, bounds=bounds, prefer_ricochet=True
    )
    assert direct == InterceptPoint(180.0, 350.0)


def test_click_screen_non_windows_and_invalid_coords() -> None:
    if sys.platform != "win32":
        assert click_screen(500, 400) is False
    assert click_screen(float("nan"), 100) is False
    assert click_screen(100, float("inf")) is False
    assert click_screen(True, 100) is False  # type: ignore[arg-type]


def test_budget_policy_engine_halts_and_cusum_clamping() -> None:
    engine = BudgetPolicyEngine(
        anchor_balance=1000.0,
        base_bet=20.0,
        target_profit=1000.0,
        max_drawdown_percent=20.0,
        allowed_bets=(5.0, 10.0, 15.0, 20.0, 25.0, 50.0, 100.0),
    )
    assert engine.anchor_balance == 1000.0
    assert engine.peak_balance == 1000.0

    # CUSUM multiplier clamping [0.5, 1.5] + discrete turret bet snapping
    d_low = engine.evaluate(1000.0, cusum_multiplier=0.1)  # clamped 0.5 -> desired 10.0 -> 10.0
    assert d_low == BudgetDecision(allow_fire=True, stake=10.0, reason="OK")

    d_high = engine.evaluate(1500.0, cusum_multiplier=4.0)  # clamped 1.5 -> desired 30.0 -> 25.0
    assert d_high == BudgetDecision(allow_fire=True, stake=25.0, reason="OK")
    assert engine.anchor_balance == 1000.0
    assert engine.peak_balance == 1500.0

    # Peak drawdown breach relative to peak_balance (1500 -> 1200 is 20% drop, even though > anchor 1000!)
    d_dd = engine.evaluate(1200.0, cusum_multiplier=1.0)
    assert d_dd == BudgetDecision(allow_fire=False, stake=0.0, reason="MAX_DRAWDOWN_BREACHED")

    # Target profit reached relative to anchor_balance (1000 + 1000 = 2000)
    d_tp = engine.evaluate(2000.0, cusum_multiplier=1.0)
    assert d_tp == BudgetDecision(allow_fire=False, stake=0.0, reason="TARGET_PROFIT_REACHED")

    # Insufficient balance when max_drawdown_percent=100.0 and balance < minimum turret step (5.0)
    low_bal_engine = BudgetPolicyEngine(
        anchor_balance=50.0,
        base_bet=5.0,
        target_profit=1000.0,
        max_drawdown_percent=100.0,
    )
    d_insuff = low_bal_engine.evaluate(4.0, cusum_multiplier=1.0)
    assert d_insuff == BudgetDecision(allow_fire=False, stake=0.0, reason="INSUFFICIENT_BALANCE")
