"""Fail-closed bankroll, profit-target, peak-drawdown, and discrete turret-bet policy engine."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


MIN_CUSUM_MULTIPLIER: float = 0.5
MAX_CUSUM_MULTIPLIER: float = 1.5
DEFAULT_ALLOWED_BETS: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 25.0, 50.0, 100.0)


def _validate_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def snap_to_turret_bet(
    desired: float,
    allowed_bets: Sequence[float],
    balance: float,
) -> float:
    """Snap a desired stake to the closest affordable discrete turret step in ``allowed_bets``.

    Returns ``0.0`` when no allowed turret step is affordable given ``balance``.
    """
    desired_val = _validate_finite("desired", desired)
    bal_val = _validate_finite("balance", balance)
    if bal_val <= 0.0:
        return 0.0

    steps = sorted(
        {
            float(b)
            for b in allowed_bets
            if not isinstance(b, bool)
            and isinstance(b, (int, float))
            and math.isfinite(float(b))
            and float(b) > 0.0
        }
    )
    if not steps:
        return 0.0

    affordable = [step for step in steps if step <= bal_val + 1e-9]
    if not affordable:
        return 0.0

    return min(affordable, key=lambda step: (abs(step - desired_val), step))


@dataclass(frozen=True)
class BudgetDecision:
    """Result of evaluating bankroll and session risk constraints before firing."""

    allow_fire: bool
    stake: float
    reason: str


class BudgetPolicyEngine:
    """Tracks anchor vs peak balance, enforces risk halts, and snaps stakes to real turret steps.

    Accepts ``cusum_multiplier`` as a plain float clamped to ``[0.5, 1.5]`` so the
    ``budget`` package stays completely decoupled from ``policy``.
    """

    def __init__(
        self,
        anchor_balance: float,
        base_bet: float,
        target_profit: float = 1000.0,
        max_drawdown_percent: float = 100.0,
        allowed_bets: Sequence[float] | None = None,
    ) -> None:
        anchor = _validate_finite("anchor_balance", anchor_balance)
        bet = _validate_finite("base_bet", base_bet)
        profit = _validate_finite("target_profit", target_profit)
        max_dd = _validate_finite("max_drawdown_percent", max_drawdown_percent)

        if anchor < 0.0:
            raise ValueError(f"anchor_balance must be >= 0, got {anchor}")
        if bet <= 0.0:
            raise ValueError(f"base_bet must be > 0, got {bet}")
        if profit <= 0.0:
            raise ValueError(f"target_profit must be > 0, got {profit}")
        if max_dd <= 0.0 or max_dd > 100.0:
            raise ValueError(f"max_drawdown_percent must be in (0, 100], got {max_dd}")

        raw_steps = DEFAULT_ALLOWED_BETS if allowed_bets is None else allowed_bets
        cleaned_steps = tuple(
            sorted(
                {
                    float(b)
                    for b in raw_steps
                    if not isinstance(b, bool)
                    and isinstance(b, (int, float))
                    and math.isfinite(float(b))
                    and float(b) > 0.0
                }
            )
        )
        if not cleaned_steps:
            raise ValueError("allowed_bets must contain at least one positive turret step")

        self.anchor_balance: float = anchor
        self.peak_balance: float = anchor
        self.current_balance: float = anchor
        self.base_bet: float = bet
        self.target_profit: float = profit
        self.max_drawdown_percent: float = max_dd
        self.allowed_bets: tuple[float, ...] = cleaned_steps

    @property
    def net_profit(self) -> float:
        """Current profit/loss relative to the immutable session anchor_balance."""
        return self.current_balance - self.anchor_balance

    @property
    def drawdown_percent(self) -> float:
        """Current percentage drop from the separately tracked peak_balance."""
        if self.peak_balance <= 0.0:
            return 0.0
        drop = max(0.0, self.peak_balance - self.current_balance)
        return (drop / self.peak_balance) * 100.0

    @staticmethod
    def clamp_cusum_multiplier(cusum_multiplier: float) -> float:
        """Clamp a plain float CUSUM stake multiplier to [0.5, 1.5]."""
        val = _validate_finite("cusum_multiplier", cusum_multiplier)
        return max(MIN_CUSUM_MULTIPLIER, min(MAX_CUSUM_MULTIPLIER, val))

    def evaluate(
        self,
        current_balance: float,
        cusum_multiplier: float = 1.0,
    ) -> BudgetDecision:
        """Evaluate current balance and return a fail-closed ``BudgetDecision`` with discrete bet."""
        if isinstance(current_balance, bool) or not isinstance(current_balance, (int, float)):
            return BudgetDecision(allow_fire=False, stake=0.0, reason="INVALID_BALANCE")
        bal = float(current_balance)
        if not math.isfinite(bal) or bal < 0.0:
            return BudgetDecision(allow_fire=False, stake=0.0, reason="INVALID_BALANCE")

        self.current_balance = bal
        if bal > self.peak_balance:
            self.peak_balance = bal

        # 1. Halt on target profit relative to anchor_balance.
        if round(bal - self.anchor_balance, 9) >= self.target_profit:
            return BudgetDecision(
                allow_fire=False,
                stake=0.0,
                reason="TARGET_PROFIT_REACHED",
            )

        # 2. Halt on drawdown relative to separately tracked peak_balance.
        if self.peak_balance > 0.0:
            dd_pct = ((self.peak_balance - bal) / self.peak_balance) * 100.0
            if round(dd_pct, 9) >= self.max_drawdown_percent:
                return BudgetDecision(
                    allow_fire=False,
                    stake=0.0,
                    reason="MAX_DRAWDOWN_BREACHED",
                )

        # 3. Snap desired stake strictly to an affordable discrete turret step.
        mult = self.clamp_cusum_multiplier(cusum_multiplier)
        desired_stake = self.base_bet * mult
        snapped_stake = snap_to_turret_bet(desired_stake, self.allowed_bets, bal)
        if snapped_stake <= 0.0 or bal + 1e-9 < snapped_stake:
            return BudgetDecision(
                allow_fire=False,
                stake=0.0,
                reason="INSUFFICIENT_BALANCE",
            )

        return BudgetDecision(allow_fire=True, stake=snapped_stake, reason="OK")

    decide = evaluate
