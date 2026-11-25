"""Fail-closed bankroll, profit-target, and peak-drawdown budget policy engine."""

from __future__ import annotations

from dataclasses import dataclass
import math


MIN_CUSUM_MULTIPLIER: float = 0.5
MAX_CUSUM_MULTIPLIER: float = 1.5


def _validate_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


@dataclass(frozen=True)
class BudgetDecision:
    """Result of evaluating bankroll and session risk constraints before firing."""

    allow_fire: bool
    stake: float
    reason: str


class BudgetPolicyEngine:
    """Tracks anchor vs peak balance and enforces profit, drawdown, and balance halts.

    Accepts ``cusum_multiplier`` as a plain float clamped to ``[0.5, 1.5]`` so the
    ``budget`` package stays completely decoupled from ``policy``.
    """

    def __init__(
        self,
        anchor_balance: float,
        base_bet: float,
        target_profit: float = 1000.0,
        max_drawdown_percent: float = 100.0,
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

        self.anchor_balance: float = anchor
        self.peak_balance: float = anchor
        self.current_balance: float = anchor
        self.base_bet: float = bet
        self.target_profit: float = profit
        self.max_drawdown_percent: float = max_dd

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
        """Evaluate current balance and return a fail-closed ``BudgetDecision``."""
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

        # 3. Compute stake from clamped cusum_multiplier and check sufficient balance.
        mult = self.clamp_cusum_multiplier(cusum_multiplier)
        stake = round(self.base_bet * mult, 6)
        if bal + 1e-9 < stake:
            return BudgetDecision(
                allow_fire=False,
                stake=0.0,
                reason="INSUFFICIENT_BALANCE",
            )

        return BudgetDecision(allow_fire=True, stake=stake, reason="OK")

    decide = evaluate
