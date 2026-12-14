"""Fail-closed bankroll, profit-target, peak-drawdown, and discrete turret-bet policy engine."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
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
        *,
        enforce_guardrails: bool = False,
        hard_stop_loss_balance: float | None = None,
        trailing_activation_balance: float | None = None,
        trailing_drop_percent: float = 20.0,
    ) -> None:
        anchor = _validate_finite("anchor_balance", anchor_balance)
        bet = _validate_finite("base_bet", base_bet)
        profit = _validate_finite("target_profit", target_profit)
        max_dd = _validate_finite("max_drawdown_percent", max_drawdown_percent)
        trailing_drop = _validate_finite("trailing_drop_percent", trailing_drop_percent)

        if anchor < 0.0:
            raise ValueError(f"anchor_balance must be >= 0, got {anchor}")
        if bet <= 0.0:
            raise ValueError(f"base_bet must be > 0, got {bet}")
        if profit <= 0.0:
            raise ValueError(f"target_profit must be > 0, got {profit}")
        if max_dd <= 0.0 or max_dd > 100.0:
            raise ValueError(f"max_drawdown_percent must be in (0, 100], got {max_dd}")
        if trailing_drop <= 0.0 or trailing_drop > 100.0:
            raise ValueError(f"trailing_drop_percent must be in (0, 100], got {trailing_drop}")

        hard_stop: float | None = None
        if hard_stop_loss_balance is not None:
            hard_stop = _validate_finite("hard_stop_loss_balance", hard_stop_loss_balance)
            if hard_stop < 0.0:
                raise ValueError(f"hard_stop_loss_balance must be >= 0, got {hard_stop}")

        trailing_act: float | None = None
        if trailing_activation_balance is not None:
            trailing_act = _validate_finite(
                "trailing_activation_balance", trailing_activation_balance
            )
            if trailing_act <= 0.0:
                raise ValueError(
                    f"trailing_activation_balance must be > 0, got {trailing_act}"
                )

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
        self.enforce_guardrails: bool = bool(enforce_guardrails)
        self.hard_stop_loss_balance: float | None = hard_stop
        self.trailing_activation_balance: float | None = trailing_act
        self.trailing_drop_percent: float = trailing_drop
        self.trailing_floor_armed: bool = bool(
            self.enforce_guardrails
            and self.trailing_activation_balance is not None
            and self.peak_balance >= self.trailing_activation_balance
        )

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

    @property
    def trailing_profit_floor(self) -> float | None:
        """Active trailing profit floor balance once armed, or None when inactive/disabled."""
        if not self.enforce_guardrails or not self.trailing_floor_armed:
            return None
        return self.peak_balance * (1.0 - self.trailing_drop_percent / 100.0)

    @staticmethod
    def clamp_cusum_multiplier(cusum_multiplier: float) -> float:
        """Clamp a plain float CUSUM stake multiplier to [0.5, 1.5]."""
        val = _validate_finite("cusum_multiplier", cusum_multiplier)
        return max(MIN_CUSUM_MULTIPLIER, min(MAX_CUSUM_MULTIPLIER, val))

    def evaluate(
        self,
        current_balance: float,
        cusum_multiplier: float = 1.0,
        *,
        desired_bet: float | None = None,
        allow_zero_cost: bool = False,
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

        # Arm trailing profit floor once peak_balance crosses activation threshold.
        if (
            self.enforce_guardrails
            and self.trailing_activation_balance is not None
            and round(self.peak_balance, 9) >= self.trailing_activation_balance
        ):
            self.trailing_floor_armed = True

        # 1. Halt on target profit relative to anchor_balance.
        if round(bal - self.anchor_balance, 9) >= self.target_profit:
            return BudgetDecision(
                allow_fire=False,
                stake=0.0,
                reason="TARGET_PROFIT_REACHED",
            )

        # 2. Optional hard stop-loss & 20% trailing profit floor guardrails.
        if self.enforce_guardrails:
            if (
                self.hard_stop_loss_balance is not None
                and round(bal, 9) <= self.hard_stop_loss_balance
            ):
                return BudgetDecision(
                    allow_fire=False,
                    stake=0.0,
                    reason="HARD_STOP_LOSS_BREACHED",
                )
            active_floor = self.trailing_profit_floor
            if active_floor is not None and round(bal, 9) <= round(active_floor, 9):
                return BudgetDecision(
                    allow_fire=False,
                    stake=0.0,
                    reason="TRAILING_PROFIT_FLOOR_HIT",
                )

        # 3. Halt on drawdown relative to separately tracked peak_balance.
        if self.peak_balance > 0.0:
            dd_pct = ((self.peak_balance - bal) / self.peak_balance) * 100.0
            if round(dd_pct, 9) >= self.max_drawdown_percent:
                return BudgetDecision(
                    allow_fire=False,
                    stake=0.0,
                    reason="MAX_DRAWDOWN_BREACHED",
                )

        # 4. Free AOE weapon override permits 0.0 cost shots.
        if allow_zero_cost and (desired_bet is None or float(desired_bet) <= 0.0):
            return BudgetDecision(allow_fire=True, stake=0.0, reason="FREE_AOE")

        # 5. Snap desired archetype vulture_bet / scaled stake strictly to allowed_bets.
        if desired_bet is not None:
            requested = _validate_finite("desired_bet", desired_bet)
            desired_stake = requested if requested > 0.0 else self.base_bet
        else:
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


@dataclass(frozen=True, slots=True)
class FinancialSummary:
    """Exact fixed-point Decimal financial accounting summary."""

    total_cost: Decimal
    gross_return: Decimal
    net_result: Decimal
    observed_rtp: Decimal | None


def summarize(
    costs: Sequence[Decimal],
    returns: Sequence[Decimal],
) -> FinancialSummary:
    """Compute exact wager-weighted Decimal financial summary with fail-closed validation."""
    if len(costs) != len(returns):
        raise ValueError(
            f"Unmatched financial observations: {len(costs)} costs vs {len(returns)} returns"
        )

    total_cost = Decimal("0")
    gross_return = Decimal("0")
    for c, r in zip(costs, returns):
        if not isinstance(c, Decimal) or not isinstance(r, Decimal):
            raise TypeError("costs and returns must contain Decimal instances")
        if not c.is_finite() or not r.is_finite():
            raise ValueError("Financial amounts must be finite Decimals")
        if c < Decimal("0") or r < Decimal("0"):
            raise ValueError(f"Negative financial amount: cost={c!r}, return={r!r}")
        total_cost += c
        gross_return += r

    return FinancialSummary(
        total_cost=total_cost,
        gross_return=gross_return,
        net_result=gross_return - total_cost,
        observed_rtp=(gross_return / total_cost if total_cost > Decimal("0") else None),
    )
