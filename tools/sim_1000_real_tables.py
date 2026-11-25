"""Offline 1,000-table benchmark simulator (Model P 90%/94%, Model H, and Moving-Block Bootstrap).

Audit invariants:
- No fabricated high-RTP (e.g. 97.1%) scenarios; benchmarks only realistic Model P (90%, 94%),
  Model H (pool-elastic 90%, 94% with ``room_pool >= 0.0``), and real ``--live-csv`` replays.
- ``WindowedCusum`` matches the fixed unbiased 20-shot ``policy/cusum.py`` (uncapped positive
  return_ratio, ``batch_window=20``, ``min_samples=40``, ``h=0.25``, ``drift_slack=0.08``,
  step scaled by ``1 / len(self._window)``).
- Stakes snap strictly to discrete turret ``allowed_bets``.
- ``--live-csv`` uses a moving-block bootstrap (default block size 50 contiguous shots) so
  empirical hot/cold autocorrelation streaks stay intact.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import random
import statistics
from typing import Sequence

from budget.policy import DEFAULT_ALLOWED_BETS, snap_to_turret_bet


DEFAULT_BLOCK_SIZE: int = 50


class WindowedCusum:
    """Unbiased 20-shot Page-Hinkley CUSUM mirroring ``policy/cusum.py``."""

    def __init__(
        self,
        h: float = 0.25,
        drift_slack: float = 0.08,
        min_samples: int = 40,
        batch_window: int = 20,
        expected_rtp: float = 0.94,
    ) -> None:
        self.h: float = float(h)
        self.drift_slack: float = float(drift_slack)
        self.min_samples: int = int(min_samples)
        self.batch_window: int = int(batch_window)
        self.expected_rtp: float = float(expected_rtp)
        self._window: deque[float] = deque(maxlen=self.batch_window)
        self._sample_count: int = 0
        self.pos: float = 0.0
        self.neg: float = 0.0

    @property
    def phase(self) -> str:
        if self._sample_count < self.min_samples:
            return "NEUTRAL"
        if self.pos >= self.h and self.pos > self.neg:
            return "HOT"
        if self.neg >= self.h and self.neg > self.pos:
            return "COLD"
        return "NEUTRAL"

    @property
    def multiplier(self) -> float:
        phase = self.phase
        span = max(min(1.0, self.h * 3.0), 1e-6)
        if phase == "HOT":
            return max(0.5, min(1.5, 1.0 + 0.5 * min(1.0, self.pos / span)))
        if phase == "COLD":
            return max(0.5, min(1.5, 1.0 - 0.5 * min(1.0, self.neg / span)))
        return 1.0

    def update(self, return_ratio: float) -> str:
        r = max(0.0, float(return_ratio))
        self._window.append(r)
        self._sample_count += 1
        w_len = len(self._window)
        if w_len >= min(self.batch_window, self.min_samples):
            batch_mean = sum(self._window) / float(w_len)
            step = (batch_mean - self.expected_rtp) / float(w_len)
            slack_step = self.drift_slack / float(w_len)
            self.pos = max(0.0, min(1.0, self.pos + step - slack_step))
            self.neg = max(0.0, min(1.0, self.neg - step - slack_step))
        return self.phase


@dataclass(frozen=True)
class TableResult:
    """Single simulated table outcome."""

    final_balance: float
    peak_balance: float
    max_drawdown_percent: float
    shots_fired: int
    hit_goal: bool
    final_phase: str
    min_room_pool: float = 0.0


@dataclass(frozen=True)
class ScenarioSummary:
    """Aggregate benchmark statistics across N simulated tables."""

    scenario: str
    tables: int
    goal_hit_rate: float
    mean_final_balance: float
    median_final_balance: float
    mean_max_drawdown_percent: float
    mean_shots: float
    min_room_pool_observed: float


def _sample_heavy_tail_return(rng: random.Random, target_rtp: float) -> float:
    """Draw a realistic heavy-tailed fish-table return_ratio with exact E[R] == target_rtp.

    Base unscaled distribution has E[R_base] = 0.94:
      - 0.00x (miss):        84.0%  -> 0.000
      - 2.00x (small fish):  10.0%  -> 0.200
      - 6.00x (mid fish):     4.0%  -> 0.240
      - 20.0x (large fish):   1.5%  -> 0.300
      - 40.0x (boss):         0.5%  -> 0.200
      Total E[R_base] = 0.940.
    Scaled linearly by (target_rtp / 0.94) so E[R] matches target_rtp exactly.
    """
    scale = float(target_rtp) / 0.94
    u = rng.random()
    if u < 0.840:
        return 0.0
    if u < 0.940:
        return 2.0 * scale
    if u < 0.980:
        return 6.0 * scale
    if u < 0.995:
        return 20.0 * scale
    return 40.0 * scale


def moving_block_bootstrap(
    series: Sequence[float],
    length: int,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    rng: random.Random | None = None,
) -> list[float]:
    """Generate a resampled return-ratio sequence via moving-block bootstrap (default block=50).

    Sampling contiguous blocks of length ``block_size`` preserves real hot/cold streaks and
    autocorrelation structure from empirical CSV captures.
    """
    clean = [max(0.0, float(v)) for v in series if math.isfinite(float(v))]
    if not clean or length <= 0:
        return []

    gen = rng or random.Random()
    n = len(clean)
    eff_block = max(1, min(int(block_size), n))
    max_start = max(0, n - eff_block)

    out: list[float] = []
    while len(out) < length:
        start = gen.randint(0, max_start) if max_start > 0 else 0
        out.extend(clean[start : start + eff_block])
    return out[:length]


def load_live_csv_returns(csv_path: str | Path) -> list[float]:
    """Load return_ratio series from a live telemetry CSV file."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Live CSV not found: {path}")

    values: list[float] = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        sample = handle.read(1024)
        handle.seek(0)
        has_header = any(ch.isalpha() for ch in sample.splitlines()[0]) if sample.strip() else False
        if has_header:
            reader = csv.DictReader(handle)
            col = None
            if reader.fieldnames:
                for candidate in ("return_ratio", "return", "rtp", "payout_ratio"):
                    if candidate in reader.fieldnames:
                        col = candidate
                        break
                if col is None:
                    col = reader.fieldnames[0]
            for row in reader:
                if col is None or row.get(col) in (None, ""):
                    continue
                try:
                    val = float(row[col])
                except ValueError:
                    continue
                if math.isfinite(val):
                    values.append(max(0.0, val))
        else:
            for row in csv.reader(handle):
                if not row:
                    continue
                try:
                    val = float(row[0])
                except ValueError:
                    continue
                if math.isfinite(val):
                    values.append(max(0.0, val))
    return values


def simulate_model_p_table(
    *,
    target_rtp: float,
    anchor_balance: float = 1000.0,
    goal_balance: float = 2000.0,
    base_bet: float = 5.0,
    max_shots: int = 2000,
    allowed_bets: Sequence[float] = DEFAULT_ALLOWED_BETS,
    rng: random.Random | None = None,
) -> TableResult:
    """Simulate one table under Model P (fixed stationary heavy-tailed RTP)."""
    gen = rng or random.Random()
    cusum = WindowedCusum(expected_rtp=0.94)
    balance = float(anchor_balance)
    peak = balance
    max_dd = 0.0
    shots = 0

    for _ in range(max_shots):
        if balance >= goal_balance:
            break
        stake = snap_to_turret_bet(base_bet * cusum.multiplier, allowed_bets, balance)
        if stake <= 0.0 or balance < stake:
            break

        ret = _sample_heavy_tail_return(gen, target_rtp)
        balance = balance - stake + (stake * ret)
        shots += 1
        cusum.update(ret)

        if balance > peak:
            peak = balance
        if peak > 0.0:
            dd = ((peak - balance) / peak) * 100.0
            if dd > max_dd:
                max_dd = dd

    return TableResult(
        final_balance=balance,
        peak_balance=peak,
        max_drawdown_percent=max_dd,
        shots_fired=shots,
        hit_goal=(balance >= goal_balance),
        final_phase=cusum.phase,
    )


def simulate_model_h_table(
    *,
    target_rtp: float = 0.94,
    anchor_balance: float = 1000.0,
    goal_balance: float = 2000.0,
    base_bet: float = 5.0,
    max_shots: int = 2000,
    initial_room_pool: float = 500.0,
    allowed_bets: Sequence[float] = DEFAULT_ALLOWED_BETS,
    rng: random.Random | None = None,
) -> TableResult:
    """Simulate one table under Model H (pool-elastic house reservoir clamped to room_pool >= 0.0)."""
    gen = rng or random.Random()
    cusum = WindowedCusum(expected_rtp=0.94)
    balance = float(anchor_balance)
    peak = balance
    max_dd = 0.0
    shots = 0
    room_pool = max(0.0, float(initial_room_pool))
    min_pool = room_pool
    pool_equilibrium = max(1.0, float(initial_room_pool))

    for _ in range(max_shots):
        if balance >= goal_balance:
            break
        stake = snap_to_turret_bet(base_bet * cusum.multiplier, allowed_bets, balance)
        if stake <= 0.0 or balance < stake:
            break

        # Room pool absorbs target_rtp share of wager and modulates payout elasticity.
        room_pool = max(0.0, room_pool + stake * target_rtp)
        pool_ratio = room_pool / pool_equilibrium
        elastic_rtp = max(0.55, min(1.30, target_rtp * (0.80 + 0.20 * min(2.5, pool_ratio))))

        ret = _sample_heavy_tail_return(gen, elastic_rtp)
        payout = stake * ret
        # Clamp room_pool >= 0.0 so unbraked house pools never go negative.
        room_pool = max(0.0, room_pool - payout)
        if room_pool < min_pool:
            min_pool = room_pool

        balance = balance - stake + payout
        shots += 1
        cusum.update(ret)

        if balance > peak:
            peak = balance
        if peak > 0.0:
            dd = ((peak - balance) / peak) * 100.0
            if dd > max_dd:
                max_dd = dd

    return TableResult(
        final_balance=balance,
        peak_balance=peak,
        max_drawdown_percent=max_dd,
        shots_fired=shots,
        hit_goal=(balance >= goal_balance),
        final_phase=cusum.phase,
        min_room_pool=min_pool,
    )


def simulate_live_bootstrap_table(
    live_returns: Sequence[float],
    *,
    anchor_balance: float = 1000.0,
    goal_balance: float = 2000.0,
    base_bet: float = 5.0,
    max_shots: int = 2000,
    block_size: int = DEFAULT_BLOCK_SIZE,
    allowed_bets: Sequence[float] = DEFAULT_ALLOWED_BETS,
    rng: random.Random | None = None,
) -> TableResult:
    """Simulate one table by replaying a moving-block bootstrap sample of live CSV returns."""
    gen = rng or random.Random()
    sampled = moving_block_bootstrap(live_returns, max_shots, block_size=block_size, rng=gen)
    cusum = WindowedCusum(expected_rtp=0.94)
    balance = float(anchor_balance)
    peak = balance
    max_dd = 0.0
    shots = 0

    for ret in sampled:
        if balance >= goal_balance:
            break
        stake = snap_to_turret_bet(base_bet * cusum.multiplier, allowed_bets, balance)
        if stake <= 0.0 or balance < stake:
            break

        balance = balance - stake + (stake * ret)
        shots += 1
        cusum.update(ret)

        if balance > peak:
            peak = balance
        if peak > 0.0:
            dd = ((peak - balance) / peak) * 100.0
            if dd > max_dd:
                max_dd = dd

    return TableResult(
        final_balance=balance,
        peak_balance=peak,
        max_drawdown_percent=max_dd,
        shots_fired=shots,
        hit_goal=(balance >= goal_balance),
        final_phase=cusum.phase,
    )


def _summarize(name: str, results: Sequence[TableResult]) -> ScenarioSummary:
    if not results:
        return ScenarioSummary(name, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    n = len(results)
    finals = [r.final_balance for r in results]
    dds = [r.max_drawdown_percent for r in results]
    shots = [r.shots_fired for r in results]
    wins = sum(1 for r in results if r.hit_goal)
    return ScenarioSummary(
        scenario=name,
        tables=n,
        goal_hit_rate=wins / float(n),
        mean_final_balance=statistics.fmean(finals),
        median_final_balance=statistics.median(finals),
        mean_max_drawdown_percent=statistics.fmean(dds),
        mean_shots=statistics.fmean(shots),
        min_room_pool_observed=min(r.min_room_pool for r in results),
    )


def run_benchmark(
    *,
    tables: int = 1000,
    anchor_balance: float = 1000.0,
    goal_balance: float = 2000.0,
    base_bet: float = 5.0,
    max_shots: int = 2000,
    seed: int = 42,
    live_csv: str | Path | None = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
    allowed_bets: Sequence[float] = DEFAULT_ALLOWED_BETS,
) -> list[ScenarioSummary]:
    """Run Model P (90%, 94%), Model H (90%, 94%), and optional moving-block live CSV replay."""
    rng = random.Random(seed)
    summaries: list[ScenarioSummary] = []

    for rtp in (0.90, 0.94):
        p_res = [
            simulate_model_p_table(
                target_rtp=rtp,
                anchor_balance=anchor_balance,
                goal_balance=goal_balance,
                base_bet=base_bet,
                max_shots=max_shots,
                allowed_bets=allowed_bets,
                rng=rng,
            )
            for _ in range(tables)
        ]
        summaries.append(_summarize(f"Model P ({int(round(rtp * 100))}%)", p_res))

    for rtp in (0.90, 0.94):
        h_res = [
            simulate_model_h_table(
                target_rtp=rtp,
                anchor_balance=anchor_balance,
                goal_balance=goal_balance,
                base_bet=base_bet,
                max_shots=max_shots,
                allowed_bets=allowed_bets,
                rng=rng,
            )
            for _ in range(tables)
        ]
        summaries.append(_summarize(f"Model H ({int(round(rtp * 100))}%)", h_res))

    if live_csv is not None:
        live_returns = load_live_csv_returns(live_csv)
        csv_res = [
            simulate_live_bootstrap_table(
                live_returns,
                anchor_balance=anchor_balance,
                goal_balance=goal_balance,
                base_bet=base_bet,
                max_shots=max_shots,
                block_size=block_size,
                allowed_bets=allowed_bets,
                rng=rng,
            )
            for _ in range(tables)
        ]
        summaries.append(_summarize(f"Live CSV MBB (block={block_size})", csv_res))

    return summaries


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="JoeFish 2.0 1,000-table benchmark (Model P 90%/94%, Model H, Live CSV MBB)"
    )
    parser.add_argument("--tables", type=int, default=1000)
    parser.add_argument("--anchor", type=float, default=1000.0)
    parser.add_argument("--goal", type=float, default=2000.0)
    parser.add_argument("--base-bet", type=float, default=5.0)
    parser.add_argument("--max-shots", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--live-csv", type=str, default=None)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    args = parser.parse_args(argv)

    summaries = run_benchmark(
        tables=args.tables,
        anchor_balance=args.anchor,
        goal_balance=args.goal,
        base_bet=args.base_bet,
        max_shots=args.max_shots,
        seed=args.seed,
        live_csv=args.live_csv,
        block_size=args.block_size,
    )
    print(
        f"{'Scenario':<26} {'Tables':>6} {'Goal%':>7} {'MeanBal':>9} "
        f"{'MedBal':>9} {'MeanDD%':>8} {'Shots':>7} {'MinPool':>8}"
    )
    for s in summaries:
        print(
            f"{s.scenario:<26} {s.tables:>6d} {s.goal_hit_rate * 100:>6.1f}% "
            f"{s.mean_final_balance:>9.1f} {s.median_final_balance:>9.1f} "
            f"{s.mean_max_drawdown_percent:>7.1f}% {s.mean_shots:>7.0f} "
            f"{s.min_room_pool_observed:>8.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
