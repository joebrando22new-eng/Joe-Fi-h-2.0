"""Phase 4 deterministic statistical validation & reconciliation tests."""

from __future__ import annotations

import math
from pathlib import Path
import random

from policy.cusum import PageHinkleyCusum
from telemetry.history_store import CusumLogRecord, PersistentHistoryStore
from telemetry.stats import (
    ShotObservation,
    backup_sqlite_database,
    check_sqlite_integrity,
    compute_rtp_summary,
)
from tools.sim_1000_real_tables import _sample_heavy_tail_return, simulate_model_h_table, simulate_model_p_table


def test_wager_weighted_rtp_differs_from_unweighted_and_reconciles_balances() -> None:
    """Deterministic fixture verifying wager-weighted RTP vs unweighted shot RTP and reconciliation."""
    # Shot 1: bet 5, lose -> balance 100 -> 95 (ratio 0.0)
    # Shot 2: bet 5, lose -> balance 95 -> 90 (ratio 0.0)
    # Shot 3: bet 50, win 100 (2x) -> balance 90 -> 140 (ratio 2.0)
    # Total wagered = 60, total returned = 100 -> true wager-weighted RTP = 100/60 = 1.666667
    # Unweighted shot RTP = (0 + 0 + 2) / 3 = 0.666667
    obs = [
        ShotObservation(stake=5.0, payout=0.0, balance_before=100.0, balance_after=95.0, ts_utc=1000.0),
        ShotObservation(stake=5.0, payout=0.0, balance_before=95.0, balance_after=90.0, ts_utc=1001.0),
        ShotObservation(stake=50.0, payout=100.0, balance_before=90.0, balance_after=140.0, ts_utc=1002.0),
    ]
    summary = compute_rtp_summary(obs)
    assert summary.valid_records == 3
    assert summary.missing_records == 0
    assert summary.total_wagered == 60.0
    assert summary.total_returned == 100.0
    assert summary.net_profit == 40.0
    assert summary.wager_weighted_rtp is not None and abs(summary.wager_weighted_rtp - (100.0 / 60.0)) < 1e-5
    assert summary.unweighted_shot_rtp is not None and abs(summary.unweighted_shot_rtp - (2.0 / 3.0)) < 1e-5
    assert summary.reconciled is True
    assert summary.reconciliation_discrepancy == 0.0
    assert summary.timestamps_monotonic is True
    assert summary.ci_95_lower is not None and summary.ci_95_upper is not None
    assert summary.ci_95_lower < summary.wager_weighted_rtp < summary.ci_95_upper


def test_missing_observations_non_monotonic_ts_and_reconciliation_mismatch() -> None:
    obs = [
        ShotObservation(stake=5.0, payout=None, return_ratio=None, ts_utc=200.0),
        ShotObservation(stake=0.0, payout=10.0, ts_utc=199.0),  # invalid stake & non-monotonic ts
        ShotObservation(stake=5.0, payout=math.nan, ts_utc=201.0),
        ShotObservation(stake=5.0, payout=100.0, balance_before=100.0, balance_after=150.0, ts_utc=202.0),
    ]
    summary = compute_rtp_summary(obs)
    assert summary.total_records == 4
    assert summary.valid_records == 1
    assert summary.missing_records == 3
    assert summary.rare_event_count_ge_20x == 1
    assert summary.max_multiplier_observed == 20.0
    assert summary.timestamps_monotonic is False
    # Expected net = 100 - 5 = +95, observed balance delta = +50 -> discrepancy = -45
    assert summary.reconciled is False
    assert summary.reconciliation_discrepancy == -45.0


def test_stationary_no_edge_and_shift_environments_quantified() -> None:
    """Verify synthetic stationary no-edge expectation and reproducible shift response."""
    rng = random.Random(2026)
    draws = [_sample_heavy_tail_return(rng, 0.94) for _ in range(10_000)]
    obs = [ShotObservation(stake=5.0, return_ratio=r, ts_utc=float(i)) for i, r in enumerate(draws)]
    summary = compute_rtp_summary(obs)
    assert summary.wager_weighted_rtp is not None
    # True 0.94 must fall well inside a reasonable band (no fabricated positive edge)
    assert 0.80 <= summary.wager_weighted_rtp <= 1.08

    # Forced distribution shift 0.94 -> 0.50 triggers COLD detection reliably
    cusum = PageHinkleyCusum(h=0.25, drift_slack=0.08, min_samples=40, batch_window=20, expected_rtp=0.94)
    g = random.Random(99)
    for _ in range(40):
        cusum.update(_sample_heavy_tail_return(g, 0.94))
    saw_cold = False
    for _ in range(120):
        if cusum.update(_sample_heavy_tail_return(g, 0.50)) == "COLD":
            saw_cold = True
            break
    assert saw_cold is True

    # Reproducibility across seeds
    assert simulate_model_p_table(target_rtp=0.94, max_shots=200, rng=random.Random(7)) == (
        simulate_model_p_table(target_rtp=0.94, max_shots=200, rng=random.Random(7))
    )
    h_res = simulate_model_h_table(target_rtp=0.94, max_shots=200, rng=random.Random(7))
    assert h_res.min_room_pool >= 0.0


def test_sqlite_integrity_check_and_online_backup_rotation(tmp_path: Path) -> None:
    db_path = tmp_path / "history.db"
    store = PersistentHistoryStore(db_path)
    store.log_cusum(CusumLogRecord(table_fingerprint="fp1", room_name="r1", cusum_pos=0.1, cusum_neg=0.0))
    store.close()

    rep = check_sqlite_integrity(db_path)
    assert rep.exists is True
    assert rep.connected is True
    assert rep.integrity_ok is True
    assert rep.row_counts.get("cusum_history") == 1

    bkp_dir = tmp_path / "backups"
    bkp = backup_sqlite_database(db_path, backup_dir=bkp_dir, keep_last=2)
    assert bkp is not None and bkp.is_file()
    bkp_rep = check_sqlite_integrity(bkp)
    assert bkp_rep.integrity_ok is True
    assert bkp_rep.row_counts.get("cusum_history") == 1
