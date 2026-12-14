"""Statistical validation, wager-weighted RTP, financial reconciliation, and SQLite integrity/backups.

Strictly stdlib-only inside `telemetry/` to preserve 9-package isolation boundaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ShotObservation:
    """Canonical observation for statistical and financial reconciliation."""

    stake: float
    payout: float | None = None
    return_ratio: float | None = None
    balance_before: float | None = None
    balance_after: float | None = None
    ts_utc: float | None = None


@dataclass(frozen=True)
class RtpStatisticalSummary:
    """Validated wager-weighted and shot-weighted RTP with empirical-SD confidence intervals."""

    total_records: int
    valid_records: int
    missing_records: int
    total_wagered: float
    total_returned: float
    net_profit: float
    wager_weighted_rtp: float | None
    unweighted_shot_rtp: float | None
    sample_sd: float | None
    standard_error: float | None
    ci_95_lower: float | None
    ci_95_upper: float | None
    max_multiplier_observed: float | None
    rare_event_count_ge_20x: int
    timestamps_monotonic: bool
    reconciled: bool | None
    reconciliation_discrepancy: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatabaseIntegrityReport:
    """Result of SQLite integrity and journal-mode checks."""

    db_path: str
    exists: bool
    connected: bool
    integrity_ok: bool
    integrity_message: str
    journal_mode: str
    tables: tuple[str, ...]
    row_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_finite_num(value: Any) -> bool:
    return (
        value is not None
        and not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def compute_rtp_summary(
    observations: Sequence[ShotObservation | Mapping[str, Any]],
    *,
    confidence_z: float = 1.96,
    reconcile_tolerance: float = 1e-4,
) -> RtpStatisticalSummary:
    """Compute wager-weighted RTP, Bessel-corrected SD, 95% CI, and balance reconciliation.

    Handles missing or non-finite payouts/stakes without fabricating observations.
    """
    total_records = len(observations)
    valid_records = 0
    missing_records = 0

    total_wagered = 0.0
    total_returned = 0.0
    ratios: list[float] = []
    rare_ge_20 = 0
    max_mult: float | None = None

    timestamps_monotonic = True
    prev_ts: float | None = None

    first_bal_before: float | None = None
    last_bal_after: float | None = None
    reconciled_pairs = 0
    reconciled_expected_net = 0.0
    reconciled_observed_net = 0.0

    for item in observations:
        if isinstance(item, ShotObservation):
            stake_raw = item.stake
            payout_raw = item.payout
            ratio_raw = item.return_ratio
            bal_b = item.balance_before
            bal_a = item.balance_after
            ts = item.ts_utc
        else:
            stake_raw = item.get("stake")
            payout_raw = item.get("payout")
            ratio_raw = item.get("return_ratio")
            bal_b = item.get("balance_before")
            bal_a = item.get("balance_after")
            ts = item.get("ts_utc")

        if _is_finite_num(ts):
            ts_f = float(ts)
            if prev_ts is not None and ts_f < prev_ts:
                timestamps_monotonic = False
            prev_ts = ts_f

        if not _is_finite_num(stake_raw) or float(stake_raw) <= 0.0:
            missing_records += 1
            continue
        stake = float(stake_raw)

        payout: float | None = None
        ratio: float | None = None
        if _is_finite_num(payout_raw) and float(payout_raw) >= 0.0:
            payout = float(payout_raw)
            ratio = payout / stake
        elif _is_finite_num(ratio_raw) and float(ratio_raw) >= 0.0:
            ratio = float(ratio_raw)
            payout = stake * ratio
        elif _is_finite_num(bal_b) and _is_finite_num(bal_a):
            delta = float(bal_a) - float(bal_b)
            payout = max(0.0, stake + delta)
            ratio = payout / stake

        if payout is None or ratio is None:
            missing_records += 1
            continue

        valid_records += 1
        total_wagered += stake
        total_returned += payout
        ratios.append(ratio)

        if max_mult is None or ratio > max_mult:
            max_mult = ratio
        if ratio >= 20.0:
            rare_ge_20 += 1

        if _is_finite_num(bal_b) and _is_finite_num(bal_a):
            b0 = float(bal_b)
            b1 = float(bal_a)
            if first_bal_before is None:
                first_bal_before = b0
            last_bal_after = b1
            reconciled_pairs += 1
            reconciled_expected_net += payout - stake
            reconciled_observed_net += b1 - b0

    net_profit = total_returned - total_wagered
    wager_weighted_rtp = (total_returned / total_wagered) if total_wagered > 0.0 else None
    unweighted_rtp = (sum(ratios) / len(ratios)) if ratios else None

    sample_sd: float | None = None
    se: float | None = None
    ci_lo: float | None = None
    ci_hi: float | None = None
    if len(ratios) >= 2 and unweighted_rtp is not None and wager_weighted_rtp is not None:
        # Wager-weighted variance around wager-weighted RTP (handles heterogeneous stakes accurately)
        mean_r = unweighted_rtp
        var = sum((r - mean_r) ** 2 for r in ratios) / float(len(ratios) - 1)
        sample_sd = math.sqrt(max(0.0, var))
        se = sample_sd / math.sqrt(float(len(ratios)))
        ci_lo = wager_weighted_rtp - confidence_z * se
        ci_hi = wager_weighted_rtp + confidence_z * se

    reconciled: bool | None = None
    discrepancy: float | None = None
    if reconciled_pairs > 0:
        discrepancy = reconciled_observed_net - reconciled_expected_net
        reconciled = abs(discrepancy) <= reconcile_tolerance

    return RtpStatisticalSummary(
        total_records=total_records,
        valid_records=valid_records,
        missing_records=missing_records,
        total_wagered=round(total_wagered, 6),
        total_returned=round(total_returned, 6),
        net_profit=round(net_profit, 6),
        wager_weighted_rtp=(None if wager_weighted_rtp is None else round(wager_weighted_rtp, 6)),
        unweighted_shot_rtp=(None if unweighted_rtp is None else round(unweighted_rtp, 6)),
        sample_sd=(None if sample_sd is None else round(sample_sd, 6)),
        standard_error=(None if se is None else round(se, 6)),
        ci_95_lower=(None if ci_lo is None else round(ci_lo, 6)),
        ci_95_upper=(None if ci_hi is None else round(ci_hi, 6)),
        max_multiplier_observed=(None if max_mult is None else round(max_mult, 4)),
        rare_event_count_ge_20x=rare_ge_20,
        timestamps_monotonic=timestamps_monotonic,
        reconciled=reconciled,
        reconciliation_discrepancy=(None if discrepancy is None else round(discrepancy, 6)),
    )


def check_sqlite_integrity(db_path: str | Path) -> DatabaseIntegrityReport:
    """Verify SQLite connectivity, PRAGMA integrity_check, journal mode, and table row counts."""
    path = Path(db_path)
    if not path.is_file():
        return DatabaseIntegrityReport(
            db_path=str(path),
            exists=False,
            connected=False,
            integrity_ok=False,
            integrity_message="NOT_FOUND",
            journal_mode="",
            tables=(),
            row_counts={},
        )

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(path), timeout=10.0)
        jm_row = conn.execute("PRAGMA journal_mode;").fetchone()
        journal_mode = str(jm_row[0]).lower() if jm_row else ""
        check_rows = conn.execute("PRAGMA integrity_check;").fetchall()
        messages = [str(r[0]) for r in check_rows]
        integrity_ok = len(messages) == 1 and messages[0].lower() == "ok"
        tables = tuple(
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
            ).fetchall()
        )
        counts: dict[str, int] = {}
        for tbl in tables:
            cnt_row = conn.execute(f'SELECT COUNT(*) FROM "{tbl}";').fetchone()
            counts[tbl] = int(cnt_row[0]) if cnt_row else 0
        return DatabaseIntegrityReport(
            db_path=str(path),
            exists=True,
            connected=True,
            integrity_ok=integrity_ok,
            integrity_message="; ".join(messages),
            journal_mode=journal_mode,
            tables=tables,
            row_counts=counts,
        )
    except Exception as exc:
        return DatabaseIntegrityReport(
            db_path=str(path),
            exists=True,
            connected=False,
            integrity_ok=False,
            integrity_message=f"ERROR: {exc}",
            journal_mode="",
            tables=(),
            row_counts={},
        )
    finally:
        if conn is not None:
            conn.close()


def backup_sqlite_database(
    db_path: str | Path,
    backup_dir: str | Path | None = None,
    *,
    keep_last: int = 5,
) -> Path | None:
    """Create a consistent online backup of a SQLite WAL database and rotate old backups."""
    src = Path(db_path)
    if not src.is_file():
        return None

    target_dir = Path(backup_dir) if backup_dir is not None else src.parent / "backups"
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = target_dir / f"{src.stem}_{stamp}{src.suffix}"

    src_conn = sqlite3.connect(str(src), timeout=15.0)
    dst_conn = sqlite3.connect(str(dest), timeout=15.0)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    # Rotate older backups beyond keep_last
    pattern = f"{src.stem}_*{src.suffix}"
    existing = sorted(target_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in existing[max(1, int(keep_last)) :]:
        try:
            stale.unlink()
        except OSError:
            pass

    return dest
