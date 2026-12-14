"""Persistent cross-session SQLite WAL store for CUSUM history and session outcomes."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Mapping
import uuid

from harness.types import Evidence, Observation


MICRO_SCALE: Decimal = Decimal("1000000")
HISTORY_SCHEMA_VERSION: int = 2


def _decimal_to_micros(val: Decimal | None) -> int | None:
    if val is None:
        return None
    return int((val * MICRO_SCALE).to_integral_value())


def _micros_to_decimal(val: int | None) -> Decimal | None:
    if val is None:
        return None
    return Decimal(val) / MICRO_SCALE


@dataclass(frozen=True)
class CusumLogRecord:
    """Single persisted Q-Sum / CUSUM snapshot for a specific table and room."""

    table_fingerprint: str
    room_name: str
    cusum_pos: float
    cusum_neg: float
    phase: str = "NEUTRAL"
    multiplier: float = 1.0
    sample_count: int = 0
    batch_mean: float = 0.94
    jackpot_value: float | None = None
    ts_utc: float = field(default_factory=time.time)


class PersistentHistoryStore:
    """Long-term SQLite WAL database storing ``cusum_history``, ``session_outcomes``,
    append-only ``observations`` + ``observation_corrections``, and ``experiment_runs``.
    """

    def __init__(self, db_path: str | Path = "telemetry/joefish_history.db") -> None:
        self.db_path: Path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._initialize_schema()

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("PersistentHistoryStore is already closed")
        return self._conn

    def _initialize_schema(self) -> None:
        with self._lock:
            conn = self._require_conn()
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_utc REAL NOT NULL,
                    description TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cusum_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    table_fingerprint TEXT NOT NULL,
                    room_name TEXT NOT NULL,
                    ts_utc REAL NOT NULL,
                    cusum_pos REAL NOT NULL,
                    cusum_neg REAL NOT NULL,
                    phase TEXT NOT NULL,
                    multiplier REAL NOT NULL,
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    batch_mean REAL NOT NULL DEFAULT 0.94,
                    jackpot_value REAL
                );
                CREATE INDEX IF NOT EXISTS idx_cusum_history_table_room_ts
                    ON cusum_history (table_fingerprint, room_name, ts_utc DESC);

                CREATE TABLE IF NOT EXISTS session_outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc REAL NOT NULL,
                    table_fingerprint TEXT NOT NULL,
                    room_name TEXT NOT NULL,
                    platform_name TEXT NOT NULL DEFAULT '',
                    profile_name TEXT NOT NULL DEFAULT '',
                    tree_sha256 TEXT NOT NULL DEFAULT '',
                    learned_generation INTEGER NOT NULL DEFAULT 0,
                    stop_reason TEXT NOT NULL DEFAULT '',
                    anchor_balance REAL NOT NULL DEFAULT 0.0,
                    final_balance REAL NOT NULL DEFAULT 0.0,
                    peak_balance REAL NOT NULL DEFAULT 0.0,
                    net_profit REAL NOT NULL DEFAULT 0.0,
                    max_drawdown_percent REAL NOT NULL DEFAULT 0.0,
                    shots_fired INTEGER NOT NULL DEFAULT 0,
                    final_phase TEXT NOT NULL DEFAULT 'NEUTRAL',
                    jackpot_peak REAL,
                    capture_recoveries INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_session_outcomes_table_room_ts
                    ON session_outcomes (table_fingerprint, room_name, ts_utc DESC);
                """
            )
            self._apply_migrations(conn)
            conn.commit()

    def _apply_migrations(self, conn: sqlite3.Connection) -> None:
        applied = {
            int(row["version"])
            for row in conn.execute("SELECT version FROM schema_migrations;").fetchall()
        }
        now = time.time()
        if 1 not in applied:
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_utc, description) VALUES (?, ?, ?);",
                (1, now, "Base cusum_history and session_outcomes schema"),
            )
        if 2 not in applied:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    ts_utc REAL NOT NULL,
                    category TEXT NOT NULL,
                    cost_micros INTEGER,
                    gross_return_micros INTEGER,
                    evidence TEXT NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL
                );
                CREATE INDEX IF NOT EXISTS idx_observations_session_ts
                    ON observations (session_id, ts_utc ASC);

                CREATE TABLE IF NOT EXISTS observation_corrections (
                    correction_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL REFERENCES observations(event_id),
                    ts_utc REAL NOT NULL,
                    corrected_cost_micros INTEGER,
                    corrected_gross_return_micros INTEGER,
                    reason TEXT NOT NULL,
                    source TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_obs_corrections_event_ts
                    ON observation_corrections (event_id, ts_utc DESC);

                CREATE TABLE IF NOT EXISTS experiment_runs (
                    experiment_id TEXT PRIMARY KEY,
                    ts_utc REAL NOT NULL,
                    model_version TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    seed INTEGER,
                    train_score REAL NOT NULL,
                    val_score REAL NOT NULL,
                    test_score REAL NOT NULL,
                    promoted INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    params_json TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_utc, description) VALUES (?, ?, ?);",
                (2, now, "Append-only UUID observations, corrections audit trail, and experiment_runs"),
            )

    @property
    def journal_mode(self) -> str:
        """Current SQLite journal_mode (expected 'wal' while open)."""
        with self._lock:
            conn = self._require_conn()
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def log_cusum(self, record: CusumLogRecord) -> int:
        """Insert a ``CusumLogRecord`` into ``cusum_history``."""
        if not isinstance(record, CusumLogRecord):
            raise TypeError(f"Expected CusumLogRecord, got {type(record).__name__}")
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute(
                """
                INSERT INTO cusum_history (
                    table_fingerprint, room_name, ts_utc,
                    cusum_pos, cusum_neg, phase, multiplier,
                    sample_count, batch_mean, jackpot_value
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    record.table_fingerprint,
                    record.room_name,
                    float(record.ts_utc),
                    float(record.cusum_pos),
                    float(record.cusum_neg),
                    str(record.phase),
                    float(record.multiplier),
                    int(record.sample_count),
                    float(record.batch_mean),
                    None if record.jackpot_value is None else float(record.jackpot_value),
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    insert_cusum = log_cusum
    record_cusum = log_cusum

    def fetch_recent_cusum(
        self,
        table_fingerprint: str,
        room_name: str | None = None,
        *,
        limit: int = 50,
        max_age_seconds: float | None = None,
        now_ts: float | None = None,
    ) -> list[CusumLogRecord]:
        """Fetch recent ``CusumLogRecord`` entries ordered newest-first (``ts_utc DESC``)."""
        clauses = ["table_fingerprint = ?"]
        params: list[Any] = [str(table_fingerprint)]

        if room_name is not None:
            clauses.append("room_name = ?")
            params.append(str(room_name))

        if max_age_seconds is not None:
            ref_ts = time.time() if now_ts is None else float(now_ts)
            clauses.append("ts_utc >= ?")
            params.append(ref_ts - float(max_age_seconds))

        where_sql = " AND ".join(clauses)
        params.append(int(limit))

        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                f"""
                SELECT table_fingerprint, room_name, ts_utc,
                       cusum_pos, cusum_neg, phase, multiplier,
                       sample_count, batch_mean, jackpot_value
                FROM cusum_history
                WHERE {where_sql}
                ORDER BY ts_utc DESC, id DESC
                LIMIT ?;
                """,
                params,
            ).fetchall()

        return [
            CusumLogRecord(
                table_fingerprint=str(row["table_fingerprint"]),
                room_name=str(row["room_name"]),
                ts_utc=float(row["ts_utc"]),
                cusum_pos=float(row["cusum_pos"]),
                cusum_neg=float(row["cusum_neg"]),
                phase=str(row["phase"]),
                multiplier=float(row["multiplier"]),
                sample_count=int(row["sample_count"]),
                batch_mean=float(row["batch_mean"]),
                jackpot_value=(
                    None if row["jackpot_value"] is None else float(row["jackpot_value"])
                ),
            )
            for row in rows
        ]

    def fetch_preplay_snapshots(
        self,
        table_fingerprint: str,
        room_name: str | None = None,
        *,
        limit: int = 50,
        max_age_seconds: float | None = None,
        now_ts: float | None = None,
    ) -> list[tuple[float, float, float]]:
        """Return ``(age_seconds, cusum_pos, cusum_neg)`` tuples for pre-play Q-Sum estimation."""
        ref_ts = time.time() if now_ts is None else float(now_ts)
        records = self.fetch_recent_cusum(
            table_fingerprint,
            room_name,
            limit=limit,
            max_age_seconds=max_age_seconds,
            now_ts=ref_ts,
        )
        return [
            (max(0.0, ref_ts - rec.ts_utc), rec.cusum_pos, rec.cusum_neg)
            for rec in records
        ]

    def log_session_outcome(
        self,
        *,
        table_fingerprint: str,
        room_name: str,
        platform_name: str = "",
        profile_name: str = "",
        tree_sha256: str = "",
        learned_generation: int = 0,
        stop_reason: str = "",
        anchor_balance: float = 0.0,
        final_balance: float = 0.0,
        peak_balance: float | None = None,
        net_profit: float | None = None,
        max_drawdown_percent: float = 0.0,
        shots_fired: int = 0,
        final_phase: str = "NEUTRAL",
        jackpot_peak: float | None = None,
        capture_recoveries: int = 0,
        ts_utc: float | None = None,
    ) -> int:
        """Insert a completed session summary into ``session_outcomes``."""
        ts = time.time() if ts_utc is None else float(ts_utc)
        anchor = float(anchor_balance)
        final = float(final_balance)
        peak = max(anchor, final) if peak_balance is None else float(peak_balance)
        profit = (final - anchor) if net_profit is None else float(net_profit)

        with self._lock:
            conn = self._require_conn()
            cur = conn.execute(
                """
                INSERT INTO session_outcomes (
                    ts_utc, table_fingerprint, room_name,
                    platform_name, profile_name, tree_sha256,
                    learned_generation, stop_reason,
                    anchor_balance, final_balance, peak_balance,
                    net_profit, max_drawdown_percent, shots_fired,
                    final_phase, jackpot_peak, capture_recoveries
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    ts,
                    str(table_fingerprint),
                    str(room_name),
                    str(platform_name),
                    str(profile_name),
                    str(tree_sha256),
                    int(learned_generation),
                    str(stop_reason),
                    anchor,
                    final,
                    peak,
                    profit,
                    float(max_drawdown_percent),
                    int(shots_fired),
                    str(final_phase),
                    None if jackpot_peak is None else float(jackpot_peak),
                    int(capture_recoveries),
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def fetch_recent_outcomes(
        self,
        table_fingerprint: str | None = None,
        *,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query recent ``session_outcomes`` rows newest-first."""
        with self._lock:
            conn = self._require_conn()
            if table_fingerprint is None:
                rows = conn.execute(
                    "SELECT * FROM session_outcomes ORDER BY ts_utc DESC, id DESC LIMIT ?;",
                    (int(limit),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM session_outcomes "
                    "WHERE table_fingerprint = ? ORDER BY ts_utc DESC, id DESC LIMIT ?;",
                    (str(table_fingerprint), int(limit)),
                ).fetchall()
            return [dict(row) for row in rows]

    @property
    def schema_version(self) -> int:
        """Highest applied SQLite migration version."""
        with self._lock:
            conn = self._require_conn()
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations;").fetchone()
            return int(row["v"]) if row and row["v"] is not None else 0

    def append_observation(self, obs: Observation) -> str:
        """Persist an immutable Observation row without overwriting existing records."""
        if not isinstance(obs, Observation):
            raise TypeError(f"Expected Observation, got {type(obs).__name__}")
        with self._lock:
            conn = self._require_conn()
            conn.execute(
                """
                INSERT INTO observations (
                    event_id, session_id, ts_utc, category,
                    cost_micros, gross_return_micros,
                    evidence, source, confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    obs.event_id,
                    obs.session_id,
                    float(obs.timestamp.timestamp()),
                    obs.category,
                    _decimal_to_micros(obs.cost),
                    _decimal_to_micros(obs.gross_return),
                    obs.evidence.value,
                    obs.source,
                    obs.confidence,
                ),
            )
            conn.commit()
            return obs.event_id

    def record_correction(
        self,
        event_id: str,
        *,
        corrected_cost: Decimal | None = None,
        corrected_gross_return: Decimal | None = None,
        reason: str,
        source: str = "audit_correction",
        correction_id: str | None = None,
        ts_utc: float | None = None,
    ) -> str:
        """Append a non-destructive correction event linked to an original observation."""
        if not reason.strip():
            raise ValueError("Correction reason must be non-empty")
        for label, dec_val in (("corrected_cost", corrected_cost), ("corrected_gross_return", corrected_gross_return)):
            if dec_val is not None:
                if not isinstance(dec_val, Decimal) or not dec_val.is_finite() or dec_val < Decimal("0"):
                    raise ValueError(f"{label} must be a finite non-negative Decimal, got {dec_val!r}")
        cid = correction_id or str(uuid.uuid4())
        stamp = time.time() if ts_utc is None else float(ts_utc)
        with self._lock:
            conn = self._require_conn()
            conn.execute(
                """
                INSERT INTO observation_corrections (
                    correction_id, event_id, ts_utc,
                    corrected_cost_micros, corrected_gross_return_micros,
                    reason, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    cid,
                    str(event_id),
                    stamp,
                    _decimal_to_micros(corrected_cost),
                    _decimal_to_micros(corrected_gross_return),
                    reason.strip(),
                    str(source),
                ),
            )
            conn.commit()
            return cid

    def fetch_corrected_observations(self, session_id: str | None = None) -> list[Observation]:
        """Return analytical view merging original observations with their latest correction (if any)."""
        with self._lock:
            conn = self._require_conn()
            if session_id is None:
                rows = conn.execute("SELECT * FROM observations ORDER BY ts_utc ASC;").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM observations WHERE session_id = ? ORDER BY ts_utc ASC;",
                    (str(session_id),),
                ).fetchall()

            results: list[Observation] = []
            for row in rows:
                corr = conn.execute(
                    """
                    SELECT corrected_cost_micros, corrected_gross_return_micros, source
                    FROM observation_corrections
                    WHERE event_id = ?
                    ORDER BY ts_utc DESC, rowid DESC
                    LIMIT 1;
                    """,
                    (row["event_id"],),
                ).fetchone()
                cost_m = row["cost_micros"]
                ret_m = row["gross_return_micros"]
                ev = Evidence(str(row["evidence"]))
                src = str(row["source"])
                if corr is not None:
                    if corr["corrected_cost_micros"] is not None:
                        cost_m = corr["corrected_cost_micros"]
                    if corr["corrected_gross_return_micros"] is not None:
                        ret_m = corr["corrected_gross_return_micros"]
                    ev = Evidence.VERIFIED
                    src = f"{src} -> {corr['source']}"

                results.append(
                    Observation(
                        event_id=str(row["event_id"]),
                        session_id=str(row["session_id"]),
                        timestamp=datetime.fromtimestamp(float(row["ts_utc"]), tz=timezone.utc),
                        category=str(row["category"]),
                        cost=_micros_to_decimal(cost_m),
                        gross_return=_micros_to_decimal(ret_m),
                        evidence=ev,
                        source=src,
                        confidence=(None if row["confidence"] is None else float(row["confidence"])),
                    )
                )
            return results

    def log_experiment_run(
        self,
        *,
        experiment_id: str,
        model_version: str,
        dataset_version: str,
        seed: int | None,
        train_score: float,
        val_score: float,
        test_score: float,
        promoted: bool,
        reason: str,
        params: Mapping[str, Any],
        ts_utc: float | None = None,
    ) -> str:
        """Persist a reproducible out-of-sample experiment run record."""
        stamp = time.time() if ts_utc is None else float(ts_utc)
        with self._lock:
            conn = self._require_conn()
            conn.execute(
                """
                INSERT OR REPLACE INTO experiment_runs (
                    experiment_id, ts_utc, model_version, dataset_version,
                    seed, train_score, val_score, test_score,
                    promoted, reason, params_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    str(experiment_id),
                    stamp,
                    str(model_version),
                    str(dataset_version),
                    seed,
                    float(train_score),
                    float(val_score),
                    float(test_score),
                    1 if promoted else 0,
                    str(reason),
                    json.dumps(dict(params), sort_keys=True),
                ),
            )
            conn.commit()
            return str(experiment_id)

    def close(self) -> None:
        """Checkpoint WAL with TRUNCATE and close the SQLite connection idempotently."""
        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.commit()
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            finally:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> PersistentHistoryStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
