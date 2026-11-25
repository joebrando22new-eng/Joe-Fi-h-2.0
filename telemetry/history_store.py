"""Persistent cross-session SQLite WAL store for CUSUM history and session outcomes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any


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
    """Long-term SQLite WAL database storing ``cusum_history`` and ``session_outcomes``."""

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
            conn.executescript(
                """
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
            conn.commit()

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
