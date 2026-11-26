"""Live-session SQLite WAL telemetry journal with TRUNCATE checkpointing on close."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Mapping


class TelemetryJournal:
    """Thread-safe SQLite WAL event, shot, and OCR journal for a live session."""

    def __init__(self, db_path: str | Path = "telemetry/live_session/session.db") -> None:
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

    def _initialize_schema(self) -> None:
        with self._lock:
            conn = self._require_conn()
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    state TEXT,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_ts ON events (ts_utc DESC);

                CREATE TABLE IF NOT EXISTS shots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc REAL NOT NULL,
                    target_id INTEGER,
                    aim_x REAL NOT NULL,
                    aim_y REAL NOT NULL,
                    stake REAL NOT NULL,
                    balance_before REAL,
                    balance_after REAL,
                    return_ratio REAL,
                    rtt_ms REAL,
                    cusum_phase TEXT,
                    mode_label TEXT,
                    species_label TEXT,
                    los_ricochet INTEGER DEFAULT 0,
                    etk_s REAL,
                    hit_confirmed INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_shots_ts ON shots (ts_utc DESC);

                CREATE TABLE IF NOT EXISTS balance_reads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc REAL NOT NULL,
                    source TEXT NOT NULL,
                    value REAL,
                    raw_text TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    runner_up_margin REAL NOT NULL,
                    abstained INTEGER NOT NULL,
                    abstain_reason TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_balance_reads_ts ON balance_reads (ts_utc DESC);
                """
            )
            existing_cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(shots);").fetchall()
            }
            migrations = (
                ("species_label", "TEXT"),
                ("los_ricochet", "INTEGER DEFAULT 0"),
                ("etk_s", "REAL"),
                ("hit_confirmed", "INTEGER"),
            )
            for col_name, col_type in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE shots ADD COLUMN {col_name} {col_type};")
            conn.commit()

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("TelemetryJournal is already closed")
        return self._conn

    @property
    def journal_mode(self) -> str:
        """Current SQLite journal_mode (expected 'wal' while open)."""
        with self._lock:
            conn = self._require_conn()
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def log_event(
        self,
        event_type: str,
        payload: Mapping[str, Any] | None = None,
        *,
        state: str | None = None,
        ts_utc: float | None = None,
    ) -> int:
        """Record a structured session event."""
        ts = time.time() if ts_utc is None else float(ts_utc)
        encoded = json.dumps(dict(payload) if payload is not None else {}, sort_keys=True)
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute(
                "INSERT INTO events (ts_utc, event_type, state, payload_json) VALUES (?, ?, ?, ?);",
                (ts, str(event_type), state, encoded),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def log_shot(
        self,
        *,
        target_id: int | None = None,
        aim_x: float = 0.0,
        aim_y: float = 0.0,
        stake: float = 0.0,
        balance_before: float | None = None,
        balance_after: float | None = None,
        return_ratio: float | None = None,
        rtt_ms: float | None = None,
        cusum_phase: str | None = None,
        mode_label: str | None = None,
        species_label: str | None = None,
        los_ricochet: bool = False,
        etk_s: float | None = None,
        hit_confirmed: bool | None = None,
        ts_utc: float | None = None,
    ) -> int:
        """Record a fired shot and observed outcome telemetry."""
        ts = time.time() if ts_utc is None else float(ts_utc)
        hit_val = None if hit_confirmed is None else (1 if hit_confirmed else 0)
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute(
                """
                INSERT INTO shots (
                    ts_utc, target_id, aim_x, aim_y, stake,
                    balance_before, balance_after, return_ratio,
                    rtt_ms, cusum_phase, mode_label,
                    species_label, los_ricochet, etk_s, hit_confirmed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    ts,
                    target_id,
                    float(aim_x),
                    float(aim_y),
                    float(stake),
                    balance_before,
                    balance_after,
                    return_ratio,
                    rtt_ms,
                    cusum_phase,
                    mode_label,
                    species_label,
                    1 if los_ricochet else 0,
                    etk_s,
                    hit_val,
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def log_balance_read(
        self,
        *,
        source: str = "ocr",
        value: float | None = None,
        raw_text: str = "",
        confidence: float = 0.0,
        runner_up_margin: float = 0.0,
        abstained: bool = True,
        abstain_reason: str | None = None,
        ts_utc: float | None = None,
    ) -> int:
        """Record a balance or jackpot OCR observation."""
        ts = time.time() if ts_utc is None else float(ts_utc)
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute(
                """
                INSERT INTO balance_reads (
                    ts_utc, source, value, raw_text,
                    confidence, runner_up_margin, abstained, abstain_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    ts,
                    str(source),
                    value,
                    str(raw_text),
                    float(confidence),
                    float(runner_up_margin),
                    1 if abstained else 0,
                    abstain_reason,
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def fetch_events(
        self,
        limit: int = 100,
        event_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query recent journal events newest-first."""
        with self._lock:
            conn = self._require_conn()
            if event_type is None:
                rows = conn.execute(
                    "SELECT id, ts_utc, event_type, state, payload_json "
                    "FROM events ORDER BY ts_utc DESC, id DESC LIMIT ?;",
                    (int(limit),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, ts_utc, event_type, state, payload_json "
                    "FROM events WHERE event_type = ? ORDER BY ts_utc DESC, id DESC LIMIT ?;",
                    (str(event_type), int(limit)),
                ).fetchall()
            return [
                {
                    "id": int(row["id"]),
                    "ts_utc": float(row["ts_utc"]),
                    "event_type": str(row["event_type"]),
                    "state": row["state"],
                    "payload": json.loads(row["payload_json"]),
                }
                for row in rows
            ]

    def fetch_shots(self, limit: int = 100) -> list[dict[str, Any]]:
        """Query recent shot records newest-first."""
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT * FROM shots ORDER BY ts_utc DESC, id DESC LIMIT ?;",
                (int(limit),),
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

    def __enter__(self) -> TelemetryJournal:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
