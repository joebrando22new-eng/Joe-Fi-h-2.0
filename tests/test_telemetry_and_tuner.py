"""Unit tests for telemetry/journal.py, history_store.py, debrief.py, and tools/recursive_tuner.py."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

from config.profiles import load_learned_params
from telemetry.debrief import write_session_debrief
from telemetry.history_store import CusumLogRecord, PersistentHistoryStore
from telemetry.journal import TelemetryJournal
from tools.recursive_tuner import (
    EvaluationMetrics,
    TUNABLE_BOUNDS,
    run_recursive_improvement_step,
)


def test_telemetry_journal_wal_mode_and_truncate_checkpoint(tmp_path: Path) -> None:
    db_path = tmp_path / "live_session" / "session.db"
    journal = TelemetryJournal(db_path)
    assert journal.journal_mode == "wal"

    ev_id = journal.log_event("STATE_CHANGE", {"from": "Idle", "to": "Finding"}, state="Finding")
    assert ev_id >= 1
    shot_id = journal.log_shot(
        target_id=4,
        aim_x=420.0,
        aim_y=310.0,
        stake=5.0,
        balance_before=1000.0,
        balance_after=1005.0,
        return_ratio=2.0,
        rtt_ms=52.0,
        cusum_phase="HOT",
        mode_label="PRESSING",
    )
    assert shot_id >= 1
    br_id = journal.log_balance_read(
        source="ocr",
        value=1005.0,
        raw_text="1005",
        confidence=0.95,
        runner_up_margin=0.14,
        abstained=False,
    )
    assert br_id >= 1

    events = journal.fetch_events()
    assert len(events) == 1
    assert events[0]["event_type"] == "STATE_CHANGE"
    assert len(journal.fetch_shots()) == 1

    journal.close()
    # Idempotent close
    journal.close()

    wal_file = Path(f"{db_path}-wal")
    assert not wal_file.exists() or wal_file.stat().st_size == 0


def test_persistent_history_store_cusum_and_outcomes(tmp_path: Path) -> None:
    db_path = tmp_path / "joefish_history.db"
    store = PersistentHistoryStore(db_path)
    assert store.journal_mode == "wal"

    # Verify index on (table_fingerprint, room_name, ts_utc DESC)
    with sqlite3.connect(db_path) as ro:
        idx_sql = ro.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name='cusum_history';"
        ).fetchall()
    combined_sql = " ".join(str(r[0]) for r in idx_sql if r[0])
    assert "table_fingerprint" in combined_sql
    assert "room_name" in combined_sql
    assert "ts_utc DESC" in combined_sql

    older = CusumLogRecord(
        table_fingerprint="dragon_fury_golden_toad_newbie_bet5",
        room_name="Newbie Room",
        cusum_pos=0.05,
        cusum_neg=0.0,
        phase="NEUTRAL",
        multiplier=1.0,
        sample_count=30,
        batch_mean=0.95,
        jackpot_value=5000.0,
        ts_utc=1000.0,
    )
    newer = CusumLogRecord(
        table_fingerprint="dragon_fury_golden_toad_newbie_bet5",
        room_name="Newbie Room",
        cusum_pos=0.25,
        cusum_neg=0.0,
        phase="HOT",
        multiplier=1.3125,
        sample_count=45,
        batch_mean=1.40,
        jackpot_value=5200.0,
        ts_utc=1100.0,
    )
    other_room = CusumLogRecord(
        table_fingerprint="dragon_fury_golden_toad_newbie_bet5",
        room_name="Standard Room",
        cusum_pos=0.0,
        cusum_neg=0.30,
        phase="COLD",
        multiplier=0.625,
        ts_utc=1200.0,
    )
    store.log_cusum(older)
    store.log_cusum(newer)
    store.log_cusum(other_room)

    recent = store.fetch_recent_cusum("dragon_fury_golden_toad_newbie_bet5", "Newbie Room")
    assert len(recent) == 2
    assert recent[0] == newer
    assert recent[1] == older

    snaps = store.fetch_preplay_snapshots(
        "dragon_fury_golden_toad_newbie_bet5", "Newbie Room", now_ts=1200.0
    )
    assert snaps == [(100.0, 0.25, 0.0), (200.0, 0.05, 0.0)]

    out_id = store.log_session_outcome(
        table_fingerprint="dragon_fury_golden_toad_newbie_bet5",
        room_name="Newbie Room",
        platform_name="VBlink",
        profile_name="Dragon Fury: Golden Toad Jackpot",
        tree_sha256="abc123",
        learned_generation=2,
        stop_reason="TARGET_PROFIT_REACHED",
        anchor_balance=1000.0,
        final_balance=2000.0,
        shots_fired=240,
        final_phase="HOT",
        jackpot_peak=8500.0,
        capture_recoveries=1,
    )
    assert out_id >= 1
    outcomes = store.fetch_recent_outcomes("dragon_fury_golden_toad_newbie_bet5")
    assert len(outcomes) == 1
    assert outcomes[0]["net_profit"] == 1000.0
    assert outcomes[0]["stop_reason"] == "TARGET_PROFIT_REACHED"

    store.close()
    wal_file = Path(f"{db_path}-wal")
    assert not wal_file.exists() or wal_file.stat().st_size == 0


def test_write_session_debrief_contains_all_required_fields(tmp_path: Path) -> None:
    out_path = tmp_path / "live_session" / "session_debrief.md"
    written = write_session_debrief(
        out_path,
        tree_sha256="deadbeef1234",
        platform="VBlink",
        profile="Dragon Fury: Golden Toad Jackpot",
        learned_generation=4,
        stop_reason="TARGET_PROFIT_REACHED",
        anchor_balance=1000.0,
        final_balance=2050.0,
        goal_balance=2000.0,
        shots_fired=312,
        qsum_phase="HOT",
        jackpot_ocr_peak=9250.0,
        capture_recoveries=2,
        timestamp_utc="2026-11-24T21:40:00Z",
    )
    assert written == out_path
    assert not out_path.with_name(f"{out_path.name}.tmp").exists()

    text = out_path.read_text(encoding="utf-8")
    for expected in (
        "2026-11-24T21:40:00Z",
        "deadbeef1234",
        "VBlink",
        "Dragon Fury: Golden Toad Jackpot",
        "Gen 4",
        "TARGET_PROFIT_REACHED",
        "1000.00",
        "2050.00",
        "+1050.00",
        "2000.00",
        "312",
        "HOT",
        "9250.00",
        "2",
    ):
        assert expected in text, f"Missing {expected!r} in debrief"


def test_recursive_tuner_soft_bounds_promotion_and_tier1_isolation(tmp_path: Path) -> None:
    assert set(TUNABLE_BOUNDS.keys()) == {
        "cusum_threshold_h",
        "cusum_drift_slack",
        "ballistics_lead_bias_ms",
        "ev_distance_weight",
    }

    params_path = tmp_path / "learned_params.json"
    ledger_path = tmp_path / "improvement_ledger.jsonl"

    # 1. Score improves AND drawdown does not increase -> PROMOTED
    def _eval_promote(p: dict[str, float]) -> EvaluationMetrics:
        if p["cusum_threshold_h"] > 0.12:
            return EvaluationMetrics(composite_score=1.45, max_drawdown_percent=8.0)
        return EvaluationMetrics(composite_score=1.10, max_drawdown_percent=10.0)

    res1 = run_recursive_improvement_step(
        _eval_promote,
        learned_params_path=params_path,
        ledger_path=ledger_path,
        candidate_override={"cusum_threshold_h": 0.18},
    )
    assert res1.promoted is True
    assert res1.reason == "PROMOTED"
    assert res1.generation == 1
    assert not params_path.with_name(f"{params_path.name}.tmp").exists()

    gen, loaded = load_learned_params(params_path)
    assert gen == 1
    assert loaded["cusum_threshold_h"] == pytest.approx(0.18)

    # 2. Higher score BUT drawdown increased -> REJECTED (learned_params.json untouched)
    def _eval_dd_worse(p: dict[str, float]) -> EvaluationMetrics:
        if p["ev_distance_weight"] > 0.9:
            return EvaluationMetrics(composite_score=2.50, max_drawdown_percent=12.0)
        return EvaluationMetrics(composite_score=1.45, max_drawdown_percent=8.0)

    res2 = run_recursive_improvement_step(
        _eval_dd_worse,
        learned_params_path=params_path,
        ledger_path=ledger_path,
        candidate_override={"ev_distance_weight": 1.25},
    )
    assert res2.promoted is False
    assert res2.reason == "REJECTED_DRAWDOWN_INCREASED"
    assert res2.generation == 1
    gen2, loaded2 = load_learned_params(params_path)
    assert gen2 == 1
    assert loaded2["ev_distance_weight"] == pytest.approx(0.50)

    # 3. Random bounded mutation stays strictly within TUNABLE_BOUNDS
    res3 = run_recursive_improvement_step(
        lambda _p: (1.0, 8.0),
        learned_params_path=params_path,
        ledger_path=ledger_path,
        seed=7,
    )
    assert res3.promoted is False
    for key, (lo, hi) in TUNABLE_BOUNDS.items():
        assert lo <= res3.candidate_params[key] <= hi

    # Ledger recorded all 3 cycles
    ledger_lines = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(ledger_lines) == 3
    assert [row["cycle_id"] for row in ledger_lines] == [1, 2, 3]

    # 4. Tier-1 safety keys MUST be rejected fail-closed
    for forbidden_key in (
        "min_digit_confidence_floor",
        "min_best_runner_up_margin",
        "abstain_on_decimals",
        "auto_start",
        "allow_silent_table_switch",
    ):
        with pytest.raises(ValueError):
            run_recursive_improvement_step(
                lambda _p: (2.0, 5.0),
                learned_params_path=params_path,
                ledger_path=ledger_path,
                candidate_override={forbidden_key: 0.1},
            )
