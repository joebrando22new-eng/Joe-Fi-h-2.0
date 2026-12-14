"""Tests for exact Decimal financial accounting, calibrated change detectors,
standardized Observation contracts, append-only SQLite corrections, and held-out experiment gating.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import random
import sqlite3
import uuid

import pytest

from budget.policy import FinancialSummary, summarize
from harness.types import Evidence, Observation, RecognitionResult, StatisticalEstimate
from policy.cusum import BernoulliCusum, EwmaDetector, GaussianCusum, PageHinkleyCusum
from telemetry.history_store import HISTORY_SCHEMA_VERSION, PersistentHistoryStore
from tools.recursive_tuner import EvaluationMetrics, run_validated_experiment


def test_weighted_rtp_exact_decimal_and_fail_closed_validation() -> None:
    """Mandatory exact Decimal test catching unweighted percentage-return bugs."""
    costs = [Decimal("1"), Decimal("9")]
    returns = [Decimal("2"), Decimal("0")]
    result = summarize(costs, returns)
    assert isinstance(result, FinancialSummary)
    assert result.total_cost == Decimal("10")
    assert result.gross_return == Decimal("2")
    assert result.net_result == Decimal("-8")
    assert result.observed_rtp == Decimal("0.2")

    assert summarize([], []).observed_rtp is None

    with pytest.raises(ValueError, match="Unmatched"):
        summarize([Decimal("1")], [])
    with pytest.raises(ValueError, match="Negative"):
        summarize([Decimal("-1")], [Decimal("0")])
    with pytest.raises(ValueError, match="finite"):
        summarize([Decimal("NaN")], [Decimal("0")])


def test_standardized_observation_and_uncertainty_contracts() -> None:
    now = datetime.now(timezone.utc)
    obs = Observation(
        event_id=str(uuid.uuid4()),
        session_id="sess-001",
        timestamp=now,
        category="boss_shot",
        cost=Decimal("5.00"),
        gross_return=Decimal("0.00"),
        evidence=Evidence.OBSERVED,
        source="simulator",
        confidence=0.95,
    )
    assert obs.evidence is Evidence.OBSERVED

    # Unreadable recognition preserves None rather than fabricating 0
    rec = RecognitionResult(
        value=None,
        confidence=0.41,
        method="template_ocr",
        model_version="v2.0",
        verified=False,
        rejection_reason="below_tier1_confidence_floor",
    )
    assert rec.value is None and rec.verified is False

    est = StatisticalEstimate(
        name="observed_rtp",
        value=0.94,
        sample_count=500,
        lower_bound=0.88,
        upper_bound=1.00,
        evidence=Evidence.ESTIMATED,
        model_version="stats-v2",
    )
    assert est.evidence is Evidence.ESTIMATED

    with pytest.raises(ValueError, match="cost"):
        Observation("e1", "s1", now, "shot", Decimal("-1"), Decimal("0"), Evidence.OBSERVED, "sim")
    with pytest.raises(ValueError, match="confidence"):
        Observation("e2", "s1", now, "shot", Decimal("1"), Decimal("0"), Evidence.OBSERVED, "sim", confidence=1.5)


def test_bernoulli_cusum_low_false_alarm_rate_and_shift_detection() -> None:
    """Calibrated BernoulliCusum keeps stationary FA < 5% while detecting real drops."""
    trials = 200
    false_alarms = 0
    for t in range(trials):
        rng = random.Random(100 + t)
        det = BernoulliCusum(p0=0.20, p1_high=0.32, p1_low=0.10, h=6.0)
        tripped = False
        for _ in range(200):
            if det.update(1 if rng.random() < 0.20 else 0):
                tripped = True
                break
        if tripped:
            false_alarms += 1
    assert false_alarms / trials < 0.05, f"BernoulliCusum FA too high: {false_alarms}/{trials}"

    # Shift from p=0.20 -> p=0.05 detected reliably
    detected = 0
    for t in range(100):
        rng = random.Random(500 + t)
        det = BernoulliCusum(p0=0.20, p1_high=0.32, p1_low=0.10, h=6.0)
        for _ in range(200):
            if det.update(1 if rng.random() < 0.05 else 0):
                assert det.direction == "DECREASE"
                detected += 1
                break
    assert detected / 100 >= 0.90
    st = det.statistics()
    exp = det.export_state()
    assert st["detector_type"] == "BernoulliCusum" and exp["p0"] == 0.20
    det.reset()
    assert det.observations == 0


def test_gaussian_cusum_ewma_and_page_hinkley_unified_interface() -> None:
    # Calibrated GaussianCusum (h=8.0): stationary FA < 5% over 200 samples on N(0.94, 1.0)
    fa = 0
    for t in range(200):
        rng = random.Random(200 + t)
        g = GaussianCusum(mean0=0.94, sd0=1.0, k=0.5, h=8.0)
        if any(g.update(rng.gauss(0.94, 1.0)) for _ in range(200)):
            fa += 1
    assert fa / 200 < 0.05, f"GaussianCusum FA too high: {fa}/200"

    g_shift = GaussianCusum(mean0=0.94, sd0=1.0, k=0.5, h=8.0)
    rng_s = random.Random(77)
    assert any(g_shift.update(rng_s.gauss(-0.30, 1.0)) for _ in range(60))
    assert g_shift.direction == "DECREASE"
    assert g_shift.export_state()["detector_type"] == "GaussianCusum"

    # EwmaDetector detects sustained gradual drift
    ewma = EwmaDetector(mean0=1.0, sd0=0.5, lam=0.10, limit_sigma=3.0)
    assert any(ewma.update(0.4) for _ in range(40))
    assert ewma.direction == "DECREASE"
    assert ewma.statistics()["detector_type"] == "EwmaDetector"
    ewma.reset()
    assert ewma.observations == 0

    # PageHinkleyCusum exposes unified statistics() and export_state()
    ph = PageHinkleyCusum()
    ph.update(0.94)
    assert ph.statistics()["detector_type"] == "PageHinkleyCusum"
    assert ph.export_state()["sample_count"] == 1


def test_append_only_observations_corrections_and_v1_to_v2_migration(tmp_path: Path) -> None:
    """Verify v1->v2 SQLite migration preserves history and corrections never overwrite originals."""
    db_path = tmp_path / "legacy_v1.db"
    raw = sqlite3.connect(str(db_path))
    raw.executescript(
        """
        CREATE TABLE cusum_history (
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
        INSERT INTO cusum_history (table_fingerprint, room_name, ts_utc, cusum_pos, cusum_neg, phase, multiplier)
        VALUES ('fp_legacy', 'room1', 1700000000.0, 0.1, 0.0, 'NEUTRAL', 1.0);
        """
    )
    raw.commit()
    raw.close()

    with PersistentHistoryStore(db_path) as store:
        assert store.schema_version == HISTORY_SCHEMA_VERSION
        # Legacy data preserved intact
        legacy_rows = store.fetch_recent_cusum("fp_legacy", "room1")
        assert len(legacy_rows) == 1

        ev_id = str(uuid.uuid4())
        ts = datetime(2026, 12, 14, 5, 0, 0, tzinfo=timezone.utc)
        store.append_observation(
            Observation(
                event_id=ev_id,
                session_id="sess-mig",
                timestamp=ts,
                category="shot",
                cost=Decimal("5.00"),
                gross_return=Decimal("0.00"),
                evidence=Evidence.OBSERVED,
                source="ocr",
                confidence=0.91,
            )
        )
        # Apply non-destructive correction
        store.record_correction(
            ev_id,
            corrected_gross_return=Decimal("25.00"),
            reason="Late payout animation settled",
            source="manual_audit",
        )

        # Original row in `observations` remains untouched (0.00)
        raw_orig = store._require_conn().execute(
            "SELECT gross_return_micros FROM observations WHERE event_id = ?;",
            (ev_id,),
        ).fetchone()
        assert raw_orig["gross_return_micros"] == 0

        # Corrected analytical view reflects 25.00 with Evidence.VERIFIED
        corrected = store.fetch_corrected_observations("sess-mig")
        assert len(corrected) == 1
        assert corrected[0].cost == Decimal("5.00")
        assert corrected[0].gross_return == Decimal("25.00")
        assert corrected[0].evidence is Evidence.VERIFIED

        # Persist experiment run cleanly
        exp_id = store.log_experiment_run(
            experiment_id="exp-test-1",
            model_version="soft-v2",
            dataset_version="synth-v1",
            seed=42,
            train_score=1.2,
            val_score=1.1,
            test_score=1.05,
            promoted=True,
            reason="PROMOTED_OUT_OF_SAMPLE",
            params={"cusum_threshold_h": 0.25},
        )
        assert exp_id == "exp-test-1"


def test_held_out_experiment_rejects_overfitting_and_promotes_only_generalizing_candidate(
    tmp_path: Path,
) -> None:
    params_path = tmp_path / "learned_params.json"
    ledger_path = tmp_path / "ledger.jsonl"

    # Candidate 1: improves train, regresses on validation -> MUST BE REJECTED
    res_overfit_val = run_validated_experiment(
        train_evaluator=lambda p: EvaluationMetrics(
            composite_score=2.0 if p["cusum_threshold_h"] > 0.15 else 1.0,
            max_drawdown_percent=10.0,
        ),
        val_evaluator=lambda p: EvaluationMetrics(
            composite_score=0.5 if p["cusum_threshold_h"] > 0.15 else 1.0,
            max_drawdown_percent=10.0,
        ),
        test_evaluator=lambda p: EvaluationMetrics(composite_score=1.5, max_drawdown_percent=10.0),
        learned_params_path=params_path,
        ledger_path=ledger_path,
        candidate_override={"cusum_threshold_h": 0.25},
    )
    assert res_overfit_val.promoted is False
    assert res_overfit_val.reason == "REJECTED_VALIDATION_REGRESSION"

    # Candidate 2: improves train & val, regresses on untouched held-out test -> MUST BE REJECTED
    res_overfit_test = run_validated_experiment(
        train_evaluator=lambda p: EvaluationMetrics(
            composite_score=2.0 if p["cusum_threshold_h"] > 0.15 else 1.0,
            max_drawdown_percent=10.0,
        ),
        val_evaluator=lambda p: EvaluationMetrics(
            composite_score=1.8 if p["cusum_threshold_h"] > 0.15 else 1.0,
            max_drawdown_percent=10.0,
        ),
        test_evaluator=lambda p: EvaluationMetrics(
            composite_score=0.7 if p["cusum_threshold_h"] > 0.15 else 1.0,
            max_drawdown_percent=10.0,
        ),
        learned_params_path=params_path,
        ledger_path=ledger_path,
        candidate_override={"cusum_threshold_h": 0.25},
    )
    assert res_overfit_test.promoted is False
    assert res_overfit_test.reason == "REJECTED_HELDOUT_TEST_REGRESSION"

    # Candidate 3: improves across train, val, AND held-out test without higher drawdown -> PROMOTED
    res_good = run_validated_experiment(
        train_evaluator=lambda p: EvaluationMetrics(
            composite_score=2.0 if p["cusum_threshold_h"] > 0.15 else 1.0,
            max_drawdown_percent=9.0,
        ),
        val_evaluator=lambda p: EvaluationMetrics(
            composite_score=1.8 if p["cusum_threshold_h"] > 0.15 else 1.0,
            max_drawdown_percent=9.0,
        ),
        test_evaluator=lambda p: EvaluationMetrics(
            composite_score=1.5 if p["cusum_threshold_h"] > 0.15 else 1.0,
            max_drawdown_percent=9.0,
        ),
        learned_params_path=params_path,
        ledger_path=ledger_path,
        candidate_override={"cusum_threshold_h": 0.25},
    )
    assert res_good.promoted is True
    assert res_good.reason == "PROMOTED_OUT_OF_SAMPLE"
    assert params_path.is_file()
