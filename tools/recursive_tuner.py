"""Bounded offline recursive soft-parameter tuner with fail-closed Tier-1 isolation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import threading
import time
from typing import Any, Callable, Mapping


# Strictly limited to soft parameters; NEVER includes Tier-1 safety floors.
TUNABLE_BOUNDS: dict[str, tuple[float, float]] = {
    "cusum_threshold_h": (0.05, 0.35),
    "cusum_drift_slack": (0.01, 0.15),
    "ballistics_lead_bias_ms": (-25.0, 25.0),
    "ev_distance_weight": (0.10, 2.00),
}

DEFAULT_SOFT_PARAMS: dict[str, float] = {
    "cusum_threshold_h": 0.10,
    "cusum_drift_slack": 0.05,
    "ballistics_lead_bias_ms": 0.0,
    "ev_distance_weight": 0.50,
}

# Explicit Tier-1 keys rejected fail-closed if ever supplied to the tuner.
_FORBIDDEN_TIER1_KEYS: frozenset[str] = frozenset(
    {
        "min_digit_confidence_floor",
        "min_best_runner_up_margin",
        "abstain_on_decimals",
        "auto_start",
        "allow_silent_table_switch",
        "require_server_and_room_match",
    }
)


@dataclass(frozen=True)
class EvaluationMetrics:
    """Offline backtest / replay score and drawdown for a parameter vector."""

    composite_score: float
    max_drawdown_percent: float


@dataclass(frozen=True)
class ImprovementStepResult:
    """Outcome of a single bounded recursive improvement cycle."""

    cycle_id: int
    generation: int
    promoted: bool
    reason: str
    champion_params: dict[str, float]
    candidate_params: dict[str, float]
    champion_score: float
    candidate_score: float
    champion_drawdown: float
    candidate_drawdown: float


def _validate_and_clamp_params(raw: Mapping[str, Any]) -> dict[str, float]:
    """Validate that only soft keys in TUNABLE_BOUNDS are present and clamp to bounds."""
    result = dict(DEFAULT_SOFT_PARAMS)
    for key, value in raw.items():
        key_str = str(key)
        key_lower = key_str.lower()
        if "apex" in key_lower:
            raise ValueError(f"Banned token 'Apex' in parameter key: {key_str!r}")
        if key_lower in _FORBIDDEN_TIER1_KEYS:
            raise ValueError(
                f"Recursive tuner cannot modify Tier-1 safety floor: {key_str!r}"
            )
        if key_str not in TUNABLE_BOUNDS:
            raise ValueError(
                f"Parameter {key_str!r} is outside TUNABLE_BOUNDS {sorted(TUNABLE_BOUNDS)}"
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Parameter {key_str!r} must be numeric, got {value!r}")
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Parameter {key_str!r} must be finite, got {value!r}")
        lo, hi = TUNABLE_BOUNDS[key_str]
        result[key_str] = round(max(lo, min(hi, fval)), 6)
    return result


def _load_champion(path: Path) -> tuple[int, dict[str, float]]:
    if not path.is_file():
        return 0, dict(DEFAULT_SOFT_PARAMS)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    generation = payload.get("generation", 0)
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError(f"Invalid generation in {path}: {generation!r}")
    raw_params = payload.get("params", {})
    if not isinstance(raw_params, Mapping):
        raise ValueError(f"Invalid params object in {path}")
    return generation, _validate_and_clamp_params(raw_params)


def _save_champion_atomic(path: Path, generation: int, params: Mapping[str, float]) -> Path:
    validated = _validate_and_clamp_params(params)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(
        f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    payload = {
        "generation": int(generation),
        "params": validated,
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        last_err: PermissionError | None = None
        for attempt in range(3):
            try:
                os.replace(tmp_path, path)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(0.015 * (attempt + 1))
        if last_err is not None:
            raise last_err
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return path


def _parse_metrics(
    raw: EvaluationMetrics | tuple[float, float] | Mapping[str, float],
) -> EvaluationMetrics:
    if isinstance(raw, EvaluationMetrics):
        return raw
    if isinstance(raw, tuple) and len(raw) == 2:
        return EvaluationMetrics(
            composite_score=float(raw[0]),
            max_drawdown_percent=float(raw[1]),
        )
    if isinstance(raw, Mapping):
        score = raw.get("composite_score", raw.get("score"))
        dd = raw.get("max_drawdown_percent", raw.get("drawdown"))
        if score is None or dd is None:
            raise ValueError(f"Evaluation mapping missing score/drawdown keys: {raw!r}")
        return EvaluationMetrics(
            composite_score=float(score),
            max_drawdown_percent=float(dd),
        )
    raise TypeError(f"Unsupported evaluation result type: {type(raw).__name__}")


def _propose_bounded_mutation(
    champion: Mapping[str, float],
    *,
    mutation_scale: float,
    rng: random.Random,
) -> dict[str, float]:
    keys = list(TUNABLE_BOUNDS.keys())
    candidate = dict(champion)
    num_to_mutate = rng.randint(1, min(2, len(keys)))
    chosen = rng.sample(keys, k=num_to_mutate)
    for key in chosen:
        lo, hi = TUNABLE_BOUNDS[key]
        span = hi - lo
        sigma = max(1e-6, span * float(mutation_scale))
        delta = rng.gauss(0.0, sigma)
        mutated = max(lo, min(hi, float(candidate[key]) + delta))
        candidate[key] = round(mutated, 6)
    return _validate_and_clamp_params(candidate)


def _next_cycle_id(ledger_path: Path) -> int:
    if not ledger_path.is_file():
        return 1
    count = 0
    with open(ledger_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count + 1


def _append_ledger_entry(ledger_path: Path, entry: Mapping[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(entry), sort_keys=True) + "\n"
    with open(ledger_path, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def run_recursive_improvement_step(
    evaluator: Callable[
        [dict[str, float]],
        EvaluationMetrics | tuple[float, float] | Mapping[str, float],
    ],
    *,
    learned_params_path: str | Path = "config/learned_params.json",
    ledger_path: str | Path = "telemetry/improvement_ledger.jsonl",
    mutation_scale: float = 0.10,
    seed: int | None = None,
    candidate_override: Mapping[str, float] | None = None,
) -> ImprovementStepResult:
    """Run one bounded soft-parameter mutation cycle, log to ledger, and promote only on improvement.

    Promotion requires:
    1. All parameters remain strictly inside ``TUNABLE_BOUNDS`` (never touching Tier-1 floors).
    2. Candidate ``composite_score > champion.composite_score``.
    3. Candidate ``max_drawdown_percent <= champion.max_drawdown_percent``.
    """
    if not math.isfinite(mutation_scale) or mutation_scale <= 0.0:
        raise ValueError(f"mutation_scale must be finite and > 0, got {mutation_scale!r}")

    params_file = Path(learned_params_path)
    ledger_file = Path(ledger_path)

    generation, champion_params = _load_champion(params_file)
    champ_metrics = _parse_metrics(evaluator(dict(champion_params)))

    if candidate_override is not None:
        merged = dict(champion_params)
        merged.update(candidate_override)
        candidate_params = _validate_and_clamp_params(merged)
    else:
        candidate_params = _propose_bounded_mutation(
            champion_params,
            mutation_scale=mutation_scale,
            rng=random.Random(seed),
        )

    cand_metrics = _parse_metrics(evaluator(dict(candidate_params)))

    promoted = False
    new_generation = generation
    if not (
        math.isfinite(champ_metrics.composite_score)
        and math.isfinite(champ_metrics.max_drawdown_percent)
        and math.isfinite(cand_metrics.composite_score)
        and math.isfinite(cand_metrics.max_drawdown_percent)
    ):
        reason = "REJECTED_NON_FINITE"
    elif cand_metrics.max_drawdown_percent > champ_metrics.max_drawdown_percent:
        reason = "REJECTED_DRAWDOWN_INCREASED"
    elif cand_metrics.composite_score <= champ_metrics.composite_score:
        reason = "REJECTED_NO_SCORE_IMPROVEMENT"
    else:
        promoted = True
        new_generation = generation + 1
        _save_champion_atomic(params_file, new_generation, candidate_params)
        reason = "PROMOTED"

    cycle_id = _next_cycle_id(ledger_file)
    ledger_record = {
        "cycle_id": cycle_id,
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "previous_generation": generation,
        "generation": new_generation,
        "promoted": promoted,
        "reason": reason,
        "champion_params": champion_params,
        "candidate_params": candidate_params,
        "champion_score": champ_metrics.composite_score,
        "candidate_score": cand_metrics.composite_score,
        "champion_drawdown": champ_metrics.max_drawdown_percent,
        "candidate_drawdown": cand_metrics.max_drawdown_percent,
    }
    _append_ledger_entry(ledger_file, ledger_record)

    final_champion = candidate_params if promoted else champion_params
    return ImprovementStepResult(
        cycle_id=cycle_id,
        generation=new_generation,
        promoted=promoted,
        reason=reason,
        champion_params=final_champion,
        candidate_params=candidate_params,
        champion_score=champ_metrics.composite_score,
        candidate_score=cand_metrics.composite_score,
        champion_drawdown=champ_metrics.max_drawdown_percent,
        candidate_drawdown=cand_metrics.max_drawdown_percent,
    )
