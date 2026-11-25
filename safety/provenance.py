"""Source tree provenance hashing and fail-closed configuration verification."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from harness.types import (
    JoeFishConfig,
    TIER1_ABSTAIN_ON_DECIMALS,
    TIER1_MIN_BEST_RUNNER_UP_MARGIN,
    TIER1_MIN_DIGIT_CONFIDENCE_FLOOR,
)


EXCLUDED_TREE_DIRS: frozenset[str] = frozenset(
    {
        ".venv",
        "__pycache__",
        "dist",
        "build",
        "archive",
    }
)


class ConfigVerificationError(ValueError):
    """Raised when a configuration violates fail-closed safety rules."""


def compute_tree_fingerprint(root: str | Path) -> str:
    """Compute a deterministic SHA-256 fingerprint over all .py files under root.

    Excludes directories named: .venv, __pycache__, dist, build, archive.
    """
    root_path = Path(root).resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"Root path does not exist: {root_path}")
    if not root_path.is_dir():
        raise ValueError(f"Root path is not a directory: {root_path}")

    py_files: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_TREE_DIRS)
        current_dir = Path(dirpath)
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            full_path = current_dir / filename
            rel_posix = full_path.relative_to(root_path).as_posix()
            py_files.append((rel_posix, full_path))

    py_files.sort(key=lambda item: item[0])

    hasher = hashlib.sha256()
    for rel_posix, full_path in py_files:
        data = full_path.read_bytes()
        hasher.update(rel_posix.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(len(data)).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(data)
        hasher.update(b"\0")

    return hasher.hexdigest()


def _scan_banned_tokens_and_flags(obj: Any, path_prefix: str = "$") -> None:
    """Recursively reject any banned 'Apex' token or banned boolean setting."""
    if isinstance(obj, dict):
        for raw_key, value in obj.items():
            key_str = str(raw_key)
            key_lower = key_str.lower()
            loc = f"{path_prefix}.{key_str}"

            if "apex" in key_lower:
                raise ConfigVerificationError(
                    f"Banned token 'Apex' found in config key at {loc}"
                )

            if key_lower == "auto_start" and value is not False:
                raise ConfigVerificationError(
                    f"Banned setting 'auto_start' must be false at {loc} (got {value!r})"
                )

            if key_lower == "allow_silent_table_switch" and value is not False:
                raise ConfigVerificationError(
                    f"Banned setting 'allow_silent_table_switch' must be false at {loc} (got {value!r})"
                )

            _scan_banned_tokens_and_flags(value, loc)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_banned_tokens_and_flags(item, f"{path_prefix}[{idx}]")
    elif isinstance(obj, str):
        if "apex" in obj.lower():
            raise ConfigVerificationError(
                f"Banned token 'Apex' found in config value at {path_prefix}: {obj!r}"
            )


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ConfigVerificationError(f"Config field {name!r} must be a bool, got {value!r}")
    return value


def _require_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigVerificationError(f"Config field {name!r} must be numeric, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ConfigVerificationError(f"Config field {name!r} must be finite, got {value!r}")
    return numeric


def _require_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigVerificationError(f"Config field {name!r} must be an int, got {value!r}")
    return value


def _verify_safety_floors(config: JoeFishConfig) -> None:
    """Verify Tier-1 safety floors and core invariants fail-closed."""
    auto_start = _require_bool("auto_start", config.auto_start)
    if auto_start:
        raise ConfigVerificationError("Banned setting 'auto_start' cannot be true")

    allow_switch = _require_bool("allow_silent_table_switch", config.allow_silent_table_switch)
    if allow_switch:
        raise ConfigVerificationError("Banned setting 'allow_silent_table_switch' cannot be true")

    conf_floor = _require_number("min_digit_confidence_floor", config.min_digit_confidence_floor)
    if conf_floor < TIER1_MIN_DIGIT_CONFIDENCE_FLOOR or conf_floor > 1.0:
        raise ConfigVerificationError(
            f"'min_digit_confidence_floor' must be in "
            f"[{TIER1_MIN_DIGIT_CONFIDENCE_FLOOR}, 1.0], got {conf_floor}"
        )

    runner_margin = _require_number("min_best_runner_up_margin", config.min_best_runner_up_margin)
    if runner_margin < TIER1_MIN_BEST_RUNNER_UP_MARGIN or runner_margin > 1.0:
        raise ConfigVerificationError(
            f"'min_best_runner_up_margin' must be in "
            f"[{TIER1_MIN_BEST_RUNNER_UP_MARGIN}, 1.0], got {runner_margin}"
        )

    abstain_decimals = _require_bool("abstain_on_decimals", config.abstain_on_decimals)
    if abstain_decimals is not TIER1_ABSTAIN_ON_DECIMALS:
        raise ConfigVerificationError("'abstain_on_decimals' must be true")

    base_bet = _require_number("base_bet", config.base_bet)
    if base_bet <= 0.0:
        raise ConfigVerificationError(f"'base_bet' must be > 0, got {base_bet}")

    target_profit = _require_number("target_profit", config.target_profit)
    if target_profit <= 0.0:
        raise ConfigVerificationError(f"'target_profit' must be > 0, got {target_profit}")

    dpi_scale = _require_number("dpi_scale", config.dpi_scale)
    if dpi_scale <= 0.0:
        raise ConfigVerificationError(f"'dpi_scale' must be > 0, got {dpi_scale}")

    max_dd = _require_number("max_drawdown_percent", config.max_drawdown_percent)
    if max_dd <= 0.0 or max_dd > 100.0:
        raise ConfigVerificationError(
            f"'max_drawdown_percent' must be in (0, 100], got {max_dd}"
        )

    cusum_h = _require_number("cusum_threshold_h", config.cusum_threshold_h)
    if cusum_h <= 0.0:
        raise ConfigVerificationError(f"'cusum_threshold_h' must be > 0, got {cusum_h}")

    cusum_slack = _require_number("cusum_drift_slack", config.cusum_drift_slack)
    if cusum_slack < 0.0:
        raise ConfigVerificationError(f"'cusum_drift_slack' must be >= 0, got {cusum_slack}")

    cusum_min = _require_int("cusum_min_samples", config.cusum_min_samples)
    if cusum_min < 1:
        raise ConfigVerificationError(f"'cusum_min_samples' must be >= 1, got {cusum_min}")

    max_bounces = _require_int("max_ricochet_bounces", config.max_ricochet_bounces)
    if max_bounces < 0:
        raise ConfigVerificationError(f"'max_ricochet_bounces' must be >= 0, got {max_bounces}")

    require_match = _require_bool("require_server_and_room_match", config.require_server_and_room_match)
    if require_match:
        if not isinstance(config.table_fingerprint, str) or not config.table_fingerprint.strip():
            raise ConfigVerificationError(
                "'table_fingerprint' must be non-empty when 'require_server_and_room_match' is true"
            )
        if not isinstance(config.room_name, str) or not config.room_name.strip():
            raise ConfigVerificationError(
                "'room_name' must be non-empty when 'require_server_and_room_match' is true"
            )


def load_and_verify_config(config_path: str | Path) -> JoeFishConfig:
    """Load a JSON configuration file and verify all fail-closed safety rules."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    if "apex" in raw_text.lower():
        raise ConfigVerificationError(
            f"Banned token 'Apex' detected in configuration file: {path}"
        )

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ConfigVerificationError(f"Invalid JSON in configuration file {path}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ConfigVerificationError(
            f"Configuration root must be a JSON object, got {type(parsed).__name__}"
        )

    _scan_banned_tokens_and_flags(parsed)

    config = JoeFishConfig.from_dict(parsed)
    _verify_safety_floors(config)
    return config
