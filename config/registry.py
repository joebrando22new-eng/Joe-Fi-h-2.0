"""Unified versioned configuration registry for JoeFi$h 2.0.

Provides explicit provenance, defaults, constraints, types, modification timestamps,
and confidence metadata for every loaded configuration parameter and resource file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


CONFIG_REGISTRY_VERSION: str = "2.0.0"

AUTHORITATIVE_CONFIG_FILES: tuple[tuple[str, str], ...] = (
    ("config/joefish_v2.json", "Primary runtime configuration"),
    ("config/universal_fish_tables.json", "Universal table archetype classification rules"),
    ("config/entity_catalog.json", "Multi-class fish/boss entity catalog"),
    ("config/golden_dragon_entities.json", "Golden Dragon entity metadata"),
    ("config/golden_dragon_templates.json", "Golden Dragon template metadata"),
)

# Schema specification: key -> (default, data_type, constraints, confidence)
CONFIG_SCHEMA: dict[str, tuple[Any, str, str, str]] = {
    "platform_name": ("VBlink", "str", "non-empty; banned token 'Apex' forbidden", "configured"),
    "game_name": ("Dragon Fury: Golden Toad Jackpot", "str", "non-empty", "configured"),
    "table_id": (1, "int", ">= 1", "configured"),
    "table_fingerprint": ("dragon_fury_golden_toad_newbie_bet5", "str", "non-empty when require_server_and_room_match=true", "configured"),
    "room_name": ("Newbie Room", "str", "non-empty when require_server_and_room_match=true", "configured"),
    "base_bet": (5.0, "float", "> 0.0", "configured"),
    "target_profit": (1000.0, "float", "> 0.0", "configured"),
    "max_drawdown_percent": (100.0, "float", "(0.0, 100.0]", "configured"),
    "dxgi_gpu_capture_enabled": (True, "bool", "bool (fails over to mss if unavailable)", "configured"),
    "jackpot_ocr_enabled": (True, "bool", "bool", "configured"),
    "auto_sync_balance": (True, "bool", "bool", "configured"),
    "neural_classifier_enabled": (False, "bool", "bool (requires external .onnx weights)", "configured"),
    "enable_rl_policy": (False, "bool", "bool (requires external .onnx weights)", "configured"),
    "min_digit_confidence_floor": (0.86, "float", "Tier-1 safety floor: [0.86, 1.0]", "tier1_enforced"),
    "min_best_runner_up_margin": (0.05, "float", "Tier-1 safety floor: [0.05, 1.0]", "tier1_enforced"),
    "abstain_on_decimals": (True, "bool", "Tier-1 safety floor: must be true", "tier1_enforced"),
    "require_server_and_room_match": (True, "bool", "bool", "tier1_enforced"),
    "cusum_threshold_h": (0.10, "float", "> 0.0 (bounded soft param [0.05, 0.35])", "unverified_heavy_tail"),
    "cusum_drift_slack": (0.05, "float", ">= 0.0 (bounded soft param [0.01, 0.15])", "unverified_heavy_tail"),
    "cusum_min_samples": (30, "int", ">= 1", "configured"),
    "max_ricochet_bounces": (1, "int", ">= 0", "configured"),
    "dpi_scale": (1.0, "float", "> 0.0", "configured"),
    "auto_start": (False, "bool", "Tier-1 safety floor: must be false", "tier1_enforced"),
    "allow_silent_table_switch": (False, "bool", "Tier-1 safety floor: must be false", "tier1_enforced"),
}


@dataclass(frozen=True)
class ConfigEntry:
    """Authoritative metadata record for one configuration parameter."""

    name: str
    current_value: Any
    default_value: Any
    data_type: str
    source: str
    constraints: str
    last_modified_utc: str
    version: str
    confidence: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConfigFileStatus:
    """Presence and integrity record for a bundled or local configuration resource."""

    relative_path: str
    purpose: str
    resolved_path: str
    exists: bool
    size_bytes: int
    sha256: str
    last_modified_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConfigRegistrySnapshot:
    """Complete snapshot of all loaded settings and resource files."""

    version: str
    primary_config_path: str
    loaded_files: tuple[ConfigFileStatus, ...]
    entries: tuple[ConfigEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "primary_config_path": self.primary_config_path,
            "loaded_files": [f.to_dict() for f in self.loaded_files],
            "entries": [e.to_dict() for e in self.entries],
        }


def resolve_resource_path(rel_path: str | Path) -> Path:
    """Resolve a resource path from CWD, sys._MEIPASS (frozen), or repository root."""
    candidate = Path(rel_path)
    if candidate.is_file() or candidate.is_absolute():
        return candidate
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / candidate
        if bundled.is_file():
            return bundled
    repo_root = Path(__file__).resolve().parent.parent
    repo_candidate = repo_root / candidate
    if repo_candidate.is_file():
        return repo_candidate
    return candidate


def _file_status(rel_path: str, purpose: str) -> ConfigFileStatus:
    resolved = resolve_resource_path(rel_path)
    if not resolved.is_file():
        return ConfigFileStatus(
            relative_path=rel_path,
            purpose=purpose,
            resolved_path=str(resolved),
            exists=False,
            size_bytes=0,
            sha256="",
            last_modified_utc="",
        )
    data = resolved.read_bytes()
    stat = resolved.stat()
    mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return ConfigFileStatus(
        relative_path=rel_path,
        purpose=purpose,
        resolved_path=str(resolved),
        exists=True,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        last_modified_utc=mtime,
    )


def build_config_registry(
    config_path: str | Path = "config/joefish_v2.json",
    learned_params_path: str | Path = "learned_params.json",
) -> ConfigRegistrySnapshot:
    """Build a versioned registry snapshot across primary config, catalogs, and learned params."""
    primary_resolved = resolve_resource_path(config_path)
    raw_primary: dict[str, Any] = {}
    primary_mtime = ""
    if primary_resolved.is_file():
        raw_primary = json.loads(primary_resolved.read_text(encoding="utf-8"))
        primary_mtime = datetime.fromtimestamp(
            primary_resolved.stat().st_mtime, tz=timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")

    learned_resolved = resolve_resource_path(learned_params_path)
    learned_params: dict[str, Any] = {}
    learned_mtime = ""
    if learned_resolved.is_file():
        try:
            payload = json.loads(learned_resolved.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("params"), dict):
                learned_params = dict(payload["params"])
                learned_mtime = datetime.fromtimestamp(
                    learned_resolved.stat().st_mtime, tz=timezone.utc
                ).strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:
            learned_params = {}

    entries: list[ConfigEntry] = []
    for name, (default_val, dtype, constraints, confidence) in CONFIG_SCHEMA.items():
        if name in learned_params:
            current_val = learned_params[name]
            source = f"{learned_resolved.name} (override)"
            mtime = learned_mtime
            entry_conf = "learned_soft_param"
        elif name in raw_primary:
            current_val = raw_primary[name]
            source = str(primary_resolved.name)
            mtime = primary_mtime
            entry_conf = confidence
        else:
            current_val = default_val
            source = "default"
            mtime = ""
            entry_conf = "default_fallback"

        entries.append(
            ConfigEntry(
                name=name,
                current_value=current_val,
                default_value=default_val,
                data_type=dtype,
                source=source,
                constraints=constraints,
                last_modified_utc=mtime,
                version=CONFIG_REGISTRY_VERSION,
                confidence=entry_conf,
            )
        )

    files: list[ConfigFileStatus] = [
        _file_status(rel, purpose) for rel, purpose in AUTHORITATIVE_CONFIG_FILES
    ]
    if learned_resolved.is_file():
        files.append(_file_status(str(learned_resolved), "Bounded soft-parameter overrides"))

    return ConfigRegistrySnapshot(
        version=CONFIG_REGISTRY_VERSION,
        primary_config_path=str(primary_resolved),
        loaded_files=tuple(files),
        entries=tuple(entries),
    )
