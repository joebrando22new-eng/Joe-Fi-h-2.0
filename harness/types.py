"""Shared cross-package data structures for JoeFish 2.0.

This is the ONLY module shared across the 9 core packages. It must stay
pure standard-library Python with zero imports from sibling packages.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Any, Mapping


# Tier-1 immutable safety floor constants.
TIER1_MIN_DIGIT_CONFIDENCE_FLOOR: float = 0.86
TIER1_MIN_BEST_RUNNER_UP_MARGIN: float = 0.05
TIER1_ABSTAIN_ON_DECIMALS: bool = True


class SessionState(str, Enum):
    """Lifecycle states of a JoeFish 2.0 session."""

    Idle = "Idle"
    Finding = "Finding"
    ProofShot = "ProofShot"
    Verifying = "Verifying"
    Armed = "Armed"
    Firing = "Firing"
    Disarmed = "Disarmed"
    Refused = "Refused"


@dataclass
class JoeFishConfig:
    """Validated runtime configuration for a JoeFish 2.0 session."""

    table_id: int = 1
    table_fingerprint: str = "dragon_fury_golden_toad_newbie_bet5"
    room_name: str = "Newbie Room"
    platform_name: str = "VBlink"
    game_name: str = "Dragon Fury: Golden Toad Jackpot"
    base_bet: float = 5.0
    target_profit: float = 1000.0
    max_drawdown_percent: float = 100.0
    dxgi_gpu_capture_enabled: bool = True
    jackpot_ocr_enabled: bool = True
    auto_sync_balance: bool = True
    neural_classifier_enabled: bool = False
    enable_rl_policy: bool = False
    min_digit_confidence_floor: float = TIER1_MIN_DIGIT_CONFIDENCE_FLOOR
    min_best_runner_up_margin: float = TIER1_MIN_BEST_RUNNER_UP_MARGIN
    abstain_on_decimals: bool = TIER1_ABSTAIN_ON_DECIMALS
    require_server_and_room_match: bool = True
    cusum_threshold_h: float = 0.10
    cusum_drift_slack: float = 0.05
    cusum_min_samples: int = 30
    max_ricochet_bounces: int = 1
    dpi_scale: float = 1.0
    auto_start: bool = False
    allow_silent_table_switch: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JoeFishConfig:
        """Build a JoeFishConfig from a mapping, keeping defaults for omitted optional fields."""
        valid_fields = {f.name for f in fields(cls)}
        kwargs = {key: value for key, value in data.items() if key in valid_fields}
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class TargetState:
    """Tracked fish/target kinematics and value metadata in physical capture pixels."""

    target_id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    ev_score: float = 0.0
    width: float = 0.0
    height: float = 0.0
    confidence: float = 0.0
    label: str = "unknown"
    multiplier: float = 1.0
    is_boss: bool = False
    timestamp: float = 0.0
    track_age_frames: int = 0
    ricochet_bounces: int = 0
    species_id: str = "unknown"
    hitbox_radius_px: float = 20.0
    missed_frames: int = 0
    external_damage_score: float = 0.0
    is_feature_weapon: bool = False


@dataclass
class BalanceRead:
    """Result of an OCR balance or jackpot read with fail-closed abstention metadata."""

    value: float | None
    raw_text: str = ""
    confidence: float = 0.0
    runner_up_margin: float = 0.0
    abstained: bool = True
    abstain_reason: str | None = None
    has_decimal: bool = False
    timestamp: float = 0.0
    source: str = "ocr"

    @property
    def is_valid(self) -> bool:
        """Return True only when the read passes all Tier-1 OCR safety floors."""
        return (
            not self.abstained
            and self.value is not None
            and not self.has_decimal
            and self.confidence >= TIER1_MIN_DIGIT_CONFIDENCE_FLOOR
            and self.runner_up_margin >= TIER1_MIN_BEST_RUNNER_UP_MARGIN
        )
