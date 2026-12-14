"""Shared cross-package data structures for JoeFish 2.0.

This is the ONLY module shared across the 9 core packages. It must stay
pure standard-library Python with zero imports from sibling packages.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import datetime
from decimal import Decimal
from enum import Enum
import math
from typing import Any, Mapping


# Tier-1 immutable safety floor constants.
TIER1_MIN_DIGIT_CONFIDENCE_FLOOR: float = 0.86
TIER1_MIN_BEST_RUNNER_UP_MARGIN: float = 0.05
TIER1_ABSTAIN_ON_DECIMALS: bool = True


class Evidence(str, Enum):
    """Epistemic provenance tag distinguishing verified facts from estimates."""

    VERIFIED = "verified"
    OBSERVED = "observed"
    ESTIMATED = "estimated"
    UNKNOWN = "unknown"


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


@dataclass(frozen=True, slots=True)
class Observation:
    """Standardized immutable event observation validated at the ingestion boundary."""

    event_id: str
    session_id: str
    timestamp: datetime
    category: str
    cost: Decimal | None
    gross_return: Decimal | None
    evidence: Evidence
    source: str
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("event_id must be non-empty")
        if not self.session_id.strip():
            raise ValueError("session_id must be non-empty")
        if not isinstance(self.timestamp, datetime):
            raise TypeError(f"timestamp must be a datetime, got {type(self.timestamp).__name__}")
        if self.cost is not None:
            if not isinstance(self.cost, Decimal) or not self.cost.is_finite() or self.cost < Decimal("0"):
                raise ValueError(f"cost must be a finite non-negative Decimal, got {self.cost!r}")
        if self.gross_return is not None:
            if (
                not isinstance(self.gross_return, Decimal)
                or not self.gross_return.is_finite()
                or self.gross_return < Decimal("0")
            ):
                raise ValueError(
                    f"gross_return must be a finite non-negative Decimal, got {self.gross_return!r}"
                )
        if self.confidence is not None:
            if (
                isinstance(self.confidence, bool)
                or not math.isfinite(float(self.confidence))
                or not (0.0 <= float(self.confidence) <= 1.0)
            ):
                raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence!r}")


@dataclass(frozen=True, slots=True)
class StatisticalEstimate:
    """Statistical estimate carrying sample size, bounds, provenance, and model version."""

    name: str
    value: float | None
    sample_count: int
    lower_bound: float | None
    upper_bound: float | None
    evidence: Evidence
    model_version: str


@dataclass(frozen=True, slots=True)
class RecognitionResult:
    """Structured visual/OCR measurement preserving uncertainty and rejection reasons."""

    value: str | None
    confidence: float
    method: str
    model_version: str
    verified: bool
    rejection_reason: str | None = None
