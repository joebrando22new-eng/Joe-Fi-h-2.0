"""Platform game profiles and atomic learned-parameter persistence."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any


# Tier-1 safety keys that recursive self-improvement must NEVER override.
TIER1_SAFETY_KEYS: frozenset[str] = frozenset(
    {
        "min_digit_confidence_floor",
        "min_best_runner_up_margin",
        "abstain_on_decimals",
        "auto_start",
        "allow_silent_table_switch",
        "require_server_and_room_match",
    }
)


# Raw Entries turret steps (25 unlocks Jackpot x2; 50 unlocks Grand).
DEFAULT_ALLOWED_BETS: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 25.0, 50.0, 100.0)


@dataclass(frozen=True)
class GameProfile:
    """Metadata and default parameters for a supported fish-table game."""

    platform: str
    name: str
    table_fingerprint: str
    room_name: str
    default_bet: float
    window_title_hints: tuple[str, ...]
    table_id: int = 1
    min_bet: float = 5.0
    max_bet: float = 100.0
    allowed_bets: tuple[float, ...] = DEFAULT_ALLOWED_BETS


PLATFORM_PROFILES: dict[str, list[GameProfile]] = {
    "VBlink": [
        GameProfile(
            platform="VBlink",
            name="Dragon Fury: Golden Toad Jackpot",
            table_fingerprint="dragon_fury_golden_toad_newbie_bet5",
            room_name="Newbie Room",
            default_bet=5.0,
            window_title_hints=("VBlink", "Dragon Fury", "Golden Toad"),
            table_id=1,
            min_bet=1.0,
            max_bet=100.0,
        ),
        GameProfile(
            platform="VBlink",
            name="Dragon Fury: Golden Toad Jackpot",
            table_fingerprint="dragon_fury_golden_toad_mid_bet10",
            room_name="Standard Room",
            default_bet=10.0,
            window_title_hints=("VBlink", "Dragon Fury", "Golden Toad"),
            table_id=2,
            min_bet=5.0,
            max_bet=200.0,
        ),
        GameProfile(
            platform="VBlink",
            name="Ocean King 3: Monster Awaken",
            table_fingerprint="vblink_ocean_king_3_bet5",
            room_name="Main Hall",
            default_bet=5.0,
            window_title_hints=("VBlink", "Ocean King"),
            table_id=3,
            min_bet=1.0,
            max_bet=100.0,
        ),
    ],
    "Golden Dragon": [
        GameProfile(
            platform="Golden Dragon",
            name="Golden Dragon: Fish Hunter",
            table_fingerprint="golden_dragon_fish_hunter_bet5",
            room_name="Newbie Room",
            default_bet=5.0,
            window_title_hints=("Golden Dragon", "GoldenDragon", "GD City"),
            table_id=1,
            min_bet=1.0,
            max_bet=100.0,
        ),
        GameProfile(
            platform="Golden Dragon",
            name="Golden Dragon: Dragon King",
            table_fingerprint="golden_dragon_king_bet10",
            room_name="Dragon Hall",
            default_bet=10.0,
            window_title_hints=("Golden Dragon", "GoldenDragon", "Dragon King"),
            table_id=2,
            min_bet=2.0,
            max_bet=200.0,
        ),
    ],
    "Game Vault": [
        GameProfile(
            platform="Game Vault",
            name="Game Vault: Ocean King 3",
            table_fingerprint="game_vault_ocean_king_3_bet5",
            room_name="Beginner Room",
            default_bet=5.0,
            window_title_hints=("Game Vault", "GameVault", "Game Vault 999"),
            table_id=1,
            min_bet=0.5,
            max_bet=100.0,
        ),
        GameProfile(
            platform="Game Vault",
            name="Game Vault: Crab King",
            table_fingerprint="game_vault_crab_king_bet10",
            room_name="Main Room",
            default_bet=10.0,
            window_title_hints=("Game Vault", "GameVault", "Crab King"),
            table_id=2,
            min_bet=1.0,
            max_bet=200.0,
        ),
    ],
    "Fire Kirin": [
        GameProfile(
            platform="Fire Kirin",
            name="Fire Kirin: Ocean King 3 Plus",
            table_fingerprint="fire_kirin_ocean_king_3_plus_bet5",
            room_name="Newbie Room",
            default_bet=5.0,
            window_title_hints=("Fire Kirin", "FireKirin"),
            table_id=1,
            min_bet=0.5,
            max_bet=100.0,
        ),
        GameProfile(
            platform="Fire Kirin",
            name="Fire Kirin: Golden Toad",
            table_fingerprint="fire_kirin_golden_toad_bet10",
            room_name="Main Room",
            default_bet=10.0,
            window_title_hints=("Fire Kirin", "FireKirin", "Golden Toad"),
            table_id=2,
            min_bet=1.0,
            max_bet=200.0,
        ),
    ],
    "Orion Stars": [
        GameProfile(
            platform="Orion Stars",
            name="Orion Stars: Golden Dragon",
            table_fingerprint="orion_stars_golden_dragon_bet5",
            room_name="Beginner Room",
            default_bet=5.0,
            window_title_hints=("Orion Stars", "OrionStars"),
            table_id=1,
            min_bet=0.5,
            max_bet=100.0,
        ),
        GameProfile(
            platform="Orion Stars",
            name="Orion Stars: Ocean King",
            table_fingerprint="orion_stars_ocean_king_bet10",
            room_name="Main Room",
            default_bet=10.0,
            window_title_hints=("Orion Stars", "OrionStars", "Ocean King"),
            table_id=2,
            min_bet=1.0,
            max_bet=200.0,
        ),
    ],
    "Juwa": [
        GameProfile(
            platform="Juwa",
            name="Juwa: Dragon Master",
            table_fingerprint="juwa_dragon_master_bet5",
            room_name="Newbie Room",
            default_bet=5.0,
            window_title_hints=("Juwa", "Juwa 777", "Juwa777"),
            table_id=1,
            min_bet=0.5,
            max_bet=100.0,
        ),
        GameProfile(
            platform="Juwa",
            name="Juwa: Ocean King",
            table_fingerprint="juwa_ocean_king_bet10",
            room_name="Main Room",
            default_bet=10.0,
            window_title_hints=("Juwa", "Juwa 777", "Juwa777", "Ocean King"),
            table_id=2,
            min_bet=1.0,
            max_bet=200.0,
        ),
    ],
}


def get_default_profile() -> GameProfile:
    """Return the default VBlink Golden Toad Newbie Bet 5 profile."""
    return PLATFORM_PROFILES["VBlink"][0]


def find_profile_by_fingerprint(fingerprint: str) -> GameProfile | None:
    """Look up a GameProfile across all platforms by table_fingerprint."""
    for profiles in PLATFORM_PROFILES.values():
        for profile in profiles:
            if profile.table_fingerprint == fingerprint:
                return profile
    return None


def _resolve_resource_path(path: str | Path) -> Path:
    """Resolve a path directly or inside PyInstaller sys._MEIPASS bundle."""
    candidate = Path(path)
    if candidate.exists() or candidate.is_absolute():
        return candidate
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / candidate
        if bundled.exists():
            return bundled
    return candidate


def _validate_soft_params(params: dict[str, Any]) -> None:
    """Fail closed if learned params attempt to modify Tier-1 safety keys or banned tokens."""
    for key, value in params.items():
        key_str = str(key)
        key_lower = key_str.lower()
        if "apex" in key_lower:
            raise ValueError(f"Banned token 'Apex' in learned parameter key: {key_str!r}")
        if key_lower in TIER1_SAFETY_KEYS:
            raise ValueError(
                f"Recursive self-improvement cannot override Tier-1 safety key: {key_str!r}"
            )
        if isinstance(value, str) and "apex" in value.lower():
            raise ValueError(f"Banned token 'Apex' in learned parameter value for {key_str!r}")


def load_learned_params(path: str | Path = "config/learned_params.json") -> tuple[int, dict[str, Any]]:
    """Load persisted soft-parameter generation and dictionary.

    Returns ``(0, {})`` when the file does not exist yet.
    Raises ``ValueError`` if the file is malformed or attempts to override Tier-1 safety floors.
    """
    resolved = _resolve_resource_path(path)
    if not resolved.exists():
        return 0, {}

    try:
        raw_text = resolved.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to load learned params from {resolved}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {resolved}, got {type(payload).__name__}")

    generation = payload.get("generation", 0)
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError(f"Invalid 'generation' in {resolved}: {generation!r}")

    if "params" in payload:
        params = payload["params"]
        if not isinstance(params, dict):
            raise ValueError(f"Invalid 'params' object in {resolved}: expected dict")
        params_dict = dict(params)
    else:
        params_dict = {k: v for k, v in payload.items() if k != "generation"}

    _validate_soft_params(params_dict)
    return generation, params_dict


def save_learned_params(
    generation: int,
    params: dict[str, Any],
    path: str | Path = "config/learned_params.json",
) -> Path:
    """Atomically write learned soft parameters via sibling .tmp + os.fsync + os.replace."""
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError(f"Invalid generation: {generation!r}")
    if not isinstance(params, dict):
        raise ValueError("params must be a dictionary")

    _validate_soft_params(params)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(
        f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )

    payload = {
        "generation": generation,
        "params": params,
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
                os.replace(tmp_path, target)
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
    return target
