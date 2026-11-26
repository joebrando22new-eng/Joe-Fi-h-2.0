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
    hud_layout: str = "standard"
    ocr_mask_mode: str = "auto"
    decimal_credit_scale: bool = False


PLATFORM_PROFILES: dict[str, list[GameProfile]] = {
    "VBlink / Dragon Fury": [
        GameProfile(
            platform="VBlink / Dragon Fury",
            name="Dragon Fury: Golden Toad",
            table_fingerprint="dragon_fury_golden_toad_newbie_bet5",
            room_name="Newbie Room",
            default_bet=5.0,
            window_title_hints=("VBlink", "Dragon Fury", "Golden Toad"),
            table_id=1,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="VBlink / Dragon Fury",
            name="Fortune Kings",
            table_fingerprint="dragon_fury_fortune_kings_bet5",
            room_name="Main Room",
            default_bet=5.0,
            window_title_hints=("VBlink", "Dragon Fury", "Fortune Kings"),
            table_id=2,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="VBlink / Dragon Fury",
            name="King Kong's Rampage",
            table_fingerprint="dragon_fury_king_kongs_rampage_bet5",
            room_name="Boss Hall",
            default_bet=5.0,
            window_title_hints=("VBlink", "Dragon Fury", "King Kong"),
            table_id=3,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="VBlink / Dragon Fury",
            name="Kirin Storm",
            table_fingerprint="dragon_fury_kirin_storm_bet5",
            room_name="Storm Room",
            default_bet=5.0,
            window_title_hints=("VBlink", "Dragon Fury", "Kirin Storm"),
            table_id=4,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="VBlink / Dragon Fury",
            name="Ocean King 3: Monster Awaken",
            table_fingerprint="vblink_ocean_king_3_bet5",
            room_name="Main Hall",
            default_bet=5.0,
            window_title_hints=("VBlink", "Dragon Fury", "Ocean King"),
            table_id=5,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
    ],
    "Ultra Thunder (Ultra Panda)": [
        GameProfile(
            platform="Ultra Thunder (Ultra Panda)",
            name="Lucky Fishing",
            table_fingerprint="ultra_thunder_lucky_fishing_bet5",
            room_name="Beginner Room",
            default_bet=5.0,
            window_title_hints=("Ultra Thunder", "Ultra Panda", "UltraPanda", "Lucky Fishing"),
            table_id=1,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="Ultra Thunder (Ultra Panda)",
            name="Sea World",
            table_fingerprint="ultra_thunder_sea_world_bet5",
            room_name="Main Room",
            default_bet=5.0,
            window_title_hints=("Ultra Thunder", "Ultra Panda", "UltraPanda", "Sea World"),
            table_id=2,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="Ultra Thunder (Ultra Panda)",
            name="Lobster Monster",
            table_fingerprint="ultra_thunder_lobster_monster_bet5",
            room_name="Feature Room",
            default_bet=5.0,
            window_title_hints=("Ultra Thunder", "Ultra Panda", "UltraPanda", "Lobster Monster"),
            table_id=3,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="Ultra Thunder (Ultra Panda)",
            name="Crab King",
            table_fingerprint="ultra_thunder_crab_king_bet5",
            room_name="Crab Hall",
            default_bet=5.0,
            window_title_hints=("Ultra Thunder", "Ultra Panda", "UltraPanda", "Crab King"),
            table_id=4,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="Ultra Thunder (Ultra Panda)",
            name="Crab Avengers",
            table_fingerprint="ultra_thunder_crab_avengers_bet5",
            room_name="Crab Hall",
            default_bet=5.0,
            window_title_hints=("Ultra Thunder", "Ultra Panda", "UltraPanda", "Crab Avengers"),
            table_id=5,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
    ],
    "Golden Dragon": [
        GameProfile(
            platform="Golden Dragon",
            name="Fortune King Jackpot",
            table_fingerprint="golden_dragon_fortune_king_jackpot",
            room_name="Jackpot Room",
            default_bet=5.0,
            window_title_hints=(
                "Fortune King Jackpot",
                "Fortune King",
                "Golden Dragon",
                "GoldenDragon",
                "GD City",
            ),
            table_id=1,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
            hud_layout="golden_dragon_fkj",
            ocr_mask_mode="gold",
            decimal_credit_scale=True,
        ),
        GameProfile(
            platform="Golden Dragon",
            name="Golden Ocean",
            table_fingerprint="golden_dragon_golden_ocean_bet5",
            room_name="Newbie Room",
            default_bet=5.0,
            window_title_hints=("Golden Dragon", "GoldenDragon", "GD City", "Golden Ocean"),
            table_id=2,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
            hud_layout="golden_dragon_fkj",
            ocr_mask_mode="gold",
            decimal_credit_scale=True,
        ),
        GameProfile(
            platform="Golden Dragon",
            name="Thunder Dragon Deluxe",
            table_fingerprint="golden_dragon_thunder_dragon_deluxe_bet5",
            room_name="Dragon Hall",
            default_bet=5.0,
            window_title_hints=("Golden Dragon", "GoldenDragon", "Thunder Dragon"),
            table_id=3,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
            hud_layout="golden_dragon_fkj",
            ocr_mask_mode="gold",
            decimal_credit_scale=True,
        ),
        GameProfile(
            platform="Golden Dragon",
            name="King of Crab",
            table_fingerprint="golden_dragon_king_of_crab_bet5",
            room_name="Main Room",
            default_bet=5.0,
            window_title_hints=("Golden Dragon", "GoldenDragon", "King of Crab"),
            table_id=4,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
            hud_layout="golden_dragon_fkj",
            ocr_mask_mode="gold",
            decimal_credit_scale=True,
        ),
        GameProfile(
            platform="Golden Dragon",
            name="Dinosaur Party",
            table_fingerprint="golden_dragon_dinosaur_party_bet5",
            room_name="Main Room",
            default_bet=5.0,
            window_title_hints=("Golden Dragon", "GoldenDragon", "Dinosaur Party"),
            table_id=5,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
            hud_layout="golden_dragon_fkj",
            ocr_mask_mode="gold",
            decimal_credit_scale=True,
        ),
        GameProfile(
            platform="Golden Dragon",
            name="Zombie Awaken",
            table_fingerprint="golden_dragon_zombie_awaken_bet5",
            room_name="Feature Room",
            default_bet=5.0,
            window_title_hints=("Golden Dragon", "GoldenDragon", "Zombie Awaken"),
            table_id=6,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
            hud_layout="golden_dragon_fkj",
            ocr_mask_mode="gold",
            decimal_credit_scale=True,
        ),
        GameProfile(
            platform="Golden Dragon",
            name="Circus",
            table_fingerprint="golden_dragon_circus_bet5",
            room_name="Main Room",
            default_bet=5.0,
            window_title_hints=("Golden Dragon", "GoldenDragon", "Circus"),
            table_id=7,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
            hud_layout="golden_dragon_fkj",
            ocr_mask_mode="gold",
            decimal_credit_scale=True,
        ),
    ],
    "Orion Stars": [
        GameProfile(
            platform="Orion Stars",
            name="Tiger Strike",
            table_fingerprint="orion_stars_tiger_strike_bet5",
            room_name="Beginner Room",
            default_bet=5.0,
            window_title_hints=("Orion Stars", "OrionStars", "Tiger Strike"),
            table_id=1,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="Orion Stars",
            name="Kraken Strike",
            table_fingerprint="orion_stars_kraken_strike_bet5",
            room_name="Main Room",
            default_bet=5.0,
            window_title_hints=("Orion Stars", "OrionStars", "Kraken Strike"),
            table_id=2,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="Orion Stars",
            name="Kirin Strike",
            table_fingerprint="orion_stars_kirin_strike_bet5",
            room_name="Main Room",
            default_bet=5.0,
            window_title_hints=("Orion Stars", "OrionStars", "Kirin Strike"),
            table_id=3,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="Orion Stars",
            name="Phoenix Strike",
            table_fingerprint="orion_stars_phoenix_strike_bet5",
            room_name="Main Room",
            default_bet=5.0,
            window_title_hints=("Orion Stars", "OrionStars", "Phoenix Strike"),
            table_id=4,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="Orion Stars",
            name="Octopus King's Revenge",
            table_fingerprint="orion_stars_octopus_kings_revenge_bet5",
            room_name="Boss Hall",
            default_bet=5.0,
            window_title_hints=("Orion Stars", "OrionStars", "Octopus"),
            table_id=5,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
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
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="Fire Kirin",
            name="Fire Kirin: Golden Toad",
            table_fingerprint="fire_kirin_golden_toad_bet10",
            room_name="Main Room",
            default_bet=10.0,
            window_title_hints=("Fire Kirin", "FireKirin", "Golden Toad"),
            table_id=2,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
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
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="Game Vault",
            name="Game Vault: Crab King",
            table_fingerprint="game_vault_crab_king_bet10",
            room_name="Main Room",
            default_bet=10.0,
            window_title_hints=("Game Vault", "GameVault", "Crab King"),
            table_id=2,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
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
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
        GameProfile(
            platform="Juwa",
            name="Juwa: Ocean King",
            table_fingerprint="juwa_ocean_king_bet10",
            room_name="Main Room",
            default_bet=10.0,
            window_title_hints=("Juwa", "Juwa 777", "Juwa777", "Ocean King"),
            table_id=2,
            min_bet=5.0,
            max_bet=200.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
        ),
    ],
}


def get_default_profile() -> GameProfile:
    """Return the default VBlink / Dragon Fury Golden Toad Newbie Bet 5 profile."""
    return PLATFORM_PROFILES["VBlink / Dragon Fury"][0]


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
