"""Universal 5-archetype fish-table engagement policy (zero sibling imports).

All monetary thresholds and bets are strictly in raw Entries (100 Entries = $1.00).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping

from policy.vulture import VultureEvaluator


class TableArchetype(str, Enum):
    """Five universal arcade fish-table behavioral archetypes."""

    PROGRESSIVE_JACKPOT_BOSS = "progressive_jackpot_boss"
    FEATURE_CRAB_WEAPON = "feature_crab_weapon"
    CHAIN_AND_VORTEX = "chain_and_vortex"
    MEGA_BOSS_RAID = "mega_boss_raid"
    SCHOOLING_FARM = "schooling_farm"

    @property
    def short_label(self) -> str:
        """Compact HUD badge code for the archetype."""
        return _SHORT_LABELS[self]


_SHORT_LABELS: dict[TableArchetype, str] = {
    TableArchetype.PROGRESSIVE_JACKPOT_BOSS: "BOSS",
    TableArchetype.FEATURE_CRAB_WEAPON: "CRAB",
    TableArchetype.CHAIN_AND_VORTEX: "CHAIN",
    TableArchetype.MEGA_BOSS_RAID: "RAID",
    TableArchetype.SCHOOLING_FARM: "FARM",
}


@dataclass(frozen=True)
class ArchetypeRule:
    """Engagement parameters for a single universal fish-table archetype."""

    archetype: TableArchetype
    max_bullets_per_target: int
    soften_seconds: float
    base_bet_entries: float
    vulture_bet_entries: float
    display_code: str
    max_exit_timer_seconds: float = 18.0


@dataclass(frozen=True)
class EngageObservation:
    """Point-in-time target & session context evaluated before every shot."""

    target_id: int
    seconds_alive: float = 0.0
    current_balance_entries: float = 2000.0
    cusum_phase: str = "NEUTRAL"
    cusum_multiplier: float = 1.0
    free_aoe_weapon_active: bool = False
    cluster_size: int = 1
    is_boss_target: bool = False
    table_name: str = ""
    weapon_switching_enabled: bool = True
    external_damage_score: float = 0.0
    time_to_exit_s: float | None = None
    estimated_ttk_s: float | None = None


@dataclass(frozen=True)
class EngageDecision:
    """Fail-closed per-shot engagement decision returned by ``UniversalTablePolicy``."""

    allow_fire: bool
    desired_bet_entries: float
    archetype: TableArchetype
    effective_label: str
    reason: str
    bullets_fired_on_target: int = 0
    max_bullets_for_target: int = 0
    recovery_active: bool = False
    vulture_active: bool = False
    free_aoe_active: bool = False


DEFAULT_ARCHETYPE_RULES: dict[TableArchetype, ArchetypeRule] = {
    TableArchetype.PROGRESSIVE_JACKPOT_BOSS: ArchetypeRule(
        archetype=TableArchetype.PROGRESSIVE_JACKPOT_BOSS,
        max_bullets_per_target=12,
        soften_seconds=7.5,
        base_bet_entries=5.0,
        vulture_bet_entries=15.0,
        display_code="BOSS",
        max_exit_timer_seconds=22.0,
    ),
    TableArchetype.FEATURE_CRAB_WEAPON: ArchetypeRule(
        archetype=TableArchetype.FEATURE_CRAB_WEAPON,
        max_bullets_per_target=10,
        soften_seconds=2.0,
        base_bet_entries=5.0,
        vulture_bet_entries=10.0,
        display_code="CRAB",
        max_exit_timer_seconds=16.0,
    ),
    TableArchetype.CHAIN_AND_VORTEX: ArchetypeRule(
        archetype=TableArchetype.CHAIN_AND_VORTEX,
        max_bullets_per_target=8,
        soften_seconds=1.0,
        base_bet_entries=5.0,
        vulture_bet_entries=10.0,
        display_code="CHAIN",
        max_exit_timer_seconds=14.0,
    ),
    TableArchetype.MEGA_BOSS_RAID: ArchetypeRule(
        archetype=TableArchetype.MEGA_BOSS_RAID,
        max_bullets_per_target=15,
        soften_seconds=9.0,
        base_bet_entries=5.0,
        vulture_bet_entries=15.0,
        display_code="RAID",
        max_exit_timer_seconds=28.0,
    ),
    TableArchetype.SCHOOLING_FARM: ArchetypeRule(
        archetype=TableArchetype.SCHOOLING_FARM,
        max_bullets_per_target=4,
        soften_seconds=0.0,
        base_bet_entries=5.0,
        vulture_bet_entries=5.0,
        display_code="FARM",
        max_exit_timer_seconds=12.0,
    ),
}


# Priority-ordered keyword patterns for deterministic 2026 table classification.
_CLASSIFICATION_PATTERNS: tuple[tuple[TableArchetype, tuple[str, ...]], ...] = (
    (
        TableArchetype.FEATURE_CRAB_WEAPON,
        (
            "crab",
            "lobster",
            "drill",
            "laser",
            "bomb",
        ),
    ),
    (
        TableArchetype.MEGA_BOSS_RAID,
        (
            "king kong",
            "rampage",
            "kraken",
            "octopus",
            "ocean king",
            "monster awaken",
            "mega boss",
            "raid",
            "leviathan",
        ),
    ),
    (
        TableArchetype.CHAIN_AND_VORTEX,
        (
            "vortex",
            "chain",
            "lightning",
            "kirin storm",
            "storm",
            "circus",
            "zombie",
            "dinosaur",
            "thunder dragon",
        ),
    ),
    (
        TableArchetype.PROGRESSIVE_JACKPOT_BOSS,
        (
            "fortune king",
            "golden toad",
            "fortune kings",
            "dragon fury",
            "tiger strike",
            "kirin strike",
            "phoenix strike",
            "golden dragon",
            "dragon king",
            "dragon master",
            "jackpot",
            "toad",
            "phoenix",
            "kirin",
            "dragon",
        ),
    ),
    (
        TableArchetype.SCHOOLING_FARM,
        (
            "lucky fishing",
            "sea world",
            "golden ocean",
            "fish hunter",
            "school",
            "farm",
        ),
    ),
)


def _resolve_json_path(path: str | Path) -> Path:
    """Resolve a relative config path directly, via sys._MEIPASS, or from repo root."""
    candidate = Path(path)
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


def _coerce_archetype(value: TableArchetype | str) -> TableArchetype:
    if isinstance(value, TableArchetype):
        return value
    raw = str(value).strip().lower()
    for member in TableArchetype:
        if raw == member.value or raw == member.name.lower() or raw == member.short_label.lower():
            return member
    raise ValueError(f"Unknown TableArchetype: {value!r}")


class UniversalTablePolicy:
    """Stateful 5-archetype target engagement, bullet-cap, recovery, and AOE override policy."""

    def __init__(
        self,
        config_path: str | Path | None = "config/universal_fish_tables.json",
        *,
        active_archetype: TableArchetype | str = TableArchetype.SCHOOLING_FARM,
    ) -> None:
        self.initial_bankroll_entries: float = 2000.0
        self.min_bet_entries: float = 5.0
        self.max_room_bet_entries: float = 200.0
        self.hard_stop_loss_entries: float = 1000.0
        self.trailing_profit_activation_entries: float = 3500.0
        self.trailing_floor_drop_percent: float = 20.0
        self.recovery_mode_threshold_entries: float = 1500.0
        self.surplus_unlock_threshold_entries: float = 6000.0
        self.enforce_guardrails: bool = True
        self._rules: dict[TableArchetype, ArchetypeRule] = dict(DEFAULT_ARCHETYPE_RULES)

        if config_path is not None:
            resolved = _resolve_json_path(config_path)
            if resolved.is_file():
                self._load_config(resolved)

        self.active_archetype: TableArchetype = _coerce_archetype(active_archetype)
        self._bullets_by_target: dict[int, int] = {}
        self._vulture_evaluator = VultureEvaluator()

    def _load_config(self, path: Path) -> None:
        raw_text = path.read_text(encoding="utf-8")
        if "apex" in raw_text.lower():
            raise ValueError(f"Banned token 'Apex' detected in {path}")
        payload = json.loads(raw_text)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Expected JSON object in {path}")

        def _f(key: str, default: float) -> float:
            val = payload.get(key, default)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Config key {key!r} must be numeric, got {val!r}")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Config key {key!r} must be finite, got {val!r}")
            return fval

        self.initial_bankroll_entries = _f("initial_bankroll_entries", self.initial_bankroll_entries)
        self.min_bet_entries = _f("min_bet_entries", self.min_bet_entries)
        self.max_room_bet_entries = _f("max_room_bet_entries", self.max_room_bet_entries)
        self.hard_stop_loss_entries = _f("hard_stop_loss_entries", self.hard_stop_loss_entries)
        self.trailing_profit_activation_entries = _f(
            "trailing_profit_activation_entries",
            self.trailing_profit_activation_entries,
        )
        self.trailing_floor_drop_percent = _f(
            "trailing_floor_drop_percent",
            self.trailing_floor_drop_percent,
        )
        self.recovery_mode_threshold_entries = _f(
            "recovery_mode_threshold_entries",
            self.recovery_mode_threshold_entries,
        )
        self.surplus_unlock_threshold_entries = _f(
            "surplus_unlock_threshold_entries",
            self.surplus_unlock_threshold_entries,
        )
        enforce = payload.get("enforce_guardrails", self.enforce_guardrails)
        if not isinstance(enforce, bool):
            raise ValueError(f"'enforce_guardrails' must be bool, got {enforce!r}")
        self.enforce_guardrails = enforce

        raw_archetypes = payload.get("archetypes")
        if isinstance(raw_archetypes, Mapping):
            for arch_key, spec in raw_archetypes.items():
                if not isinstance(spec, Mapping):
                    continue
                archetype = _coerce_archetype(arch_key)
                base_rule = DEFAULT_ARCHETYPE_RULES[archetype]
                max_bullets = int(spec.get("max_bullets_per_target", base_rule.max_bullets_per_target))
                if max_bullets < 1:
                    raise ValueError(f"max_bullets_per_target must be >= 1 for {arch_key!r}")
                soften_s = float(spec.get("soften_seconds", base_rule.soften_seconds))
                base_bet = float(spec.get("base_bet_entries", base_rule.base_bet_entries))
                vulture_bet = float(spec.get("vulture_bet_entries", base_rule.vulture_bet_entries))
                display_code = str(spec.get("display_code", base_rule.display_code)).strip().upper()
                max_exit_s = float(spec.get("max_exit_timer_seconds", base_rule.max_exit_timer_seconds))
                self._rules[archetype] = ArchetypeRule(
                    archetype=archetype,
                    max_bullets_per_target=max_bullets,
                    soften_seconds=max(0.0, soften_s),
                    base_bet_entries=max(self.min_bet_entries, base_bet),
                    vulture_bet_entries=max(self.min_bet_entries, vulture_bet),
                    display_code=display_code or archetype.short_label,
                    max_exit_timer_seconds=max(0.0, max_exit_s),
                )

    @staticmethod
    def classify_table(table_name: str) -> TableArchetype:
        """Deterministically classify a game/table name into one of the 5 universal archetypes."""
        normalized = " ".join(str(table_name or "").strip().lower().replace("_", " ").split())
        if not normalized:
            return TableArchetype.SCHOOLING_FARM
        for archetype, keywords in _CLASSIFICATION_PATTERNS:
            for kw in keywords:
                if kw in normalized:
                    return archetype
        return TableArchetype.SCHOOLING_FARM

    def get_rule(self, archetype: TableArchetype | str) -> ArchetypeRule:
        """Return the active ``ArchetypeRule`` for a given archetype."""
        resolved = _coerce_archetype(archetype)
        return self._rules[resolved]

    def bullets_fired(self, target_id: int) -> int:
        """Return how many bullets have already been recorded against ``target_id``."""
        return self._bullets_by_target.get(int(target_id), 0)

    def record_bullet_fired(self, target_id: int) -> int:
        """Increment and return the bullet counter for ``target_id``."""
        tid = int(target_id)
        updated = self._bullets_by_target.get(tid, 0) + 1
        self._bullets_by_target[tid] = updated
        return updated

    def reset_target(self, target_id: int) -> None:
        """Clear bullet-cap tracking state for a single ``target_id``."""
        self._bullets_by_target.pop(int(target_id), None)

    def prune_stale_targets(self, active_target_ids: Iterable[int]) -> None:
        """Drop bullet counts for targets that are no longer present in the playfield."""
        active = {int(tid) for tid in active_target_ids}
        stale = [tid for tid in self._bullets_by_target if tid not in active]
        for tid in stale:
            del self._bullets_by_target[tid]

    def resolve_effective_label(
        self,
        *,
        archetype: TableArchetype | str | None = None,
        current_balance_entries: float,
        cusum_phase: str = "NEUTRAL",
        free_aoe_weapon_active: bool = False,
    ) -> str:
        """Compute the compact HUD archetype badge (`BOSS`, `CRAB`, `CHAIN`, `RAID`, `FARM`, `RECOVERY`, `FREE_AOE`)."""
        if free_aoe_weapon_active:
            return "FREE_AOE"
        if (
            float(current_balance_entries) < self.recovery_mode_threshold_entries
            or str(cusum_phase).strip().upper() == "COLD"
        ):
            return "RECOVERY"
        arch = _coerce_archetype(archetype) if archetype is not None else self.active_archetype
        return self.get_rule(arch).display_code

    def evaluate_target(
        self,
        observation: EngageObservation,
        *,
        archetype: TableArchetype | str | None = None,
    ) -> EngageDecision:
        """Evaluate whether to engage a target and compute desired raw Entries bet."""
        if archetype is not None:
            base_archetype = _coerce_archetype(archetype)
        elif observation.table_name:
            base_archetype = self.classify_table(observation.table_name)
        else:
            base_archetype = self.active_archetype

        bal = float(observation.current_balance_entries)
        phase_upper = str(observation.cusum_phase or "NEUTRAL").strip().upper()
        seconds_alive = max(0.0, float(observation.seconds_alive))
        fired = self.bullets_fired(observation.target_id)

        # 1. Free AOE weapon override: ignores exit timer, bullet cap, and fires at 0.0 cost.
        if observation.free_aoe_weapon_active and observation.weapon_switching_enabled:
            rule = self.get_rule(base_archetype)
            return EngageDecision(
                allow_fire=True,
                desired_bet_entries=0.0,
                archetype=base_archetype,
                effective_label="FREE_AOE",
                reason="FREE_AOE_WEAPON_ACTIVE",
                bullets_fired_on_target=fired,
                max_bullets_for_target=rule.max_bullets_per_target,
                recovery_active=False,
                vulture_active=False,
                free_aoe_active=True,
            )

        # 2. Recovery / COLD clamping: force schooling_farm (5 Entries, max 4 bullets).
        recovery_active = (
            (not math.isfinite(bal))
            or bal < self.recovery_mode_threshold_entries
            or phase_upper == "COLD"
        )
        effective_archetype = (
            TableArchetype.SCHOOLING_FARM if recovery_active else base_archetype
        )
        rule = self.get_rule(effective_archetype)
        effective_label = "RECOVERY" if recovery_active else rule.display_code

        # 3. Per-target bullet cap enforcement.
        if fired >= rule.max_bullets_per_target:
            return EngageDecision(
                allow_fire=False,
                desired_bet_entries=0.0,
                archetype=effective_archetype,
                effective_label=effective_label,
                reason="TARGET_BULLET_CAP_REACHED",
                bullets_fired_on_target=fired,
                max_bullets_for_target=rule.max_bullets_per_target,
                recovery_active=recovery_active,
            )

        # 4. Target exit timer guard (ignored when free_aoe_weapon_active=True above).
        if rule.max_exit_timer_seconds > 0.0 and seconds_alive > rule.max_exit_timer_seconds:
            return EngageDecision(
                allow_fire=False,
                desired_bet_entries=0.0,
                archetype=effective_archetype,
                effective_label=effective_label,
                reason="TARGET_EXIT_TIMER_EXPIRED",
                bullets_fired_on_target=fired,
                max_bullets_for_target=rule.max_bullets_per_target,
                recovery_active=recovery_active,
            )

        # 4b. Geometric Time-to-Exit (TTE) vs. Estimated Time to Kill (ETK) sunk-cost cutoff.
        if (
            observation.time_to_exit_s is not None
            and observation.estimated_ttk_s is not None
            and math.isfinite(float(observation.time_to_exit_s))
            and math.isfinite(float(observation.estimated_ttk_s))
            and float(observation.estimated_ttk_s) > float(observation.time_to_exit_s) * 0.85
        ):
            return EngageDecision(
                allow_fire=False,
                desired_bet_entries=0.0,
                archetype=effective_archetype,
                effective_label=effective_label,
                reason="ETK_EXCEEDS_TIME_TO_EXIT",
                bullets_fired_on_target=fired,
                max_bullets_for_target=rule.max_bullets_per_target,
                recovery_active=recovery_active,
            )

        # 5. Soften timer & evidence-based vulture escalation (clamped to schooling_farm 5 Entries
        #    in recovery or locked to fixed base cannon when weapon_switching_enabled is False).
        if recovery_active:
            desired_bet = rule.base_bet_entries
            vulture_active = False
            reason = (
                "RECOVERY_BALANCE_CLAMP"
                if bal < self.recovery_mode_threshold_entries
                else "RECOVERY_COLD_PHASE_CLAMP"
            )
        elif not observation.weapon_switching_enabled:
            desired_bet = rule.base_bet_entries
            vulture_active = False
            reason = "FIXED_WEAPON_ENGAGE"
        else:
            vulture_signal = self._vulture_evaluator.evaluate(
                seconds_alive=seconds_alive,
                soften_seconds=rule.soften_seconds,
                external_damage_score=observation.external_damage_score,
            )
            if vulture_signal.is_softened:
                desired_bet = rule.vulture_bet_entries
                vulture_active = rule.vulture_bet_entries > rule.base_bet_entries
                if bal >= self.surplus_unlock_threshold_entries and phase_upper == "HOT":
                    mult = max(1.0, min(1.5, float(observation.cusum_multiplier)))
                    desired_bet = min(self.max_room_bet_entries, desired_bet * mult)
                    reason = "SURPLUS_HOT_VULTURE"
                elif vulture_active and vulture_signal.reason == "RIVAL_DAMAGE_CONFIRMED":
                    reason = "RIVAL_DAMAGE_VULTURE"
                elif vulture_active:
                    reason = "VULTURE_ENGAGE"
                else:
                    reason = "SCHOOLING_ENGAGE"
            else:
                desired_bet = rule.base_bet_entries
                vulture_active = False
                reason = "SOFTEN_CHIP"

        desired_bet = max(self.min_bet_entries, min(self.max_room_bet_entries, desired_bet))
        return EngageDecision(
            allow_fire=True,
            desired_bet_entries=desired_bet,
            archetype=effective_archetype,
            effective_label=effective_label,
            reason=reason,
            bullets_fired_on_target=fired,
            max_bullets_for_target=rule.max_bullets_per_target,
            recovery_active=recovery_active,
            vulture_active=vulture_active,
            free_aoe_active=False,
        )
