"""Unit and integration tests for the 5 Universal Table Archetypes, 2026 roster, and guardrails."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pytest

from budget.policy import BudgetPolicyEngine, DEFAULT_ALLOWED_BETS
from config.profiles import GameProfile, PLATFORM_PROFILES, get_default_profile
from harness.app_gui import JoeFishApp, _resolve_config_path
from harness.live_loop import ContinuousSessionRunner
from harness.types import BalanceRead, TargetState
from policy.archetypes import (
    ArchetypeRule,
    EngageDecision,
    EngageObservation,
    TableArchetype,
    UniversalTablePolicy,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
UNIVERSAL_CFG = REPO_ROOT / "config" / "universal_fish_tables.json"


def test_universal_fish_tables_json_schema_and_rules() -> None:
    raw_text = UNIVERSAL_CFG.read_text(encoding="utf-8")
    assert "apex" not in raw_text.lower()
    data = json.loads(raw_text)

    assert data["initial_bankroll_entries"] == 2000.0
    assert data["min_bet_entries"] == 5.0
    assert data["max_room_bet_entries"] == 200.0
    assert data["hard_stop_loss_entries"] == 1000.0
    assert data["trailing_profit_activation_entries"] == 3500.0
    assert data["trailing_floor_drop_percent"] == 20.0
    assert data["recovery_mode_threshold_entries"] == 1500.0
    assert data["surplus_unlock_threshold_entries"] == 6000.0
    assert data["enforce_guardrails"] is True

    policy = UniversalTablePolicy(config_path=UNIVERSAL_CFG)
    expected = {
        TableArchetype.PROGRESSIVE_JACKPOT_BOSS: (12, 7.5, 5.0, 15.0, "BOSS"),
        TableArchetype.FEATURE_CRAB_WEAPON: (10, 2.0, 5.0, 10.0, "CRAB"),
        TableArchetype.CHAIN_AND_VORTEX: (8, 1.0, 5.0, 10.0, "CHAIN"),
        TableArchetype.MEGA_BOSS_RAID: (15, 9.0, 5.0, 15.0, "RAID"),
        TableArchetype.SCHOOLING_FARM: (4, 0.0, 5.0, 5.0, "FARM"),
    }
    for arch, (cap, soften, base_bet, vulture_bet, code) in expected.items():
        rule = policy.get_rule(arch)
        assert isinstance(rule, ArchetypeRule)
        assert rule.max_bullets_per_target == cap
        assert rule.soften_seconds == pytest.approx(soften)
        assert rule.base_bet_entries == pytest.approx(base_bet)
        assert rule.vulture_bet_entries == pytest.approx(vulture_bet)
        assert rule.display_code == code


def test_2026_platform_roster_and_allowed_bets() -> None:
    expected_platforms = {
        "VBlink / Dragon Fury",
        "Ultra Thunder (Ultra Panda)",
        "Golden Dragon",
        "Orion Stars",
        "Fire Kirin",
        "Game Vault",
        "Juwa",
    }
    assert set(PLATFORM_PROFILES.keys()) == expected_platforms

    by_platform = {
        platform: {p.name for p in profiles}
        for platform, profiles in PLATFORM_PROFILES.items()
    }
    assert {
        "Fortune Kings",
        "Dragon Fury: Golden Toad",
        "King Kong's Rampage",
        "Kirin Storm",
    }.issubset(by_platform["VBlink / Dragon Fury"])
    assert {
        "Lucky Fishing",
        "Sea World",
        "Lobster Monster",
        "Crab King",
        "Crab Avengers",
    }.issubset(by_platform["Ultra Thunder (Ultra Panda)"])
    assert {
        "Golden Ocean",
        "Thunder Dragon Deluxe",
        "King of Crab",
        "Dinosaur Party",
        "Zombie Awaken",
        "Circus",
    }.issubset(by_platform["Golden Dragon"])
    assert {
        "Tiger Strike",
        "Kraken Strike",
        "Kirin Strike",
        "Phoenix Strike",
        "Octopus King's Revenge",
    }.issubset(by_platform["Orion Stars"])

    for profiles in PLATFORM_PROFILES.values():
        for prof in profiles:
            assert isinstance(prof, GameProfile)
            assert prof.allowed_bets == DEFAULT_ALLOWED_BETS


@pytest.mark.parametrize(
    "table_name,expected",
    [
        # progressive_jackpot_boss
        ("Dragon Fury: Golden Toad", TableArchetype.PROGRESSIVE_JACKPOT_BOSS),
        ("Fortune Kings", TableArchetype.PROGRESSIVE_JACKPOT_BOSS),
        ("Tiger Strike", TableArchetype.PROGRESSIVE_JACKPOT_BOSS),
        ("Kirin Strike", TableArchetype.PROGRESSIVE_JACKPOT_BOSS),
        ("Phoenix Strike", TableArchetype.PROGRESSIVE_JACKPOT_BOSS),
        # feature_crab_weapon
        ("Lobster Monster", TableArchetype.FEATURE_CRAB_WEAPON),
        ("Crab King", TableArchetype.FEATURE_CRAB_WEAPON),
        ("Crab Avengers", TableArchetype.FEATURE_CRAB_WEAPON),
        ("King of Crab", TableArchetype.FEATURE_CRAB_WEAPON),
        # chain_and_vortex
        ("Kirin Storm", TableArchetype.CHAIN_AND_VORTEX),
        ("Thunder Dragon Deluxe", TableArchetype.CHAIN_AND_VORTEX),
        ("Dinosaur Party", TableArchetype.CHAIN_AND_VORTEX),
        ("Zombie Awaken", TableArchetype.CHAIN_AND_VORTEX),
        ("Circus", TableArchetype.CHAIN_AND_VORTEX),
        # mega_boss_raid
        ("King Kong's Rampage", TableArchetype.MEGA_BOSS_RAID),
        ("Kraken Strike", TableArchetype.MEGA_BOSS_RAID),
        ("Octopus King's Revenge", TableArchetype.MEGA_BOSS_RAID),
        ("Ocean King 3: Monster Awaken", TableArchetype.MEGA_BOSS_RAID),
        # schooling_farm
        ("Lucky Fishing", TableArchetype.SCHOOLING_FARM),
        ("Sea World", TableArchetype.SCHOOLING_FARM),
        ("Golden Ocean", TableArchetype.SCHOOLING_FARM),
        ("Unknown New Table", TableArchetype.SCHOOLING_FARM),
    ],
)
def test_classify_table_across_all_five_archetypes(
    table_name: str, expected: TableArchetype
) -> None:
    assert UniversalTablePolicy.classify_table(table_name) == expected


def test_recovery_clamping_below_1500_entries_and_cold_phase() -> None:
    policy = UniversalTablePolicy(config_path=UNIVERSAL_CFG)

    # Low balance (< 1500 Entries) forces schooling_farm (5 Entries, max 4 bullets) even on a softened boss
    low_bal = policy.evaluate_target(
        EngageObservation(
            target_id=101,
            seconds_alive=10.0,
            current_balance_entries=1499.0,
            cusum_phase="HOT",
            table_name="Dragon Fury: Golden Toad",
        )
    )
    assert isinstance(low_bal, EngageDecision)
    assert low_bal.allow_fire is True
    assert low_bal.recovery_active is True
    assert low_bal.archetype == TableArchetype.SCHOOLING_FARM
    assert low_bal.effective_label == "RECOVERY"
    assert low_bal.desired_bet_entries == 5.0
    assert low_bal.max_bullets_for_target == 4

    # COLD CUSUM phase forces schooling_farm even with ample balance
    cold = policy.evaluate_target(
        EngageObservation(
            target_id=102,
            seconds_alive=10.0,
            current_balance_entries=3000.0,
            cusum_phase="COLD",
            table_name="King Kong's Rampage",
        )
    )
    assert cold.allow_fire is True
    assert cold.recovery_active is True
    assert cold.archetype == TableArchetype.SCHOOLING_FARM
    assert cold.effective_label == "RECOVERY"
    assert cold.desired_bet_entries == 5.0
    assert cold.max_bullets_for_target == 4


def test_bullet_caps_soften_timers_reset_and_free_aoe_override() -> None:
    policy = UniversalTablePolicy(config_path=UNIVERSAL_CFG)

    # Boss target: 5 Entries during soften (<7.5s), 15 Entries after soften (>=7.5s), capped at 12 bullets
    chip = policy.evaluate_target(
        EngageObservation(
            target_id=7,
            seconds_alive=3.0,
            current_balance_entries=2000.0,
            cusum_phase="NEUTRAL",
            table_name="Dragon Fury: Golden Toad",
        )
    )
    assert chip.allow_fire is True
    assert chip.desired_bet_entries == 5.0
    assert chip.vulture_active is False

    vulture = policy.evaluate_target(
        EngageObservation(
            target_id=7,
            seconds_alive=8.0,
            current_balance_entries=2000.0,
            cusum_phase="NEUTRAL",
            table_name="Dragon Fury: Golden Toad",
        )
    )
    assert vulture.allow_fire is True
    assert vulture.desired_bet_entries == 15.0
    assert vulture.vulture_active is True
    assert vulture.effective_label == "BOSS"

    for _ in range(12):
        policy.record_bullet_fired(7)
    blocked_boss = policy.evaluate_target(
        EngageObservation(
            target_id=7,
            seconds_alive=8.5,
            current_balance_entries=2000.0,
            table_name="Dragon Fury: Golden Toad",
        )
    )
    assert blocked_boss.allow_fire is False
    assert blocked_boss.reason == "TARGET_BULLET_CAP_REACHED"
    assert blocked_boss.bullets_fired_on_target == 12

    # Resetting target clears its bullet count cleanly
    policy.reset_target(7)
    assert policy.bullets_fired(7) == 0

    # Schooling farm capped strictly at 4 bullets
    for _ in range(4):
        policy.record_bullet_fired(88)
    blocked_farm = policy.evaluate_target(
        EngageObservation(
            target_id=88,
            seconds_alive=1.0,
            current_balance_entries=2500.0,
            table_name="Lucky Fishing",
        )
    )
    assert blocked_farm.allow_fire is False
    assert blocked_farm.reason == "TARGET_BULLET_CAP_REACHED"
    assert blocked_farm.max_bullets_for_target == 4

    # Free AOE weapon override ignores exit timer & bullet cap and fires at 0.0 cost
    aoe = policy.evaluate_target(
        EngageObservation(
            target_id=88,
            seconds_alive=999.0,
            current_balance_entries=1200.0,
            cusum_phase="COLD",
            free_aoe_weapon_active=True,
            cluster_size=9,
            table_name="Lucky Fishing",
        )
    )
    assert aoe.allow_fire is True
    assert aoe.free_aoe_active is True
    assert aoe.desired_bet_entries == 0.0
    assert aoe.effective_label == "FREE_AOE"
    assert aoe.reason == "FREE_AOE_WEAPON_ACTIVE"


def test_budget_policy_trailing_profit_floor_hard_stop_and_bet_snapping() -> None:
    # Guardrails enabled: 2000 initial, 1000 hard stop-loss, 3500 trailing activation (20% drop)
    engine = BudgetPolicyEngine(
        anchor_balance=2000.0,
        base_bet=5.0,
        target_profit=5000.0,
        max_drawdown_percent=100.0,
        allowed_bets=DEFAULT_ALLOWED_BETS,
        enforce_guardrails=True,
        hard_stop_loss_balance=1000.0,
        trailing_activation_balance=3500.0,
        trailing_drop_percent=20.0,
    )

    # Below 3500 activation -> trailing floor not yet armed
    d1 = engine.evaluate(3400.0, desired_bet=15.0)
    assert d1.allow_fire is True
    assert d1.stake == 15.0
    assert engine.trailing_floor_armed is False
    assert engine.trailing_profit_floor is None

    # Crossing 3500 -> peak 4000 arms 20% trailing floor at 3200.0
    d2 = engine.evaluate(4000.0, desired_bet=17.0)  # snaps 17.0 -> closest allowed step 15.0
    assert d2.allow_fire is True
    assert d2.stake == 15.0
    assert d2.stake in DEFAULT_ALLOWED_BETS
    assert engine.trailing_floor_armed is True
    assert engine.trailing_profit_floor == pytest.approx(3200.0)

    # Pullback above floor (3300 > 3200) keeps firing and snaps 23.0 -> 25.0
    d3 = engine.evaluate(3300.0, desired_bet=23.0)
    assert d3.allow_fire is True
    assert d3.stake == 25.0

    # Dropping to/below 3200 triggers TRAILING_PROFIT_FLOOR_HIT
    d4 = engine.evaluate(3200.0, desired_bet=15.0)
    assert d4.allow_fire is False
    assert d4.reason == "TRAILING_PROFIT_FLOOR_HIT"

    # Hard stop-loss check on fresh engine
    stop_engine = BudgetPolicyEngine(
        anchor_balance=2000.0,
        base_bet=5.0,
        target_profit=4000.0,
        max_drawdown_percent=100.0,
        allowed_bets=DEFAULT_ALLOWED_BETS,
        enforce_guardrails=True,
        hard_stop_loss_balance=1000.0,
        trailing_activation_balance=3500.0,
        trailing_drop_percent=20.0,
    )
    assert stop_engine.evaluate(1000.0).reason == "HARD_STOP_LOSS_BREACHED"

    # With enforce_guardrails=False, neither hard stop nor trailing profit floor halts run-until-goal
    unconditional = BudgetPolicyEngine(
        anchor_balance=2000.0,
        base_bet=5.0,
        target_profit=5000.0,
        max_drawdown_percent=100.0,
        allowed_bets=DEFAULT_ALLOWED_BETS,
        enforce_guardrails=False,
        hard_stop_loss_balance=1000.0,
        trailing_activation_balance=3500.0,
        trailing_drop_percent=20.0,
    )
    assert unconditional.evaluate(4000.0, desired_bet=15.0).allow_fire is True
    assert unconditional.evaluate(3100.0, desired_bet=15.0).allow_fire is True
    assert unconditional.evaluate(900.0, desired_bet=5.0).allow_fire is True


def test_continuous_runner_archetype_bullet_cap_and_gui_wiring(tmp_path: Path) -> None:
    clicks: list[tuple[float, float]] = []

    class _FakeCapturer:
        backend = "mss"

        def grab(self, region=None):
            return np.zeros((767, 1360, 3), dtype=np.uint8)

        def close(self):
            return None

    class _StaticOcr:
        def read_frame(self, frame, roi, *, timestamp=None, source="ocr"):
            return BalanceRead(
                value=1200.0,  # < 1500 -> triggers RECOVERY (max 4 bullets on single target)
                raw_text="1200",
                confidence=0.95,
                runner_up_margin=0.20,
                abstained=False,
            )

    class _SingleTargetDetector:
        def detect(self, frame, roi, *, timestamp=None):
            return [
                TargetState(
                    target_id=42,
                    x=500.0,
                    y=300.0,
                    vx=0.0,
                    vy=0.0,
                    ev_score=10.0,
                    timestamp=time.monotonic(),
                )
            ]

    runner = ContinuousSessionRunner(
        anchor_balance=1200.0,
        goal_balance=3000.0,
        config_path=REPO_ROOT / "config" / "joefish_v2.json",
        universal_tables_path=UNIVERSAL_CFG,
        profile=get_default_profile(),
        root=REPO_ROOT,
        learned_params_path=tmp_path / "learned.json",
        templates_path=tmp_path / "templates.json",
        boxes_path=tmp_path / "boxes.json",
        journal_path=tmp_path / "session.db",
        history_db_path=tmp_path / "history.db",
        debrief_path=tmp_path / "debrief.md",
        capturer_factory=lambda _dxgi: _FakeCapturer(),
        ocr=_StaticOcr(),
        detector=_SingleTargetDetector(),
        click_fn=lambda x, y: (clicks.append((x, y)) or True),
        enforce_guardrails=True,
        jackpot_ocr_enabled=False,
        max_seconds=1.3,
    )
    runner.start()
    assert runner.join(timeout=5.0)
    snap = runner.get_snapshot()
    assert snap.archetype_label == "RECOVERY"
    # Even over 1.3s (~6+ cadence slots), recovery schooling_farm caps target #42 strictly at <= 4 bullets!
    assert 1 <= len(clicks) <= 4

    # Verify GUI displays ARCH badge, resolves universal config via _resolve_config_path, and has guardrails checkbox
    assert _resolve_config_path("config/universal_fish_tables.json").is_file()
    app = JoeFishApp(
        config_path=REPO_ROOT / "config" / "joefish_v2.json",
        universal_tables_path=UNIVERSAL_CFG,
        boxes_path=tmp_path / "gui_boxes.json",
        templates_path=tmp_path / "gui_templates.json",
    )
    try:
        app.root.update_idletasks()
        assert "ARCH: BOSS" in app.info_text.cget("text")
        assert app.enforce_guardrails_var.get() is True
        dlg = app.open_settings_modal()
        app.root.update_idletasks()
        assert (
            app.guardrails_cb.cget("text")
            == "Enforce Hard Stop-Loss & 20% Trailing Profit Floor"
        )
        dlg.destroy()
    finally:
        app.close()


def test_weapon_switching_toggle_policy_and_turret_clicks(tmp_path: Path) -> None:
    from telemetry.journal import TelemetryJournal
    from vision.box_store import SavedBoxes

    policy = UniversalTablePolicy(config_path=UNIVERSAL_CFG)

    # With weapon_switching_enabled=False, a softened boss stays locked to 5.0 base cannon
    fixed = policy.evaluate_target(
        EngageObservation(
            target_id=77,
            seconds_alive=10.0,
            current_balance_entries=7000.0,
            cusum_phase="HOT",
            cusum_multiplier=1.4,
            free_aoe_weapon_active=True,
            table_name="Dragon Fury: Golden Toad",
            weapon_switching_enabled=False,
        )
    )
    assert fixed.allow_fire is True
    assert fixed.desired_bet_entries == 5.0
    assert fixed.vulture_active is False
    assert fixed.free_aoe_active is False
    assert fixed.reason == "FIXED_WEAPON_ENGAGE"

    # Calibrated bet_up/bet_down stepping clicks emit only when weapon switching is ON
    clicks: list[tuple[float, float]] = []
    boxes = SavedBoxes(
        seat_index=1,
        bet_up_origin=(410, 710),
        bet_down_origin=(270, 710),
    )
    runner = ContinuousSessionRunner(
        anchor_balance=2000.0,
        goal_balance=4000.0,
        config_path=REPO_ROOT / "config" / "joefish_v2.json",
        universal_tables_path=UNIVERSAL_CFG,
        boxes=boxes,
        root=REPO_ROOT,
        learned_params_path=tmp_path / "learned.json",
        templates_path=tmp_path / "templates.json",
        boxes_path=tmp_path / "boxes.json",
        journal_path=tmp_path / "session.db",
        history_db_path=tmp_path / "history.db",
        debrief_path=tmp_path / "debrief.md",
        click_fn=lambda x, y: (clicks.append((x, y)) or True),
        weapon_switching_enabled=True,
    )
    journal = TelemetryJournal(tmp_path / "weapon_test.db")
    try:
        # 5 -> 15 is +2 discrete steps on DEFAULT_ALLOWED_BETS (5, 10, 15, ...)
        new_stake = runner._sync_turret_weapon(
            current_stake=5.0,
            target_stake=15.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
            journal=journal,
        )
        assert new_stake == 15.0
        assert clicks == [(410.0, 710.0), (410.0, 710.0)]

        # Turning weapon switching OFF blocks any further turret stepping clicks
        clicks.clear()
        runner.set_weapon_switching(False)
        assert runner.weapon_switching_enabled is False
        unchanged = runner._sync_turret_weapon(
            current_stake=15.0,
            target_stake=5.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
            journal=journal,
        )
        assert unchanged == 15.0
        assert clicks == []

        # Turning back ON steps 15 -> 5 (-2 clicks on bet_down_origin)
        runner.set_weapon_switching(True)
        stepped_down = runner._sync_turret_weapon(
            current_stake=15.0,
            target_stake=5.0,
            allowed_bets=DEFAULT_ALLOWED_BETS,
            journal=journal,
        )
        assert stepped_down == 5.0
        assert clicks == [(270.0, 710.0), (270.0, 710.0)]
    finally:
        journal.close()


def test_gui_minimize_on_start_and_weapon_switch_button(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = JoeFishApp(
        config_path=REPO_ROOT / "config" / "joefish_v2.json",
        universal_tables_path=UNIVERSAL_CFG,
        boxes_path=tmp_path / "gui_boxes.json",
        templates_path=tmp_path / "gui_templates.json",
    )
    try:
        app.root.update_idletasks()
        assert app.minimize_on_start_var.get() is True
        assert app.weapon_switching_var.get() is True
        assert app.weapon_switch_btn.cget("text") == "WEAPONS:\nON"
        assert "WEAPONS: ON" in app.info_text.cget("text")

        # Toggle weapon switching OFF -> ON via button callback
        assert app.on_weapon_switch_clicked() is False
        assert app.weapon_switching_var.get() is False
        assert app.weapon_switch_btn.cget("text") == "WEAPONS:\nOFF"
        assert "WEAPONS: OFF" in app.info_text.cget("text")

        assert app.on_weapon_switch_clicked() is True
        assert app.weapon_switch_btn.cget("text") == "WEAPONS:\nON"
        assert "WEAPONS: ON" in app.info_text.cget("text")

        # Spy on minimize_window / restore_window and mock ContinuousSessionRunner for fast offline test
        calls: list[str] = []
        monkeypatch.setattr(app, "minimize_window", lambda: calls.append("minimize"))
        monkeypatch.setattr(app, "restore_window", lambda: calls.append("restore"))

        created_runners: list[object] = []

        class _StubRunner:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.running = False
                self.weapon_enabled = bool(kwargs.get("weapon_switching_enabled", True))
                created_runners.append(self)

            @property
            def is_running(self) -> bool:
                return self.running

            def start(self) -> None:
                self.running = True

            def stop(self, reason: str = "MANUAL_STOP", join_timeout: float = 3.0) -> None:
                self.running = False

            def set_weapon_switching(self, enabled: bool) -> None:
                self.weapon_enabled = bool(enabled)

            def get_snapshot(self):
                return app._latest_snapshot

        monkeypatch.setattr("harness.app_gui.ContinuousSessionRunner", _StubRunner)

        # START minimizes automatically when minimize_on_start_var is True
        app.on_start_clicked()
        assert calls == ["minimize"]
        assert len(created_runners) == 1
        stub = created_runners[0]
        assert stub.weapon_enabled is True  # type: ignore[attr-defined]

        # Live toggle while running updates active runner immediately
        app.on_weapon_switch_clicked()
        assert stub.weapon_enabled is False  # type: ignore[attr-defined]

        # STOP restores window automatically
        app.on_stop_clicked(is_estop=True)
        assert calls == ["minimize", "restore"]

        # Disabling minimize_on_start_var keeps window visible on START
        calls.clear()
        app.minimize_on_start_var.set(False)
        app.on_start_clicked()
        assert calls == []
        app.on_stop_clicked(is_estop=False)
        assert calls == []
    finally:
        app.close()

