"""Deterministic offline replay harness validating tracking, LOS ricochets, ETK cutoff, AoE, and policy."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from typing import Any

from budget.policy import BudgetPolicyEngine
from harness.types import TargetState
from policy.archetypes import EngageObservation, UniversalTablePolicy
from predict.aoe_solver import AoeClusterSolver
from predict.ballistics import BallisticsSolver
from predict.targeting_math import EtkEvaluator, LosAnalyzer
from vision.entity_detector import KalmanTargetTracker


@dataclass(frozen=True)
class ReplayReport:
    """Summary metrics produced by an offline deterministic simulation run."""

    table_name: str
    frames_simulated: int
    shots_fired: int
    ricochet_saves: int
    etk_aborts: int
    vulture_shots: int
    aoe_shots: int
    occlusion_coasted_frames: int
    starting_entries: float
    final_entries: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_name": self.table_name,
            "frames_simulated": self.frames_simulated,
            "shots_fired": self.shots_fired,
            "ricochet_saves": self.ricochet_saves,
            "etk_aborts": self.etk_aborts,
            "vulture_shots": self.vulture_shots,
            "aoe_shots": self.aoe_shots,
            "occlusion_coasted_frames": self.occlusion_coasted_frames,
            "starting_entries": round(self.starting_entries, 2),
            "final_entries": round(self.final_entries, 2),
        }


def run_synthetic_replay(
    *,
    table_name: str = "Dragon Fury: Golden Toad",
    frames: int = 90,
    starting_entries: float = 2000.0,
) -> ReplayReport:
    """Run a deterministic 30 FPS multi-scenario fish-table replay without live screen capture."""
    bounds = (40.0, 90.0, 1320.0, 600.0)
    turret_origin = (340.0, 680.0)

    tracker = KalmanTargetTracker(max_missed_frames=6, max_targets=12)
    ballistics = BallisticsSolver(
        projectile_speed_px_s=BallisticsSolver.scaled_speed_for_width(bounds[2] - bounds[0]),
        max_bounces=1,
    )
    los = LosAnalyzer()
    etk = EtkEvaluator()
    aoe = AoeClusterSolver()
    policy = UniversalTablePolicy(config_path="config/universal_fish_tables.json")
    arch = policy.classify_table(table_name)
    policy.active_archetype = arch
    budget = BudgetPolicyEngine(
        anchor_balance=starting_entries,
        base_bet=5.0,
        target_profit=2000.0,
        allowed_bets=(5.0, 10.0, 15.0, 20.0, 25.0, 50.0, 100.0),
        enforce_guardrails=True,
        hard_stop_loss_balance=1000.0,
        trailing_activation_balance=3500.0,
    )

    balance = float(starting_entries)
    shots_fired = 0
    ricochet_saves = 0
    etk_aborts = 0
    vulture_shots = 0
    aoe_shots = 0
    occlusion_coasted_frames = 0

    dt = 1.0 / 30.0
    for idx in range(max(1, int(frames))):
        ts = 100.0 + idx * dt
        detections: list[TargetState] = []

        # 1. Slow progressive boss moving left-to-right, occluded on frames 20..23 to test Kalman coasting.
        boss_x = 340.0 + idx * 3.0
        boss_y = 260.0
        if not (20 <= idx <= 23):
            detections.append(
                TargetState(
                    target_id=1,
                    x=boss_x,
                    y=boss_y,
                    vx=90.0,
                    vy=0.0,
                    ev_score=6.2,
                    width=130.0,
                    height=110.0,
                    confidence=0.95,
                    label="Progressive Jackpot Boss",
                    multiplier=120.0,
                    is_boss=True,
                    species_id="progressive_boss",
                    hitbox_radius_px=64.0,
                    external_damage_score=4.2 if idx >= 15 else 0.5,
                )
            )

        # 2. Foreground small fish crossing directly between turret and boss on frames 5..14 (forces LOS ricochet).
        if 5 <= idx <= 14:
            mid_x = 0.5 * (turret_origin[0] + boss_x)
            mid_y = 0.5 * (turret_origin[1] + boss_y)
            detections.append(
                TargetState(
                    target_id=2,
                    x=mid_x,
                    y=mid_y,
                    vx=40.0,
                    vy=0.0,
                    ev_score=0.9,
                    width=36.0,
                    height=24.0,
                    confidence=0.85,
                    label="Small Schooling Fish",
                    multiplier=2.0,
                    is_boss=False,
                    species_id="small_schooling",
                    hitbox_radius_px=22.0,
                )
            )

        # 3. Fast exiting gold fish near right edge on frames 40..48 (triggers ETK > TTE abort).
        if 40 <= idx <= 48:
            detections.append(
                TargetState(
                    target_id=3,
                    x=1265.0 + (idx - 40) * 6.0,
                    y=340.0,
                    vx=420.0,
                    vy=0.0,
                    ev_score=9.5,
                    width=70.0,
                    height=50.0,
                    confidence=0.9,
                    label="High-Value Gold Target",
                    multiplier=80.0,
                    is_boss=True,
                    species_id="high_value_gold",
                    hitbox_radius_px=34.0,
                )
            )

        # 4. Schooling cluster on frames 60..75 during simulated FREE_AOE weapon window.
        free_aoe = 60 <= idx <= 75
        if free_aoe:
            for j in range(4):
                detections.append(
                    TargetState(
                        target_id=10 + j,
                        x=760.0 + (j % 2) * 45.0,
                        y=300.0 + (j // 2) * 45.0,
                        vx=-50.0,
                        vy=10.0,
                        ev_score=2.4,
                        width=44.0,
                        height=30.0,
                        confidence=0.9,
                        label="Medium Cruiser Fish",
                        multiplier=8.0,
                        species_id="medium_cruiser",
                        hitbox_radius_px=24.0,
                    )
                )

        tracked = tracker.update(detections, timestamp=ts, bounds=bounds)
        for t in tracked:
            if t.missed_frames > 0:
                occlusion_coasted_frames += 1
            if t.is_boss and idx >= 15:
                t.external_damage_score = 4.2

        # Fire every 6 frames (~5 shots/sec).
        if idx % 6 != 0 or not tracked:
            continue

        if free_aoe:
            sol = aoe.best_splash_point(tracked, bounds=bounds)
            if sol is not None:
                aoe_shots += 1
                shots_fired += 1
                balance += 15.0 * sol.covered_count
            continue

        ranked = sorted(tracked, key=lambda t: t.ev_score, reverse=True)
        for cand in ranked:
            feas = etk.evaluate(
                cand,
                bounds,
                cadence_ms=200.0,
                bullets_already_fired=policy.bullets_fired(cand.target_id),
                max_bullets=policy.get_rule(arch).max_bullets_per_target,
            )
            dec = policy.evaluate_target(
                EngageObservation(
                    target_id=cand.target_id,
                    seconds_alive=idx * dt,
                    current_balance_entries=balance,
                    cusum_phase="NEUTRAL",
                    is_boss_target=cand.is_boss,
                    table_name=table_name,
                    external_damage_score=cand.external_damage_score,
                    time_to_exit_s=feas.time_to_exit_s,
                    estimated_ttk_s=feas.estimated_ttk_s,
                ),
                archetype=arch,
            )
            if not dec.allow_fire:
                if dec.reason == "ETK_EXCEEDS_TIME_TO_EXIT":
                    etk_aborts += 1
                continue

            bdec = budget.evaluate(balance, desired_bet=dec.desired_bet_entries)
            if not bdec.allow_fire:
                break

            los_res = los.resolve_aim(
                turret_origin[0],
                turret_origin[1],
                cand,
                tracked,
                solver=ballistics,
                rtt_ms=65.0,
                bounds=bounds,
            )
            if los_res.used_ricochet and los_res.ricochet_clear:
                ricochet_saves += 1
            if dec.vulture_active:
                vulture_shots += 1

            policy.record_bullet_fired(cand.target_id)
            shots_fired += 1
            balance -= bdec.stake
            # Deterministic payout model for replay sanity check.
            if shots_fired % 4 == 0:
                balance += bdec.stake * 4.5
            break

    return ReplayReport(
        table_name=table_name,
        frames_simulated=frames,
        shots_fired=shots_fired,
        ricochet_saves=ricochet_saves,
        etk_aborts=etk_aborts,
        vulture_shots=vulture_shots,
        aoe_shots=aoe_shots,
        occlusion_coasted_frames=occlusion_coasted_frames,
        starting_entries=starting_entries,
        final_entries=balance,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JoeFish 2.0 Deterministic Offline Replay Harness")
    parser.add_argument("--table", default="Dragon Fury: Golden Toad", help="Table name to classify")
    parser.add_argument("--frames", type=int, default=90, help="Number of 30 FPS frames to simulate")
    parser.add_argument("--entries", type=float, default=2000.0, help="Starting bankroll in raw Entries")
    args = parser.parse_args(argv)
    report = run_synthetic_replay(
        table_name=args.table,
        frames=args.frames,
        starting_entries=args.entries,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
