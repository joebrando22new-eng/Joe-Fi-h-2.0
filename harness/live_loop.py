"""Continuous multi-package live session runner orchestrated in a worker thread."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np

from budget.policy import BudgetPolicyEngine
from capture.dxgi import FrameCapturer
from capture.window_hook import WindowHooker
from config.profiles import GameProfile, get_default_profile, load_learned_params
from harness.pipeline import AsyncInputExecutor, FireCommand
from harness.types import JoeFishConfig, SessionState, TargetState
from harness.wire import resolve_bundled_path
from input.emit import click_screen
from input.trajectory import TurretCursorController
from policy.adaptive_controller import OnTheFlyAdaptiveController
from policy.archetypes import EngageObservation, TableArchetype, UniversalTablePolicy
from policy.cusum import PageHinkleyCusum
from policy.pacing import HumanPacingScheduler
from policy.preplay_cusum import PrePlayCusumIdentifier
from policy.rl_policy import RlPolicyWrapper
from predict.aoe_solver import AoeClusterSolver
from predict.ballistics import BallisticsSolver, RollingRttEstimator
from predict.targeting_math import EtkEvaluator, LosAnalyzer, point_in_forbidden_zones
from safety.provenance import compute_tree_fingerprint, load_and_verify_config
from safety.scene_guard import SceneGuard, SceneState
from safety.session_fsm import JoeFishSessionFsm
from telemetry.debrief import write_session_debrief
from telemetry.history_store import CusumLogRecord, PersistentHistoryStore
from telemetry.journal import TelemetryJournal
from tools.recursive_tuner import EvaluationMetrics, run_recursive_improvement_step
from vision.balance_reader import VerifiedBalanceReader
from vision.box_store import PersistedBoxStore, SavedBoxes
from vision.entity_detector import OnnxFishDetector
from vision.feature_hud import ActiveFeatureState, FeatureWeaponDetector, RivalFireDetector
from vision.live_vision import JackpotOcrReader, LiveGoldChannelOcr
from vision.neural_onnx import OnnxDigitClassifier
from vision.template_calibrator import (
    DigitTemplateCalibrator,
    isolate_entries_mask,
    isolate_gold_mask,
)


TARGET_LOOP_PERIOD_S: float = 1.0 / 30.0
MAX_RTT_CONFIRMATION_WINDOW_S: float = 1.0
BREAK_EVEN_SETTLE_TIMEOUT_S: float = 1.2


@dataclass(frozen=True)
class LiveStatusSnapshot:
    """Thread-safe telemetry snapshot displayed by the GUI info panel or CLI."""

    state: str = SessionState.Idle.value
    mode: str = "BALANCED"
    archetype_label: str = "FARM"
    break_remaining_s: float = 0.0
    break_reason: str = ""
    backend: str = "mss"
    rtt_ms: float = 65.0
    param_generation: int = 0
    anchor_balance: float = 0.0
    current_balance: float = 0.0
    goal_balance: float = 0.0
    stake: float = 0.0
    cadence_ms: float = 220.0
    preplay_phase: str = "NEUTRAL"
    live_qsum_phase: str = "NEUTRAL"
    cusum_multiplier: float = 1.0
    jackpot_last: float | None = None
    jackpot_peak: float | None = None
    seat_index: int = 1
    shots_fired: int = 0
    capture_recoveries: int = 0
    stop_reason: str = ""
    status_message: str = "Idle"
    loop_ms: float = 0.0
    ocr_valid_reads: int = 0
    ocr_abstained_reads: int = 0
    weapon_switching_enabled: bool = True
    scene_state: str = SceneState.IN_GAME.value
    active_feature: str = "NONE"


class _CentroidAgeTracker:
    """Tracks continuous ``seconds_alive`` per target centroid across frames."""

    def __init__(self, match_radius_px: float = 65.0, stale_ttl_s: float = 3.0) -> None:
        self._match_radius_px: float = float(match_radius_px)
        self._stale_ttl_s: float = float(stale_ttl_s)
        # target_id -> (first_seen_ts, last_seen_ts, x, y)
        self._tracks: dict[int, tuple[float, float, float, float]] = {}

    def update(self, targets: list[TargetState], now: float) -> None:
        seen_ids: set[int] = set()
        for t in targets:
            tid = int(t.target_id)
            seen_ids.add(tid)
            existing = self._tracks.get(tid)
            if existing is not None:
                self._tracks[tid] = (existing[0], now, float(t.x), float(t.y))
                continue

            # Inherit first_seen_ts from a nearby centroid if tracker momentarily re-IDed a target.
            best_first_seen = now
            best_dist = self._match_radius_px
            for old_id, (first_ts, last_ts, ox, oy) in self._tracks.items():
                if old_id in seen_ids or (now - last_ts) > 1.0:
                    continue
                dist = math.hypot(float(t.x) - ox, float(t.y) - oy)
                if dist <= best_dist:
                    best_dist = dist
                    best_first_seen = first_ts
            self._tracks[tid] = (best_first_seen, now, float(t.x), float(t.y))

        stale = [
            tid
            for tid, (_, last_ts, _, _) in self._tracks.items()
            if tid not in seen_ids and (now - last_ts) > self._stale_ttl_s
        ]
        for tid in stale:
            del self._tracks[tid]

    def seconds_alive(self, target_id: int, now: float) -> float:
        rec = self._tracks.get(int(target_id))
        if rec is None:
            return 0.0
        return max(0.0, float(now) - rec[0])

    def active_ids(self) -> set[int]:
        return set(self._tracks.keys())


class _PendingShotLedger:
    """Tracks in-flight wagers across multi-shot bursts without dropping stakes or poisoning RTT."""

    def __init__(self, settle_timeout_s: float = BREAK_EVEN_SETTLE_TIMEOUT_S) -> None:
        self.settle_timeout_s: float = max(0.1, float(settle_timeout_s))
        self.baseline_balance: float = 0.0
        self.pending_wager: float = 0.0
        self.pending_shots: int = 0
        self.first_dispatch_ts: float | None = None
        self.last_dispatch_ts: float | None = None

    @property
    def has_pending(self) -> bool:
        return self.pending_shots > 0 and self.pending_wager > 0.0

    def record_dispatch(self, *, ts: float, stake: float, balance_before: float) -> None:
        if not self.has_pending:
            self.baseline_balance = float(balance_before)
            self.first_dispatch_ts = float(ts)
        self.pending_wager += float(stake)
        self.pending_shots += 1
        self.last_dispatch_ts = float(ts)

    def try_settle(
        self,
        *,
        new_balance: float,
        now: float,
        settle_timeout_s: float | None = None,
    ) -> tuple[float, float, int, float | None] | None:
        """Settle pending shots on verified balance delta or break-even timeout.

        Returns ``(settled_wager, payout, shot_count, rtt_dispatch_ts_or_none)`` or ``None``.
        """
        if not self.has_pending or self.first_dispatch_ts is None or self.last_dispatch_ts is None:
            return None

        timeout_s = self.settle_timeout_s if settle_timeout_s is None else max(0.1, float(settle_timeout_s))
        delta_changed = abs(float(new_balance) - self.baseline_balance) > 1e-6
        timed_out_breakeven = (float(now) - self.last_dispatch_ts) >= timeout_s
        if not delta_changed and not timed_out_breakeven:
            return None

        settled_wager = self.pending_wager
        settled_shots = self.pending_shots
        payout = max(0.0, float(new_balance) - (self.baseline_balance - settled_wager))

        # Only observe RTT when balance visibly changed within a sane confirmation window.
        rtt_ts: float | None = None
        if delta_changed and 0.0 <= (float(now) - self.first_dispatch_ts) <= MAX_RTT_CONFIRMATION_WINDOW_S:
            rtt_ts = self.first_dispatch_ts

        self.pending_wager = 0.0
        self.pending_shots = 0
        self.first_dispatch_ts = None
        self.last_dispatch_ts = None
        return settled_wager, payout, settled_shots, rtt_ts


class _CaptureState:
    """Tracks DXGI unchanged-frame reuse, repeated-error mss failover, and sustained loss."""

    def __init__(self, capturer: FrameCapturer) -> None:
        self.capturer: FrameCapturer = capturer
        self.prev_backend: str = capturer.backend
        self.last_good_frame: np.ndarray | None = None
        self.last_good_frame_ts: float | None = None
        self.last_fresh_frame_id: int = 0
        self.consecutive_grab_errors: int = 0
        self.no_frame_since_ts: float | None = None
        self.capture_recoveries: int = 0


class ContinuousSessionRunner:
    """Wires capture, vision, predict, policy, budget, input, safety, and telemetry in a worker thread."""

    def __init__(
        self,
        *,
        anchor_balance: float,
        goal_balance: float | None = None,
        config_path: str | Path = "config/joefish_v2.json",
        profile: GameProfile | None = None,
        boxes: SavedBoxes | None = None,
        window_rect: tuple[int, int, int, int] | None = None,
        fsm: JoeFishSessionFsm | None = None,
        dry_run: bool = False,
        auto_tune: bool = False,
        max_drawdown_percent: float | None = None,
        use_dxgi: bool | None = None,
        jackpot_ocr_enabled: bool | None = None,
        auto_sync_balance: bool | None = None,
        neural_classifier_enabled: bool | None = None,
        enable_rl_policy: bool | None = None,
        root: str | Path | None = None,
        learned_params_path: str | Path = "config/learned_params.json",
        universal_tables_path: str | Path = "config/universal_fish_tables.json",
        templates_path: str | Path = "telemetry/templates/session_templates.json",
        boxes_path: str | Path = "config/boxes.json",
        journal_path: str | Path = "telemetry/live_session/session.db",
        history_db_path: str | Path = "telemetry/joefish_history.db",
        debrief_path: str | Path = "telemetry/live_session/session_debrief.md",
        ledger_path: str | Path = "telemetry/improvement_ledger.jsonl",
        on_status: Callable[[LiveStatusSnapshot], None] | None = None,
        capturer_factory: Callable[[bool], FrameCapturer] | None = None,
        click_fn: Callable[[float, float], bool] | None = None,
        ocr: Any | None = None,
        detector: Any | None = None,
        max_seconds: float | None = None,
        capture_lost_timeout_s: float = 10.0,
        enforce_guardrails: bool | None = None,
        hard_stop_loss_balance: float | None = None,
        trailing_activation_balance: float | None = None,
        trailing_drop_percent: float | None = None,
        weapon_switching_enabled: bool = True,
        hooked_hwnd: int | None = None,
        entity_catalog_path: str | Path = "config/entity_catalog.json",
        smooth_cursor: bool = False,
        async_input: bool = False,
        ocr_stale_timeout_s: float = 12.0,
        settle_timeout_s: float = BREAK_EVEN_SETTLE_TIMEOUT_S,
        focus_check_fn: Callable[[int | None], tuple[bool, tuple[int, int, int, int] | None]]
        | None = None,
    ) -> None:
        self.root: Path = (
            Path(root).resolve()
            if root is not None
            else Path(__file__).resolve().parent.parent
        )
        self.config_path: Path = resolve_bundled_path(config_path)
        self.config: JoeFishConfig = load_and_verify_config(self.config_path)
        self.tree_sha256: str = compute_tree_fingerprint(self.root)

        self.profile: GameProfile = profile or get_default_profile()
        self.learned_params_path: Path = Path(learned_params_path)
        self.universal_tables_path: Path = resolve_bundled_path(universal_tables_path)
        if (
            str(entity_catalog_path) == "config/entity_catalog.json"
            and self.profile.hud_layout == "golden_dragon_fkj"
        ):
            gd_catalog = resolve_bundled_path("config/golden_dragon_entities.json")
            self.entity_catalog_path: Path = (
                gd_catalog if gd_catalog.is_file() else resolve_bundled_path(entity_catalog_path)
            )
        else:
            self.entity_catalog_path = resolve_bundled_path(entity_catalog_path)
        self.golden_dragon_templates_path: Path = resolve_bundled_path(
            "config/golden_dragon_templates.json"
        )
        self.learned_generation, self.learned_params = load_learned_params(self.learned_params_path)

        # Apply profile and UI overrides without touching Tier-1 safety floors.
        self.anchor_balance: float = float(anchor_balance)
        self.base_bet: float = float(self.profile.default_bet or self.config.base_bet)
        if goal_balance is not None:
            self.goal_balance: float = float(goal_balance)
            target_profit = max(self.base_bet, self.goal_balance - self.anchor_balance)
        else:
            target_profit = float(self.config.target_profit)
            self.goal_balance = self.anchor_balance + target_profit
        self.target_profit: float = target_profit

        self.max_drawdown_percent: float = float(
            max_drawdown_percent
            if max_drawdown_percent is not None
            else self.config.max_drawdown_percent
        )
        self.use_dxgi: bool = (
            bool(use_dxgi) if use_dxgi is not None else self.config.dxgi_gpu_capture_enabled
        )
        self.jackpot_ocr_enabled: bool = (
            bool(jackpot_ocr_enabled)
            if jackpot_ocr_enabled is not None
            else self.config.jackpot_ocr_enabled
        )
        self.auto_sync_balance: bool = (
            bool(auto_sync_balance)
            if auto_sync_balance is not None
            else self.config.auto_sync_balance
        )
        self.neural_classifier_enabled: bool = (
            bool(neural_classifier_enabled)
            if neural_classifier_enabled is not None
            else self.config.neural_classifier_enabled
        )
        self.enable_rl_policy: bool = (
            bool(enable_rl_policy)
            if enable_rl_policy is not None
            else self.config.enable_rl_policy
        )
        self.dry_run: bool = bool(dry_run)
        self.auto_tune: bool = bool(auto_tune)
        self.max_seconds: float | None = max_seconds
        self.capture_lost_timeout_s: float = max(0.05, float(capture_lost_timeout_s))
        self.enforce_guardrails: bool | None = (
            None if enforce_guardrails is None else bool(enforce_guardrails)
        )
        self.hard_stop_loss_balance: float | None = (
            None if hard_stop_loss_balance is None else float(hard_stop_loss_balance)
        )
        self.trailing_activation_balance: float | None = (
            None if trailing_activation_balance is None else float(trailing_activation_balance)
        )
        self.trailing_drop_percent: float | None = (
            None if trailing_drop_percent is None else float(trailing_drop_percent)
        )
        self.hooked_hwnd: int | None = hooked_hwnd
        self.smooth_cursor: bool = bool(smooth_cursor)
        self.async_input: bool = bool(async_input)
        self.ocr_stale_timeout_s: float = max(0.25, float(ocr_stale_timeout_s))
        self.settle_timeout_s: float = max(0.1, float(settle_timeout_s))
        self._focus_check_fn: Callable[
            [int | None], tuple[bool, tuple[int, int, int, int] | None]
        ] = focus_check_fn or WindowHooker.is_foreground_and_rect
        self._weapon_switching_event = threading.Event()
        if weapon_switching_enabled:
            self._weapon_switching_event.set()

        if (
            str(templates_path) == "telemetry/templates/session_templates.json"
            and self.profile.hud_layout == "golden_dragon_fkj"
        ):
            self.templates_path: Path = Path("telemetry/templates/golden_dragon_templates.json")
        else:
            self.templates_path = Path(templates_path)
        self.boxes_path: Path = Path(boxes_path)
        self.journal_path: Path = Path(journal_path)
        self.history_db_path: Path = Path(history_db_path)
        self.debrief_path: Path = Path(debrief_path)
        self.ledger_path: Path = Path(ledger_path)

        self.window_rect: tuple[int, int, int, int] = window_rect or (0, 0, 1360, 767)
        self.boxes: SavedBoxes = boxes or PersistedBoxStore(self.boxes_path).load()
        self.fsm: JoeFishSessionFsm = fsm or JoeFishSessionFsm()
        self._on_status = on_status
        self._capturer_factory: Callable[[bool], FrameCapturer] = (
            capturer_factory or (lambda dxgi: FrameCapturer(use_dxgi=dxgi))
        )
        self._click_fn: Callable[[float, float], bool] = click_fn or click_screen
        self._injected_ocr: Any | None = ocr
        self._injected_detector: Any | None = detector

        init_arch = UniversalTablePolicy.classify_table(self.profile.name)
        self._stop_event = threading.Event()
        self._stop_reason_override: str | None = None
        self._status_lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._snapshot: LiveStatusSnapshot = LiveStatusSnapshot(
            state=self.fsm.state.value,
            archetype_label=init_arch.short_label,
            param_generation=self.learned_generation,
            anchor_balance=self.anchor_balance,
            current_balance=self.anchor_balance,
            goal_balance=self.goal_balance,
            stake=self.base_bet,
            seat_index=self.boxes.seat_index,
            status_message="Initialized",
            weapon_switching_enabled=self._weapon_switching_event.is_set(),
        )

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def weapon_switching_enabled(self) -> bool:
        """Return True when automatic weapon/bet-tier switching is active."""
        return self._weapon_switching_event.is_set()

    def set_weapon_switching(self, enabled: bool) -> None:
        """Toggle automatic weapon/bet-tier switching live (thread-safe)."""
        if enabled:
            self._weapon_switching_event.set()
        else:
            self._weapon_switching_event.clear()

    def _plan_turret_weapon_switch(
        self,
        *,
        current_stake: float,
        target_stake: float,
        allowed_bets: tuple[float, ...],
        journal: TelemetryJournal,
    ) -> tuple[float, list[tuple[float, float]]]:
        """Compute stepped turret bet target and physical +/- button click coordinates."""
        if abs(target_stake - current_stake) <= 1e-6 or target_stake <= 0.0:
            return current_stake, []
        if not self.weapon_switching_enabled or not allowed_bets:
            return current_stake, []

        cur_idx = min(range(len(allowed_bets)), key=lambda i: abs(allowed_bets[i] - current_stake))
        tgt_idx = min(range(len(allowed_bets)), key=lambda i: abs(allowed_bets[i] - target_stake))
        delta_steps = tgt_idx - cur_idx
        if delta_steps == 0:
            return allowed_bets[tgt_idx], []

        btn_pos = self.boxes.bet_up_origin if delta_steps > 0 else self.boxes.bet_down_origin
        planned_clicks: list[tuple[float, float]] = []
        if btn_pos is not None and not self.dry_run:
            planned_clicks = [(float(btn_pos[0]), float(btn_pos[1]))] * abs(delta_steps)

        journal.log_event(
            "WEAPON_SWITCH",
            {
                "from_stake": allowed_bets[cur_idx],
                "to_stake": allowed_bets[tgt_idx],
                "steps_delta": delta_steps,
                "clicks_emitted": len(planned_clicks),
            },
            state=self.fsm.state.value,
        )
        return allowed_bets[tgt_idx], planned_clicks

    def _sync_turret_weapon(
        self,
        *,
        current_stake: float,
        target_stake: float,
        allowed_bets: tuple[float, ...],
        journal: TelemetryJournal,
    ) -> float:
        """Synchronously step physical turret weapon (+/-) when async input is disabled."""
        next_stake, clicks = self._plan_turret_weapon_switch(
            current_stake=current_stake,
            target_stake=target_stake,
            allowed_bets=allowed_bets,
            journal=journal,
        )
        for px, py in clicks:
            if self.fsm.is_estop_latched or self._stop_event.is_set():
                break
            if self._click_fn(px, py):
                self._stop_event.wait(0.04)
        return next_stake

    def _reanchor_boxes_for_rect(
        self,
        old_rect: tuple[int, int, int, int],
        new_rect: tuple[int, int, int, int],
    ) -> None:
        """Translate or proportionally scale custom calibrated ROIs/points when window moves/resizes."""
        ox1, oy1, ox2, oy2 = old_rect
        nx1, ny1, nx2, ny2 = new_rect
        ow = max(1, ox2 - ox1)
        oh = max(1, oy2 - oy1)
        nw = max(1, nx2 - nx1)
        nh = max(1, ny2 - ny1)
        sx = float(nw) / float(ow)
        sy = float(nh) / float(oh)

        def _remap_pt(pt: tuple[int, int] | None) -> tuple[int, int] | None:
            if pt is None:
                return None
            return (
                int(round(nx1 + (pt[0] - ox1) * sx)),
                int(round(ny1 + (pt[1] - oy1) * sy)),
            )

        def _remap_rect(rect: tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
            if rect is None:
                return None
            rx1 = int(round(nx1 + (rect[0] - ox1) * sx))
            ry1 = int(round(ny1 + (rect[1] - oy1) * sy))
            rx2 = max(rx1 + 1, int(round(nx1 + (rect[2] - ox1) * sx)))
            ry2 = max(ry1 + 1, int(round(ny1 + (rect[3] - oy1) * sy)))
            return (rx1, ry1, rx2, ry2)

        remapped_forbidden = tuple(
            r for r in (_remap_rect(z) for z in self.boxes.forbidden_zones) if r is not None
        )
        self.boxes = SavedBoxes(
            seat_index=self.boxes.seat_index,
            balance_roi=_remap_rect(self.boxes.balance_roi),
            jackpot_roi=_remap_rect(self.boxes.jackpot_roi),
            turret_origin=_remap_pt(self.boxes.turret_origin),
            playfield_roi=_remap_rect(self.boxes.playfield_roi),
            bet_up_origin=_remap_pt(self.boxes.bet_up_origin),
            bet_down_origin=_remap_pt(self.boxes.bet_down_origin),
            bet_badge_roi=_remap_rect(self.boxes.bet_badge_roi),
            lock_on_origin=_remap_pt(self.boxes.lock_on_origin),
            forbidden_zones=remapped_forbidden,
        )

    def get_snapshot(self) -> LiveStatusSnapshot:
        with self._status_lock:
            return self._snapshot

    def _publish_snapshot(self, snap: LiveStatusSnapshot) -> None:
        with self._status_lock:
            self._snapshot = snap
        if self._on_status is not None:
            try:
                self._on_status(snap)
            except Exception:
                pass

    def start(self) -> None:
        """Start the continuous session worker thread (refuses if E-stop is latched)."""
        if self.is_running:
            return
        if self.fsm.is_estop_latched:
            self._publish_snapshot(
                LiveStatusSnapshot(
                    state=self.fsm.state.value,
                    param_generation=self.learned_generation,
                    anchor_balance=self.anchor_balance,
                    current_balance=self.anchor_balance,
                    goal_balance=self.goal_balance,
                    seat_index=self.boxes.seat_index,
                    stop_reason="ESTOP_LATCHED",
                    status_message="Refused: Emergency stop latch active",
                )
            )
            return

        self._stop_reason_override = None
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_worker,
            name="ContinuousSessionRunner",
            daemon=True,
        )
        self._thread.start()

    def stop(self, reason: str = "MANUAL_STOP", join_timeout: float = 3.0) -> None:
        """Signal the worker loop to stop cleanly and wait for shutdown."""
        upper = str(reason).upper()
        self._stop_reason_override = str(reason)
        if "ESC" in upper or "EMERGENCY" in upper or "ESTOP" in upper:
            self.fsm.trigger_emergency_stop(reason)
        else:
            self.fsm.disarm(reason)
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=join_timeout)

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the worker thread to finish; return True if stopped, False if still alive."""
        thread = self._thread
        if thread is None:
            return True
        if thread is not threading.current_thread():
            thread.join(timeout=timeout)
        return not thread.is_alive()

    def _resolve_rois(
        self,
        canvas_rect: tuple[int, int, int, int] | None = None,
    ) -> tuple[
        tuple[int, int],
        tuple[int, int, int, int],
        tuple[int, int, int, int],
        tuple[int, int, int, int],
    ]:
        base_rect = canvas_rect or self.window_rect
        if self.profile.hud_layout == "golden_dragon_fkj":
            layout = WindowHooker.golden_dragon_fkj_layout(base_rect, self.boxes.seat_index)
            default_turret = layout["turret_origin"]
            default_bal = layout["balance_roi"]
            default_jp = layout["jackpot_roi"]
            default_safe_pf = layout["playfield_roi"]
        else:
            default_turret, default_bal, default_jp, default_safe_pf = WindowHooker.seat_geometry(
                base_rect, self.boxes.seat_index
            )
        turret = self.boxes.turret_origin or default_turret
        balance_roi = self.boxes.balance_roi or default_bal
        jackpot_roi = self.boxes.jackpot_roi or default_jp
        playfield_roi = self.boxes.playfield_roi or default_safe_pf
        return turret, balance_roi, jackpot_roi, playfield_roi

    def _resolve_forbidden_zones(
        self,
        canvas_rect: tuple[int, int, int, int] | None = None,
    ) -> tuple[tuple[float, float, float, float], ...]:
        base_rect = canvas_rect or self.window_rect
        defaults = WindowHooker.default_forbidden_zones(
            base_rect,
            layout=self.profile.hud_layout,
        )
        merged: list[tuple[float, float, float, float]] = []
        seen: set[tuple[int, int, int, int]] = set()
        for zone in (*defaults, *self.boxes.forbidden_zones):
            key = (int(zone[0]), int(zone[1]), int(zone[2]), int(zone[3]))
            if key in seen:
                continue
            seen.add(key)
            merged.append((float(key[0]), float(key[1]), float(key[2]), float(key[3])))
        return tuple(merged)

    @staticmethod
    def _to_local_roi(
        screen_roi: tuple[int, int, int, int],
        origin: tuple[int, int],
    ) -> tuple[int, int, int, int]:
        ox, oy = origin
        return (
            screen_roi[0] - ox,
            screen_roi[1] - oy,
            screen_roi[2] - ox,
            screen_roi[3] - oy,
        )

    @staticmethod
    def _rank_targets(
        targets: list[TargetState],
        origin_x: float,
        origin_y: float,
        *,
        min_ev_threshold: float,
        ev_distance_weight: float,
    ) -> list[TargetState]:
        scored: list[tuple[float, TargetState]] = []
        for target in targets:
            if target.ev_score < min_ev_threshold:
                continue
            dist_norm = math.hypot(target.x - origin_x, target.y - origin_y) / 1000.0
            score = target.ev_score / (1.0 + ev_distance_weight * dist_norm)
            scored.append((score, target))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored]

    @staticmethod
    def _select_best_target(
        targets: list[TargetState],
        origin_x: float,
        origin_y: float,
        *,
        min_ev_threshold: float,
        ev_distance_weight: float,
    ) -> TargetState | None:
        ranked = ContinuousSessionRunner._rank_targets(
            targets,
            origin_x,
            origin_y,
            min_ev_threshold=min_ev_threshold,
            ev_distance_weight=ev_distance_weight,
        )
        return ranked[0] if ranked else None

    def _capture_with_failover(
        self,
        cap_state: _CaptureState,
        journal: TelemetryJournal,
        now: float,
    ) -> tuple[np.ndarray | None, bool]:
        """Grab frame with 2.0s DXGI unchanged-frame reuse and mss failover on >=2 errors."""
        frame: np.ndarray | None = None
        grab_failed = False
        try:
            frame = cap_state.capturer.grab(region=self.window_rect)
        except Exception:
            grab_failed = True
            frame = None

        if cap_state.prev_backend == "dxgi" and cap_state.capturer.backend == "mss":
            cap_state.capture_recoveries += 1
            journal.log_event(
                "CAPTURE_FAILOVER_MSS",
                {"reason": "internal_dxgi_failover", "recoveries": cap_state.capture_recoveries},
                state=self.fsm.state.value,
            )
        cap_state.prev_backend = cap_state.capturer.backend

        if frame is not None:
            is_fresh = frame is not cap_state.last_good_frame
            cap_state.last_good_frame = frame
            cap_state.last_good_frame_ts = now
            cap_state.consecutive_grab_errors = 0
            cap_state.no_frame_since_ts = None
            if is_fresh:
                cap_state.last_fresh_frame_id += 1
            return frame, is_fresh

        if grab_failed:
            cap_state.consecutive_grab_errors += 1

        stale_elapsed = (
            now - cap_state.last_good_frame_ts
            if cap_state.last_good_frame_ts is not None
            else 999.0
        )
        if (
            cap_state.capturer.backend == "dxgi"
            and cap_state.last_good_frame is not None
            and stale_elapsed <= 2.0
            and cap_state.consecutive_grab_errors < 2
        ):
            return cap_state.last_good_frame, False

        if cap_state.capturer.backend == "dxgi" and (
            cap_state.consecutive_grab_errors >= 2 or stale_elapsed > 2.0
        ):
            cap_state.capturer.close()
            cap_state.capturer = self._capturer_factory(False)
            cap_state.prev_backend = cap_state.capturer.backend
            cap_state.capture_recoveries += 1
            cap_state.consecutive_grab_errors = 0
            journal.log_event(
                "CAPTURE_FAILOVER_MSS",
                {"reason": "stale_or_repeated_error", "recoveries": cap_state.capture_recoveries},
                state=self.fsm.state.value,
            )
            try:
                frame = cap_state.capturer.grab(region=self.window_rect)
                if frame is not None:
                    cap_state.last_good_frame = frame
                    cap_state.last_good_frame_ts = now
                    cap_state.no_frame_since_ts = None
                    cap_state.last_fresh_frame_id += 1
                    return frame, True
            except Exception:
                frame = None

        if cap_state.last_good_frame is not None and stale_elapsed <= 2.0:
            return cap_state.last_good_frame, False

        if cap_state.no_frame_since_ts is None:
            cap_state.no_frame_since_ts = now
        return None, False

    def _arm_fsm_for_session(self) -> None:
        if self.fsm.state in (SessionState.Disarmed, SessionState.Refused):
            self.fsm.reset("New live session start")
        for target_state, reason in (
            (SessionState.Finding, "hooked game window"),
            (SessionState.ProofShot, "pre-play verified"),
            (SessionState.Verifying, "opening telemetry synced"),
            (SessionState.Armed, "session armed"),
        ):
            if self.fsm.state == SessionState.Armed:
                break
            if not self.fsm.transition(target_state, reason):
                break

    def _run_worker(self) -> None:
        # Soft parameter values from config + learned_params.json (never Tier-1 floors).
        cusum_h = float(self.learned_params.get("cusum_threshold_h", self.config.cusum_threshold_h))
        cusum_slack = float(
            self.learned_params.get("cusum_drift_slack", self.config.cusum_drift_slack)
        )
        lead_bias_ms = float(self.learned_params.get("ballistics_lead_bias_ms", 0.0))
        ev_distance_weight = float(self.learned_params.get("ev_distance_weight", 0.50))

        cap_state = _CaptureState(self._capturer_factory(self.use_dxgi))
        journal = TelemetryJournal(self.journal_path)
        history = PersistentHistoryStore(self.history_db_path)

        if self.profile.ocr_mask_mode == "gold":
            primary_mask = isolate_gold_mask
            fallback_mask = isolate_entries_mask
        elif self.profile.ocr_mask_mode == "entries":
            primary_mask = isolate_entries_mask
            fallback_mask = isolate_gold_mask
        else:
            primary_mask = isolate_entries_mask
            fallback_mask = isolate_gold_mask

        seed_fallback = (
            self.golden_dragon_templates_path
            if self.profile.hud_layout == "golden_dragon_fkj"
            and self.golden_dragon_templates_path.is_file()
            else None
        )
        calibrator = DigitTemplateCalibrator(
            self.templates_path,
            mask_fn=primary_mask,
            fallback_path=seed_fallback,
        )
        balance_reader = VerifiedBalanceReader(
            min_confidence=self.config.min_digit_confidence_floor,
            min_margin=self.config.min_best_runner_up_margin,
            abstain_on_decimals=self.config.abstain_on_decimals,
        )
        onnx_digits = OnnxDigitClassifier() if self.neural_classifier_enabled else None
        ocr = (
            self._injected_ocr
            if self._injected_ocr is not None
            else LiveGoldChannelOcr(
                templates=calibrator,
                balance_reader=balance_reader,
                onnx_classifier=onnx_digits,
                neural_enabled=self.neural_classifier_enabled,
                mask_fn=primary_mask,
                fallback_mask_fn=fallback_mask,
                allow_decimal_credit_scale=self.profile.decimal_credit_scale,
            )
        )
        jackpot_reader = JackpotOcrReader(ocr)
        detector = (
            self._injected_detector
            if self._injected_detector is not None
            else OnnxFishDetector(catalog_path=self.entity_catalog_path)
        )
        feature_detector = FeatureWeaponDetector()
        rival_detector = RivalFireDetector()
        scene_guard = SceneGuard(
            ocr_stale_timeout_s=self.ocr_stale_timeout_s,
            max_consecutive_ocr_abstains=45 if self.ocr_stale_timeout_s >= 4.0 else 15,
        )
        los_analyzer = LosAnalyzer()
        etk_evaluator = EtkEvaluator()
        aoe_solver = AoeClusterSolver()

        active_canvas_rect = self.window_rect
        canvas_calibrated = False
        turret_origin, bal_roi_screen, jp_roi_screen, pf_roi_screen = self._resolve_rois(
            canvas_rect=active_canvas_rect
        )
        active_forbidden_zones = self._resolve_forbidden_zones(canvas_rect=active_canvas_rect)
        win_origin = (self.window_rect[0], self.window_rect[1])
        bal_roi_local = self._to_local_roi(bal_roi_screen, win_origin)
        jp_roi_local = self._to_local_roi(jp_roi_screen, win_origin)
        pf_roi_local = self._to_local_roi(pf_roi_screen, win_origin)

        rtt_estimator = RollingRttEstimator()
        pf_width_px = max(320.0, float(pf_roi_screen[2] - pf_roi_screen[0]))
        ballistics = BallisticsSolver(
            projectile_speed_px_s=BallisticsSolver.scaled_speed_for_width(pf_width_px),
            max_bounces=self.config.max_ricochet_bounces,
            lead_bias_ms=lead_bias_ms,
        )
        cusum = PageHinkleyCusum(
            h=cusum_h,
            drift_slack=cusum_slack,
            min_samples=self.config.cusum_min_samples,
        )
        preplay_identifier = PrePlayCusumIdentifier(hot_threshold=cusum_h, cold_threshold=-cusum_h)
        adaptive = OnTheFlyAdaptiveController()
        pacing = HumanPacingScheduler()
        rl_policy = RlPolicyWrapper(enabled=self.enable_rl_policy)
        universal_policy = UniversalTablePolicy(config_path=self.universal_tables_path)
        table_archetype = universal_policy.classify_table(self.profile.name)
        universal_policy.active_archetype = table_archetype

        enforce_guardrails = (
            self.enforce_guardrails
            if self.enforce_guardrails is not None
            else universal_policy.enforce_guardrails
        )
        if self.hard_stop_loss_balance is not None:
            resolved_hard_stop: float | None = self.hard_stop_loss_balance
        elif enforce_guardrails:
            # Preserve exact universal hard stop (1000 Entries for 2000-Entries bankroll),
            # scaling proportionally when a smaller session starts at/below that absolute floor.
            if self.anchor_balance > universal_policy.hard_stop_loss_entries:
                resolved_hard_stop = universal_policy.hard_stop_loss_entries
            else:
                ratio = universal_policy.hard_stop_loss_entries / max(
                    universal_policy.initial_bankroll_entries, 1.0
                )
                resolved_hard_stop = round(self.anchor_balance * ratio, 4)
        else:
            resolved_hard_stop = None

        resolved_trailing_act = (
            self.trailing_activation_balance
            if self.trailing_activation_balance is not None
            else (
                universal_policy.trailing_profit_activation_entries
                if enforce_guardrails
                else None
            )
        )
        resolved_trailing_drop = (
            self.trailing_drop_percent
            if self.trailing_drop_percent is not None
            else universal_policy.trailing_floor_drop_percent
        )

        budget = BudgetPolicyEngine(
            anchor_balance=self.anchor_balance,
            base_bet=self.base_bet,
            target_profit=self.target_profit,
            max_drawdown_percent=self.max_drawdown_percent,
            allowed_bets=self.profile.allowed_bets,
            enforce_guardrails=enforce_guardrails,
            hard_stop_loss_balance=resolved_hard_stop,
            trailing_activation_balance=resolved_trailing_act,
            trailing_drop_percent=resolved_trailing_drop,
        )

        cursor_controller = TurretCursorController() if self.smooth_cursor else None
        input_executor: AsyncInputExecutor | None = (
            AsyncInputExecutor(
                fsm=self.fsm,
                click_fn=self._click_fn,
                cursor_controller=cursor_controller,
                smooth_cursor=self.smooth_cursor,
                dry_run=self.dry_run,
                stop_event=self._stop_event,
            )
            if self.async_input
            else None
        )
        if input_executor is not None:
            input_executor.start()

        # Pre-play Q-Sum estimation from persisted table history before firing.
        preplay_snapshots = history.fetch_preplay_snapshots(
            self.profile.table_fingerprint,
            self.profile.room_name,
            limit=50,
            max_age_seconds=7200.0,
        )
        preplay_report = preplay_identifier.identify(snapshots=preplay_snapshots)
        journal.log_event(
            "PREPLAY_CUSUM",
            {
                "phase": preplay_report.phase,
                "opening_multiplier": preplay_report.opening_multiplier,
                "qsum_score": preplay_report.qsum_score,
                "snapshot_count": preplay_report.snapshot_count,
                "archetype": table_archetype.value,
                "enforce_guardrails": enforce_guardrails,
                "weapon_switching_enabled": self.weapon_switching_enabled,
                "smooth_cursor": self.smooth_cursor,
                "async_input": self.async_input,
            },
            state=self.fsm.state.value,
        )

        self._arm_fsm_for_session()

        current_balance = self.anchor_balance
        shots_fired = 0
        stop_reason = "MANUAL_STOP"
        last_mode = "BALANCED"
        active_archetype_label = universal_policy.resolve_effective_label(
            archetype=table_archetype,
            current_balance_entries=current_balance,
            cusum_phase=preplay_report.phase,
        )
        last_stake = self.base_bet
        current_weapon_stake = self.base_bet
        last_cadence_ms = 220.0
        total_wagered = 0.0
        total_returned = 0.0
        ocr_valid_reads = 0
        ocr_abstained_reads = 0
        last_valid_ocr_ts: float | None = None
        last_bet_badge_ts: float = 0.0
        ema_loop_ms = 0.0
        last_abstain_log_ts = 0.0
        last_forbidden_log_ts = 0.0
        active_feature_state = ActiveFeatureState()
        current_scene_state: str = SceneState.IN_GAME.value
        locked_boss_ids: set[int] = set()

        pending_ledger = _PendingShotLedger(settle_timeout_s=self.settle_timeout_s)
        centroid_tracker = _CentroidAgeTracker()
        latest_targets_screen: list[TargetState] = []
        last_detected_frame_id = -1
        last_cusum_log_ts: float = time.monotonic()
        next_shot_allowed_ts: float = 0.0
        start_wall_ts = time.monotonic()

        try:
            while not self._stop_event.is_set():
                iter_start = time.monotonic()
                now = iter_start

                if self.max_seconds is not None and (now - start_wall_ts) >= self.max_seconds:
                    stop_reason = "MAX_DURATION_REACHED"
                    break

                if self.fsm.is_estop_latched:
                    stop_reason = "EMERGENCY_STOP"
                    break

                if self.fsm.state == SessionState.Disarmed:
                    stop_reason = "MANUAL_DISARM"
                    break

                # 0. Live foreground HWND & dynamic window-rect guard.
                window_focused = True
                if self.hooked_hwnd is not None:
                    window_focused, live_rect = self._focus_check_fn(self.hooked_hwnd)
                    if live_rect is not None and live_rect != self.window_rect:
                        old_rect = self.window_rect
                        self.window_rect = live_rect
                        self._reanchor_boxes_for_rect(old_rect, live_rect)
                        active_canvas_rect = self.window_rect
                        canvas_calibrated = False
                        turret_origin, bal_roi_screen, jp_roi_screen, pf_roi_screen = (
                            self._resolve_rois(canvas_rect=active_canvas_rect)
                        )
                        active_forbidden_zones = self._resolve_forbidden_zones(
                            canvas_rect=active_canvas_rect
                        )
                        win_origin = (self.window_rect[0], self.window_rect[1])
                        bal_roi_local = self._to_local_roi(bal_roi_screen, win_origin)
                        jp_roi_local = self._to_local_roi(jp_roi_screen, win_origin)
                        pf_roi_local = self._to_local_roi(pf_roi_screen, win_origin)
                        ballistics.projectile_speed_px_s = BallisticsSolver.scaled_speed_for_width(
                            max(320.0, float(pf_roi_screen[2] - pf_roi_screen[0]))
                        )

                # 1. Capture frame with 2.0s unchanged-frame reuse & mss failover on >=2 errors.
                frame, is_fresh_frame = self._capture_with_failover(cap_state, journal, now)
                if (
                    frame is None
                    and cap_state.no_frame_since_ts is not None
                    and (now - cap_state.no_frame_since_ts) >= self.capture_lost_timeout_s
                ):
                    stop_reason = "CAPTURE_LOST"
                    self.fsm.disarm(stop_reason)
                    journal.log_event(
                        "CAPTURE_LOST",
                        {"lost_seconds": round(now - cap_state.no_frame_since_ts, 3)},
                        state=self.fsm.state.value,
                    )
                    break

                # 1b. Auto-detect colorful game canvas inside dark web wrapper chrome (e.g., Golden Dragon).
                if frame is not None and not canvas_calibrated:
                    canvas_calibrated = True
                    if self.profile.hud_layout == "golden_dragon_fkj":
                        detected_canvas = WindowHooker.detect_game_canvas(frame, self.window_rect)
                        if detected_canvas != active_canvas_rect:
                            active_canvas_rect = detected_canvas
                            turret_origin, bal_roi_screen, jp_roi_screen, pf_roi_screen = (
                                self._resolve_rois(canvas_rect=active_canvas_rect)
                            )
                            active_forbidden_zones = self._resolve_forbidden_zones(
                                canvas_rect=active_canvas_rect
                            )
                            bal_roi_local = self._to_local_roi(bal_roi_screen, win_origin)
                            jp_roi_local = self._to_local_roi(jp_roi_screen, win_origin)
                            pf_roi_local = self._to_local_roi(pf_roi_screen, win_origin)
                            ballistics.projectile_speed_px_s = (
                                BallisticsSolver.scaled_speed_for_width(
                                    max(320.0, float(pf_roi_screen[2] - pf_roi_screen[0]))
                                )
                            )
                            journal.log_event(
                                "CANVAS_DETECTED",
                                {
                                    "window_rect": list(self.window_rect),
                                    "canvas_rect": list(active_canvas_rect),
                                    "balance_roi": list(bal_roi_screen),
                                    "playfield_roi": list(pf_roi_screen),
                                    "forbidden_zone_count": len(active_forbidden_zones),
                                },
                                state=self.fsm.state.value,
                            )

                # 2. Live OCR: read-only jackpot banner + auto-sync Entries -> multi-shot ledger, RTT, CUSUM.
                frame_ocr_abstained = False
                if frame is not None:
                    if self.jackpot_ocr_enabled:
                        jp_read = jackpot_reader.read_frame(frame, jp_roi_local, timestamp=now)
                        if jp_read.is_valid:
                            journal.log_balance_read(
                                source="jackpot_ocr",
                                value=jp_read.value,
                                raw_text=jp_read.raw_text,
                                confidence=jp_read.confidence,
                                runner_up_margin=jp_read.runner_up_margin,
                                abstained=False,
                            )

                    if self.auto_sync_balance:
                        bal_read = ocr.read_frame(frame, bal_roi_local, timestamp=now)
                        if (
                            not bal_read.is_valid
                            and self.profile.hud_layout == "golden_dragon_fkj"
                        ):
                            fkj_bal_screen = WindowHooker.golden_dragon_fkj_layout(
                                active_canvas_rect, self.boxes.seat_index
                            )["balance_roi"]
                            fkj_bal_local = self._to_local_roi(fkj_bal_screen, win_origin)
                            if fkj_bal_local != bal_roi_local:
                                probe_read = ocr.read_frame(frame, fkj_bal_local, timestamp=now)
                                if probe_read.is_valid and probe_read.value is not None:
                                    bal_read = probe_read
                                    bal_roi_screen = fkj_bal_screen
                                    bal_roi_local = fkj_bal_local
                                    journal.log_event(
                                        "BALANCE_ROI_AUTO_RECOVERED",
                                        {
                                            "balance_roi": list(bal_roi_screen),
                                            "value": float(probe_read.value),
                                            "confidence": probe_read.confidence,
                                        },
                                        state=self.fsm.state.value,
                                    )
                        if bal_read.is_valid and bal_read.value is not None:
                            ocr_valid_reads += 1
                            last_valid_ocr_ts = now
                            new_bal = float(bal_read.value)
                            journal.log_balance_read(
                                source="balance_ocr",
                                value=new_bal,
                                raw_text=bal_read.raw_text,
                                confidence=bal_read.confidence,
                                runner_up_margin=bal_read.runner_up_margin,
                                abstained=False,
                            )
                            settled = pending_ledger.try_settle(new_balance=new_bal, now=now)
                            if settled is not None:
                                settled_wager, payout, settled_shots, rtt_ts = settled
                                if rtt_ts is not None:
                                    rtt_estimator.observe(rtt_ts, now)
                                return_ratio = payout / max(settled_wager, 1e-6)
                                for _ in range(settled_shots):
                                    cusum.update(return_ratio)
                                total_wagered += settled_wager
                                total_returned += payout
                            current_balance = new_bal
                        else:
                            ocr_abstained_reads += 1
                            frame_ocr_abstained = True
                            if (now - last_abstain_log_ts) >= 5.0:
                                journal.log_balance_read(
                                    source="balance_ocr",
                                    value=None,
                                    raw_text=bal_read.raw_text,
                                    confidence=bal_read.confidence,
                                    runner_up_margin=bal_read.runner_up_margin,
                                    abstained=True,
                                    abstain_reason=bal_read.abstain_reason,
                                )
                                last_abstain_log_ts = now

                    # Closed-loop bet-badge OCR verification (throttled every 0.5s when calibrated).
                    if (
                        self.boxes.bet_badge_roi is not None
                        and self.weapon_switching_enabled
                        and (now - last_bet_badge_ts) >= 0.5
                    ):
                        last_bet_badge_ts = now
                        badge_local = self._to_local_roi(self.boxes.bet_badge_roi, win_origin)
                        badge_read = ocr.read_frame(frame, badge_local, timestamp=now)
                        if badge_read.is_valid and badge_read.value is not None and budget.allowed_bets:
                            val = float(badge_read.value)
                            nearest = min(budget.allowed_bets, key=lambda b: abs(b - val))
                            if abs(nearest - val) <= 0.5:
                                current_weapon_stake = nearest

                    # 3. Continuous 30 FPS target tracking + rival-fire + feature HUD on every fresh frame.
                    if is_fresh_frame or cap_state.last_fresh_frame_id != last_detected_frame_id:
                        targets_local = detector.detect(frame, pf_roi_local, timestamp=now)
                        latest_targets_screen = [
                            TargetState(
                                t.target_id,
                                t.x + win_origin[0],
                                t.y + win_origin[1],
                                t.vx,
                                t.vy,
                                t.ev_score,
                                width=t.width,
                                height=t.height,
                                confidence=t.confidence,
                                label=t.label,
                                multiplier=t.multiplier,
                                is_boss=t.is_boss,
                                timestamp=t.timestamp,
                                track_age_frames=t.track_age_frames,
                                ricochet_bounces=t.ricochet_bounces,
                                species_id=t.species_id,
                                hitbox_radius_px=t.hitbox_radius_px,
                                missed_frames=t.missed_frames,
                                external_damage_score=t.external_damage_score,
                                is_feature_weapon=t.is_feature_weapon,
                            )
                            for t in targets_local
                        ]
                        rival_detector.update(
                            frame,
                            latest_targets_screen,
                            own_seat=self.boxes.seat_index,
                            win_origin=win_origin,
                            timestamp=now,
                        )
                        active_feature_state = feature_detector.detect(
                            frame,
                            seat_index=self.boxes.seat_index,
                            timestamp=now,
                        )
                        centroid_tracker.update(latest_targets_screen, now)
                        active_ids = centroid_tracker.active_ids()
                        universal_policy.prune_stale_targets(active_ids)
                        locked_boss_ids.intersection_update(active_ids)
                        last_detected_frame_id = cap_state.last_fresh_frame_id

                # 3b. SceneGuard failsafe: focus loss, prolonged OCR staleness, frozen disconnect, modal popups.
                scene_check = scene_guard.evaluate(
                    frame_bgr=frame,
                    timestamp=now,
                    window_focused=window_focused,
                    auto_sync_balance=self.auto_sync_balance and (frame is not None),
                    ocr_abstained=frame_ocr_abstained,
                    ocr_valid_reads=ocr_valid_reads,
                    last_valid_ocr_ts=last_valid_ocr_ts,
                )
                current_scene_state = scene_check.state.value
                if scene_check.should_disarm:
                    stop_reason = scene_check.state.value
                    self.fsm.disarm(scene_check.reason)
                    if input_executor is not None:
                        input_executor.flush_pending()
                    journal.log_event(
                        "SCENE_GUARD_DISARM",
                        {"state": scene_check.state.value, "reason": scene_check.reason},
                        state=self.fsm.state.value,
                    )
                    break

                # 4. Periodic 10-second cusum_history persistence.
                if (now - last_cusum_log_ts) >= 10.0:
                    c_pos, c_neg = cusum.snapshot()
                    history.log_cusum(
                        CusumLogRecord(
                            table_fingerprint=self.profile.table_fingerprint,
                            room_name=self.profile.room_name,
                            cusum_pos=c_pos,
                            cusum_neg=c_neg,
                            phase=cusum.phase,
                            multiplier=cusum.multiplier,
                            sample_count=cusum.sample_count,
                            batch_mean=cusum.batch_mean,
                            jackpot_value=jackpot_reader.last_value,
                        )
                    )
                    last_cusum_log_ts = now

                # 5. Active regime, adaptive controller, RL advisor, and budget risk check.
                weapon_switch_on = self.weapon_switching_enabled
                free_aoe_active = (
                    active_feature_state.active and active_feature_state.is_free and weapon_switch_on
                )
                active_phase = (
                    cusum.phase if cusum.sample_count >= cusum.min_samples else preplay_report.phase
                )
                active_mult = (
                    cusum.multiplier
                    if cusum.sample_count >= cusum.min_samples
                    else preplay_report.opening_multiplier
                )
                active_archetype_label = universal_policy.resolve_effective_label(
                    archetype=table_archetype,
                    current_balance_entries=current_balance,
                    cusum_phase=active_phase,
                    free_aoe_weapon_active=free_aoe_active,
                )
                progress = (
                    (current_balance - self.anchor_balance) / max(self.target_profit, 1e-6)
                )
                recent_yield = (
                    (total_returned / total_wagered) if total_wagered > 0.0 else cusum.batch_mean
                )
                rl_rec = rl_policy.recommend(
                    [progress, active_mult, recent_yield, rtt_estimator.estimate_ms / 500.0]
                )
                adj = adaptive.compute(
                    progress=progress,
                    cusum_phase=active_phase,
                    recent_yield=recent_yield,
                    cusum_multiplier=active_mult,
                    rl_stake_multiplier=rl_rec.stake_multiplier,
                    rl_ev_bias=rl_rec.ev_bias,
                )
                last_mode = adj.mode_label
                last_cadence_ms = adj.shot_interval_ms

                budget_decision = budget.evaluate(
                    current_balance,
                    cusum_multiplier=adj.stake_multiplier,
                )
                last_stake = budget_decision.stake if budget_decision.allow_fire else 0.0
                if not budget_decision.allow_fire:
                    stop_reason = budget_decision.reason
                    self.fsm.disarm(stop_reason)
                    journal.log_event(
                        "BUDGET_HALT",
                        {
                            "reason": stop_reason,
                            "current_balance": current_balance,
                            "peak_balance": budget.peak_balance,
                            "anchor_balance": self.anchor_balance,
                        },
                        state=self.fsm.state.value,
                    )
                    break

                # 6. Human pacing check (automatic micro-pauses, cold cooldowns, full breaks).
                pace = pacing.evaluate(adj.shot_interval_ms, now=now)
                if pace.should_rest:
                    if self.fsm.state == SessionState.Firing:
                        self.fsm.transition(SessionState.Armed, f"Resting: {pace.reason}")
                    iter_ms = (time.monotonic() - iter_start) * 1000.0
                    ema_loop_ms = iter_ms if ema_loop_ms == 0.0 else (0.8 * ema_loop_ms + 0.2 * iter_ms)
                    self._publish_snapshot(
                        LiveStatusSnapshot(
                            state=self.fsm.state.value,
                            mode=last_mode,
                            archetype_label=active_archetype_label,
                            break_remaining_s=pace.rest_remaining_s,
                            break_reason=pace.reason,
                            backend=cap_state.capturer.backend,
                            rtt_ms=rtt_estimator.estimate_ms,
                            param_generation=self.learned_generation,
                            anchor_balance=self.anchor_balance,
                            current_balance=current_balance,
                            goal_balance=self.goal_balance,
                            stake=last_stake,
                            cadence_ms=last_cadence_ms,
                            preplay_phase=preplay_report.phase,
                            live_qsum_phase=cusum.phase,
                            cusum_multiplier=active_mult,
                            jackpot_last=jackpot_reader.last_value,
                            jackpot_peak=jackpot_reader.peak_value,
                            seat_index=self.boxes.seat_index,
                            shots_fired=shots_fired,
                            capture_recoveries=cap_state.capture_recoveries,
                            status_message=f"Pacing rest ({pace.reason}: {pace.rest_remaining_s:.1f}s)",
                            loop_ms=round(ema_loop_ms, 2),
                            ocr_valid_reads=ocr_valid_reads,
                            ocr_abstained_reads=ocr_abstained_reads,
                            weapon_switching_enabled=weapon_switch_on,
                            scene_state=current_scene_state,
                            active_feature=active_feature_state.weapon_type,
                        )
                    )
                    self._stop_event.wait(min(0.25, max(0.05, pace.rest_remaining_s)))
                    continue

                # 7. Target selection + ETK/TTE + archetype policy + LOS/ricochet/AoE + gated shot emission.
                status_msg = "Scanning playfield..."
                pf_bounds = (
                    float(pf_roi_screen[0]),
                    float(pf_roi_screen[1]),
                    float(pf_roi_screen[2]),
                    float(pf_roi_screen[3]),
                )
                if not scene_check.allow_fire:
                    if self.fsm.state == SessionState.Firing:
                        self.fsm.transition(SessionState.Armed, f"Scene paused: {scene_check.reason}")
                    if input_executor is not None:
                        input_executor.flush_pending()
                    status_msg = f"Paused ({scene_check.state.value}: {scene_check.reason})"
                elif (
                    frame is not None
                    and now >= next_shot_allowed_ts
                    and not (self.async_input and input_executor is not None and input_executor.is_busy)
                ):
                    chosen: TargetState | None = None
                    chosen_engage = None
                    chosen_los = None
                    chosen_etk_s: float | None = None
                    aim_x: float | None = None
                    aim_y: float | None = None
                    used_ricochet = False
                    pre_clicks: list[tuple[float, float]] = []

                    if free_aoe_active and latest_targets_screen:
                        if active_feature_state.weapon_type in ("LASER", "DRILL"):
                            aoe_sol = aoe_solver.best_beam_angle(
                                float(turret_origin[0]),
                                float(turret_origin[1]),
                                latest_targets_screen,
                                bounds=pf_bounds,
                            )
                        else:
                            aoe_sol = aoe_solver.best_splash_point(
                                latest_targets_screen,
                                bounds=pf_bounds,
                            )
                        if aoe_sol is not None and not point_in_forbidden_zones(
                            aoe_sol.aim_x,
                            aoe_sol.aim_y,
                            active_forbidden_zones,
                            margin_px=6.0,
                        ):
                            chosen = max(latest_targets_screen, key=lambda t: t.ev_score)
                            chosen_engage = universal_policy.evaluate_target(
                                EngageObservation(
                                    target_id=chosen.target_id,
                                    seconds_alive=centroid_tracker.seconds_alive(chosen.target_id, now),
                                    current_balance_entries=current_balance,
                                    cusum_phase=active_phase,
                                    cusum_multiplier=adj.stake_multiplier,
                                    free_aoe_weapon_active=True,
                                    cluster_size=aoe_sol.covered_count,
                                    is_boss_target=chosen.is_boss,
                                    table_name=self.profile.name,
                                    weapon_switching_enabled=weapon_switch_on,
                                ),
                                archetype=table_archetype,
                            )
                            active_archetype_label = chosen_engage.effective_label
                            aim_x, aim_y = aoe_sol.aim_x, aoe_sol.aim_y
                            chosen_etk_s = 0.0
                    else:
                        ranked_targets = self._rank_targets(
                            latest_targets_screen,
                            float(turret_origin[0]),
                            float(turret_origin[1]),
                            min_ev_threshold=adj.min_ev_threshold,
                            ev_distance_weight=ev_distance_weight,
                        )
                        in_recovery = (
                            current_balance < universal_policy.recovery_mode_threshold_entries
                            or active_phase == "COLD"
                        )
                        effective_arch = (
                            TableArchetype.SCHOOLING_FARM if in_recovery else table_archetype
                        )
                        arch_rule = universal_policy.get_rule(effective_arch)
                        for candidate in ranked_targets:
                            secs_alive = centroid_tracker.seconds_alive(candidate.target_id, now)
                            etk_res = etk_evaluator.evaluate(
                                candidate,
                                pf_bounds,
                                cadence_ms=adj.shot_interval_ms,
                                bullets_already_fired=universal_policy.bullets_fired(
                                    candidate.target_id
                                ),
                                max_bullets=arch_rule.max_bullets_per_target,
                                free_aoe_active=False,
                            )
                            engage = universal_policy.evaluate_target(
                                EngageObservation(
                                    target_id=candidate.target_id,
                                    seconds_alive=secs_alive,
                                    current_balance_entries=current_balance,
                                    cusum_phase=active_phase,
                                    cusum_multiplier=adj.stake_multiplier,
                                    free_aoe_weapon_active=False,
                                    cluster_size=len(latest_targets_screen),
                                    is_boss_target=candidate.is_boss,
                                    table_name=self.profile.name,
                                    weapon_switching_enabled=weapon_switch_on,
                                    external_damage_score=candidate.external_damage_score,
                                    time_to_exit_s=etk_res.time_to_exit_s,
                                    estimated_ttk_s=etk_res.estimated_ttk_s,
                                ),
                                archetype=table_archetype,
                            )
                            active_archetype_label = engage.effective_label
                            if not engage.allow_fire:
                                continue

                            prefer_ricochet = self.config.max_ricochet_bounces >= 1 and (
                                candidate.ricochet_bounces > 0 or adj.mode_label == "PRESSING"
                            )
                            los_res = los_analyzer.resolve_aim(
                                float(turret_origin[0]),
                                float(turret_origin[1]),
                                candidate,
                                latest_targets_screen,
                                solver=ballistics,
                                rtt_ms=rtt_estimator.estimate_ms,
                                bounds=pf_bounds,
                                prefer_ricochet=prefer_ricochet,
                                forbidden_zones=active_forbidden_zones,
                            )
                            if los_res.aim_blocked_by_forbidden or point_in_forbidden_zones(
                                los_res.aim_point.x,
                                los_res.aim_point.y,
                                active_forbidden_zones,
                                margin_px=6.0,
                            ):
                                if (now - last_forbidden_log_ts) >= 3.0:
                                    journal.log_event(
                                        "FORBIDDEN_ZONE_BLOCKED",
                                        {
                                            "target_id": candidate.target_id,
                                            "aim_x": round(los_res.aim_point.x, 1),
                                            "aim_y": round(los_res.aim_point.y, 1),
                                        },
                                        state=self.fsm.state.value,
                                    )
                                    last_forbidden_log_ts = now
                                continue

                            chosen = candidate
                            chosen_engage = engage
                            chosen_los = los_res
                            chosen_etk_s = etk_res.estimated_ttk_s
                            aim_x = los_res.aim_point.x
                            aim_y = los_res.aim_point.y
                            used_ricochet = los_res.used_ricochet
                            break

                    if chosen is not None and chosen_engage is not None and not self.fsm.is_estop_latched:
                        requested_bet = (
                            chosen_engage.desired_bet_entries
                            if weapon_switch_on
                            else self.base_bet
                        )
                        shot_budget = budget.evaluate(
                            current_balance,
                            cusum_multiplier=adj.stake_multiplier,
                            desired_bet=requested_bet,
                            allow_zero_cost=chosen_engage.free_aoe_active and weapon_switch_on,
                        )
                        last_stake = shot_budget.stake if shot_budget.allow_fire else 0.0
                        if not shot_budget.allow_fire:
                            stop_reason = shot_budget.reason
                            self.fsm.disarm(stop_reason)
                            journal.log_event(
                                "BUDGET_HALT",
                                {
                                    "reason": stop_reason,
                                    "current_balance": current_balance,
                                    "peak_balance": budget.peak_balance,
                                    "anchor_balance": self.anchor_balance,
                                },
                                state=self.fsm.state.value,
                            )
                            break

                        if weapon_switch_on and shot_budget.stake > 0.0:
                            if self.async_input and input_executor is not None:
                                current_weapon_stake, wpn_clicks = self._plan_turret_weapon_switch(
                                    current_stake=current_weapon_stake,
                                    target_stake=shot_budget.stake,
                                    allowed_bets=budget.allowed_bets,
                                    journal=journal,
                                )
                                pre_clicks.extend(wpn_clicks)
                            else:
                                current_weapon_stake = self._sync_turret_weapon(
                                    current_stake=current_weapon_stake,
                                    target_stake=shot_budget.stake,
                                    allowed_bets=budget.allowed_bets,
                                    journal=journal,
                                )

                        if (
                            chosen_los is not None
                            and not chosen_los.clear_direct
                            and not chosen_los.ricochet_clear
                            and chosen.is_boss
                            and self.boxes.lock_on_origin is not None
                            and weapon_switch_on
                            and chosen.target_id not in locked_boss_ids
                        ):
                            pre_clicks.append(
                                (
                                    float(self.boxes.lock_on_origin[0]),
                                    float(self.boxes.lock_on_origin[1]),
                                )
                            )
                            locked_boss_ids.add(chosen.target_id)

                        if self.fsm.state == SessionState.Armed:
                            self.fsm.transition(SessionState.Firing, "Target acquired")

                        if self.fsm.is_firing_allowed and aim_x is not None and aim_y is not None:
                            if point_in_forbidden_zones(
                                float(aim_x),
                                float(aim_y),
                                active_forbidden_zones,
                                margin_px=0.0,
                            ):
                                fired = False
                            elif self.async_input and input_executor is not None:
                                fired = input_executor.submit(
                                    FireCommand(
                                        aim_x=float(aim_x),
                                        aim_y=float(aim_y),
                                        target_id=chosen.target_id,
                                        created_ts=now,
                                        hitbox_radius_px=chosen.hitbox_radius_px,
                                        turret_origin=(
                                            float(turret_origin[0]),
                                            float(turret_origin[1]),
                                        ),
                                        bounds=pf_bounds,
                                        forbidden_zones=active_forbidden_zones,
                                        expiry_s=0.35,
                                        pre_clicks=tuple(pre_clicks),
                                    )
                                )
                            elif self.dry_run:
                                fired = True
                            else:
                                for px, py in pre_clicks:
                                    if self.fsm.is_estop_latched or self._stop_event.is_set():
                                        break
                                    self._click_fn(px, py)
                                    self._stop_event.wait(0.025)
                                if self.smooth_cursor and cursor_controller is not None:
                                    fired, aim_x, aim_y = cursor_controller.move_and_click(
                                        float(aim_x),
                                        float(aim_y),
                                        target_id=chosen.target_id,
                                        hitbox_radius_px=chosen.hitbox_radius_px,
                                        turret_origin=(
                                            float(turret_origin[0]),
                                            float(turret_origin[1]),
                                        ),
                                        bounds=pf_bounds,
                                        forbidden_zones=active_forbidden_zones,
                                        stop_event=self._stop_event,
                                        click_fn=lambda x, y, _h: bool(self._click_fn(x, y)),
                                    )
                                else:
                                    fired = bool(self._click_fn(float(aim_x), float(aim_y)))

                            if fired:
                                shots_fired += 1
                                if not chosen_engage.free_aoe_active:
                                    universal_policy.record_bullet_fired(chosen.target_id)
                                if shot_budget.stake > 0.0:
                                    pending_ledger.record_dispatch(
                                        ts=now,
                                        stake=shot_budget.stake,
                                        balance_before=current_balance,
                                    )
                                pacing.record_shot(is_cold=(active_phase == "COLD"))
                                next_shot_allowed_ts = now + (pace.jittered_interval_ms / 1000.0)
                                journal.log_shot(
                                    target_id=chosen.target_id,
                                    aim_x=float(aim_x),
                                    aim_y=float(aim_y),
                                    stake=shot_budget.stake,
                                    balance_before=current_balance,
                                    rtt_ms=rtt_estimator.estimate_ms,
                                    cusum_phase=active_phase,
                                    mode_label=adj.mode_label,
                                    species_label=chosen.species_id,
                                    los_ricochet=used_ricochet,
                                    etk_s=chosen_etk_s,
                                )
                                tag = "BANK" if used_ricochet else ("AOE" if free_aoe_active else "DIR")
                                status_msg = (
                                    f"{'DRY-FIRE' if self.dry_run else 'FIRED'} "
                                    f"[{active_archetype_label}/{tag}] T#{chosen.target_id} -> "
                                    f"({float(aim_x):.0f}, {float(aim_y):.0f})"
                                )
                elif frame is None:
                    status_msg = "Awaiting capture frame..."

                iter_elapsed = time.monotonic() - iter_start
                iter_ms = iter_elapsed * 1000.0
                ema_loop_ms = iter_ms if ema_loop_ms == 0.0 else (0.8 * ema_loop_ms + 0.2 * iter_ms)

                self._publish_snapshot(
                    LiveStatusSnapshot(
                        state=self.fsm.state.value,
                        mode=last_mode,
                        archetype_label=active_archetype_label,
                        break_remaining_s=0.0,
                        break_reason="",
                        backend=cap_state.capturer.backend,
                        rtt_ms=rtt_estimator.estimate_ms,
                        param_generation=self.learned_generation,
                        anchor_balance=self.anchor_balance,
                        current_balance=current_balance,
                        goal_balance=self.goal_balance,
                        stake=last_stake,
                        cadence_ms=pace.jittered_interval_ms,
                        preplay_phase=preplay_report.phase,
                        live_qsum_phase=cusum.phase,
                        cusum_multiplier=active_mult,
                        jackpot_last=jackpot_reader.last_value,
                        jackpot_peak=jackpot_reader.peak_value,
                        seat_index=self.boxes.seat_index,
                        shots_fired=shots_fired,
                        capture_recoveries=cap_state.capture_recoveries,
                        status_message=status_msg,
                        loop_ms=round(ema_loop_ms, 2),
                        ocr_valid_reads=ocr_valid_reads,
                        ocr_abstained_reads=ocr_abstained_reads,
                        weapon_switching_enabled=weapon_switch_on,
                        scene_state=current_scene_state,
                        active_feature=active_feature_state.weapon_type,
                    )
                )
                remaining_sleep = max(0.002, TARGET_LOOP_PERIOD_S - iter_elapsed)
                self._stop_event.wait(remaining_sleep)
        except Exception as exc:
            stop_reason = f"WORKER_ERROR:{type(exc).__name__}"
            self.fsm.refuse(stop_reason)
            try:
                journal.log_event(
                    "WORKER_ERROR",
                    {"error_type": type(exc).__name__, "message": str(exc)},
                    state=self.fsm.state.value,
                )
            except Exception:
                pass
        finally:
            if input_executor is not None:
                input_executor.stop(timeout=1.0)
            if self._stop_reason_override is not None and stop_reason == "MANUAL_STOP":
                stop_reason = self._stop_reason_override
            if self.fsm.state in (SessionState.Armed, SessionState.Firing):
                self.fsm.disarm(stop_reason)

            # Log final CUSUM snapshot and session outcome.
            c_pos, c_neg = cusum.snapshot()
            try:
                history.log_cusum(
                    CusumLogRecord(
                        table_fingerprint=self.profile.table_fingerprint,
                        room_name=self.profile.room_name,
                        cusum_pos=c_pos,
                        cusum_neg=c_neg,
                        phase=cusum.phase,
                        multiplier=cusum.multiplier,
                        sample_count=cusum.sample_count,
                        batch_mean=cusum.batch_mean,
                        jackpot_value=jackpot_reader.last_value,
                    )
                )
                history.log_session_outcome(
                    table_fingerprint=self.profile.table_fingerprint,
                    room_name=self.profile.room_name,
                    platform_name=self.profile.platform,
                    profile_name=self.profile.name,
                    tree_sha256=self.tree_sha256,
                    learned_generation=self.learned_generation,
                    stop_reason=stop_reason,
                    anchor_balance=self.anchor_balance,
                    final_balance=current_balance,
                    peak_balance=budget.peak_balance,
                    max_drawdown_percent=budget.drawdown_percent,
                    shots_fired=shots_fired,
                    final_phase=cusum.phase,
                    jackpot_peak=jackpot_reader.peak_value,
                    capture_recoveries=cap_state.capture_recoveries,
                )
            except Exception:
                pass

            # Always write concise 1-page post-session debrief.
            try:
                perf_note = (
                    f"Archetype: {table_archetype.value} ({active_archetype_label}) | "
                    f"Weapons: {'ON' if self.weapon_switching_enabled else 'OFF'} | "
                    f"Scene: {current_scene_state} | "
                    f"Loop EMA: {ema_loop_ms:.2f} ms | "
                    f"OCR valid/abstained: {ocr_valid_reads}/{ocr_abstained_reads}"
                )
                write_session_debrief(
                    self.debrief_path,
                    tree_sha256=self.tree_sha256,
                    platform=self.profile.platform,
                    profile=f"{self.profile.name} ({self.profile.room_name})",
                    learned_generation=self.learned_generation,
                    stop_reason=stop_reason,
                    anchor_balance=self.anchor_balance,
                    final_balance=current_balance,
                    goal_balance=self.goal_balance,
                    shots_fired=shots_fired,
                    qsum_phase=cusum.phase,
                    jackpot_ocr_peak=jackpot_reader.peak_value,
                    capture_recoveries=cap_state.capture_recoveries,
                    notes=perf_note,
                )
            except Exception:
                pass

            # Optional bounded soft-parameter recursive tuning step after session close.
            if self.auto_tune and shots_fired > 0:
                net_ratio = (current_balance - self.anchor_balance) / max(self.target_profit, 1.0)
                obs_dd = budget.drawdown_percent

                def _session_eval(params: dict[str, float]) -> EvaluationMetrics:
                    h_pen = abs(params["cusum_threshold_h"] - cusum_h) * 0.05
                    slack_pen = abs(params["cusum_drift_slack"] - cusum_slack) * 0.05
                    return EvaluationMetrics(
                        composite_score=net_ratio - h_pen - slack_pen,
                        max_drawdown_percent=obs_dd,
                    )

                try:
                    tune_res = run_recursive_improvement_step(
                        _session_eval,
                        learned_params_path=self.learned_params_path,
                        ledger_path=self.ledger_path,
                    )
                    self.learned_generation = tune_res.generation
                except Exception:
                    pass

            cap_state.capturer.close()
            journal.close()
            history.close()

            self._publish_snapshot(
                LiveStatusSnapshot(
                    state=self.fsm.state.value,
                    mode=last_mode,
                    archetype_label=active_archetype_label,
                    break_remaining_s=0.0,
                    break_reason="",
                    backend=cap_state.capturer.backend,
                    rtt_ms=rtt_estimator.estimate_ms,
                    param_generation=self.learned_generation,
                    anchor_balance=self.anchor_balance,
                    current_balance=current_balance,
                    goal_balance=self.goal_balance,
                    stake=0.0,
                    cadence_ms=last_cadence_ms,
                    preplay_phase=preplay_report.phase,
                    live_qsum_phase=cusum.phase,
                    cusum_multiplier=cusum.multiplier,
                    jackpot_last=jackpot_reader.last_value,
                    jackpot_peak=jackpot_reader.peak_value,
                    seat_index=self.boxes.seat_index,
                    shots_fired=shots_fired,
                    capture_recoveries=cap_state.capture_recoveries,
                    stop_reason=stop_reason,
                    status_message=f"Stopped ({stop_reason})",
                    loop_ms=round(ema_loop_ms, 2),
                    ocr_valid_reads=ocr_valid_reads,
                    ocr_abstained_reads=ocr_abstained_reads,
                    weapon_switching_enabled=self.weapon_switching_enabled,
                    scene_state=current_scene_state,
                    active_feature=active_feature_state.weapon_type,
                )
            )
