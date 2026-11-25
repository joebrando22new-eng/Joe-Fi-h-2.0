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
from harness.types import JoeFishConfig, SessionState, TargetState
from harness.wire import resolve_bundled_path
from input.emit import click_screen
from policy.adaptive_controller import OnTheFlyAdaptiveController
from policy.cusum import PageHinkleyCusum
from policy.pacing import HumanPacingScheduler
from policy.preplay_cusum import PrePlayCusumIdentifier
from policy.rl_policy import RlPolicyWrapper
from predict.ballistics import BallisticsSolver, RollingRttEstimator
from safety.provenance import compute_tree_fingerprint, load_and_verify_config
from safety.session_fsm import JoeFishSessionFsm
from telemetry.debrief import write_session_debrief
from telemetry.history_store import CusumLogRecord, PersistentHistoryStore
from telemetry.journal import TelemetryJournal
from tools.recursive_tuner import EvaluationMetrics, run_recursive_improvement_step
from vision.balance_reader import VerifiedBalanceReader
from vision.box_store import PersistedBoxStore, SavedBoxes
from vision.live_vision import JackpotOcrReader, LiveGoldChannelOcr, MotionTargetDetector
from vision.neural_onnx import OnnxDigitClassifier
from vision.template_calibrator import DigitTemplateCalibrator


@dataclass(frozen=True)
class LiveStatusSnapshot:
    """Thread-safe telemetry snapshot displayed by the GUI info panel or CLI."""

    state: str = SessionState.Idle.value
    mode: str = "BALANCED"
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

        self.templates_path: Path = Path(templates_path)
        self.boxes_path: Path = Path(boxes_path)
        self.journal_path: Path = Path(journal_path)
        self.history_db_path: Path = Path(history_db_path)
        self.debrief_path: Path = Path(debrief_path)
        self.ledger_path: Path = Path(ledger_path)

        self.window_rect: tuple[int, int, int, int] = window_rect or (0, 0, 1280, 720)
        self.boxes: SavedBoxes = boxes or PersistedBoxStore(self.boxes_path).load()
        self.fsm: JoeFishSessionFsm = fsm or JoeFishSessionFsm()
        self._on_status = on_status
        self._capturer_factory: Callable[[bool], FrameCapturer] = (
            capturer_factory or (lambda dxgi: FrameCapturer(use_dxgi=dxgi))
        )
        self._click_fn: Callable[[float, float], bool] = click_fn or click_screen
        self._injected_ocr: Any | None = ocr
        self._injected_detector: Any | None = detector

        self._stop_event = threading.Event()
        self._stop_reason_override: str | None = None
        self._status_lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._snapshot: LiveStatusSnapshot = LiveStatusSnapshot(
            state=self.fsm.state.value,
            param_generation=self.learned_generation,
            anchor_balance=self.anchor_balance,
            current_balance=self.anchor_balance,
            goal_balance=self.goal_balance,
            stake=self.base_bet,
            seat_index=self.boxes.seat_index,
            status_message="Initialized",
        )

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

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

    def _resolve_rois(
        self,
    ) -> tuple[
        tuple[int, int],
        tuple[int, int, int, int],
        tuple[int, int, int, int],
        tuple[int, int, int, int],
    ]:
        default_turret, default_bal, default_jp, default_safe_pf = WindowHooker.seat_geometry(
            self.window_rect, self.boxes.seat_index
        )
        turret = self.boxes.turret_origin or default_turret
        balance_roi = self.boxes.balance_roi or default_bal
        jackpot_roi = self.boxes.jackpot_roi or default_jp
        playfield_roi = self.boxes.playfield_roi or default_safe_pf
        return turret, balance_roi, jackpot_roi, playfield_roi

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
    def _select_best_target(
        targets: list[TargetState],
        origin_x: float,
        origin_y: float,
        *,
        min_ev_threshold: float,
        ev_distance_weight: float,
    ) -> TargetState | None:
        best: TargetState | None = None
        best_score = -1.0
        for target in targets:
            if target.ev_score < min_ev_threshold:
                continue
            dist_norm = math.hypot(target.x - origin_x, target.y - origin_y) / 1000.0
            score = target.ev_score / (1.0 + ev_distance_weight * dist_norm)
            if score > best_score:
                best_score = score
                best = target
        return best

    def _run_worker(self) -> None:
        # Soft parameter values from config + learned_params.json (never Tier-1 floors).
        cusum_h = float(self.learned_params.get("cusum_threshold_h", self.config.cusum_threshold_h))
        cusum_slack = float(
            self.learned_params.get("cusum_drift_slack", self.config.cusum_drift_slack)
        )
        lead_bias_ms = float(self.learned_params.get("ballistics_lead_bias_ms", 0.0))
        ev_distance_weight = float(self.learned_params.get("ev_distance_weight", 0.50))

        capturer = self._capturer_factory(self.use_dxgi)
        journal = TelemetryJournal(self.journal_path)
        history = PersistentHistoryStore(self.history_db_path)

        calibrator = DigitTemplateCalibrator(self.templates_path)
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
            )
        )
        jackpot_reader = JackpotOcrReader(ocr)
        detector = (
            self._injected_detector
            if self._injected_detector is not None
            else MotionTargetDetector()
        )

        rtt_estimator = RollingRttEstimator()
        ballistics = BallisticsSolver(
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
        budget = BudgetPolicyEngine(
            anchor_balance=self.anchor_balance,
            base_bet=self.base_bet,
            target_profit=self.target_profit,
            max_drawdown_percent=self.max_drawdown_percent,
            allowed_bets=self.profile.allowed_bets,
        )

        turret_origin, bal_roi_screen, jp_roi_screen, pf_roi_screen = self._resolve_rois()
        win_origin = (self.window_rect[0], self.window_rect[1])
        bal_roi_local = self._to_local_roi(bal_roi_screen, win_origin)
        jp_roi_local = self._to_local_roi(jp_roi_screen, win_origin)
        pf_roi_local = self._to_local_roi(pf_roi_screen, win_origin)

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
            },
            state=self.fsm.state.value,
        )

        # Transition FSM cleanly to Armed if starting from Idle/Disarmed/Refused.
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

        current_balance = self.anchor_balance
        shots_fired = 0
        capture_recoveries = 0
        stop_reason = "MANUAL_STOP"
        last_mode = "BALANCED"
        last_stake = self.base_bet
        last_cadence_ms = 220.0
        total_wagered = 0.0
        total_returned = 0.0

        last_good_frame: np.ndarray | None = None
        last_good_frame_ts: float | None = None
        consecutive_grab_errors = 0
        prev_backend = capturer.backend

        last_shot_dispatch_ts: float | None = None
        last_shot_stake: float = self.base_bet
        last_balance_before_shot: float = current_balance
        last_cusum_log_ts: float = time.monotonic()
        next_shot_allowed_ts: float = 0.0
        start_wall_ts = time.monotonic()

        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                if self.max_seconds is not None and (now - start_wall_ts) >= self.max_seconds:
                    stop_reason = "MAX_DURATION_REACHED"
                    break

                if self.fsm.is_estop_latched:
                    stop_reason = "EMERGENCY_STOP"
                    break

                if self.fsm.state == SessionState.Disarmed:
                    stop_reason = "MANUAL_DISARM"
                    break

                # 1. Capture frame with 2.0s unchanged-frame reuse & mss failover on >=2 errors.
                frame: np.ndarray | None = None
                grab_failed = False
                try:
                    frame = capturer.grab(region=self.window_rect)
                except Exception:
                    grab_failed = True
                    frame = None

                if prev_backend == "dxgi" and capturer.backend == "mss":
                    capture_recoveries += 1
                    journal.log_event(
                        "CAPTURE_FAILOVER_MSS",
                        {"reason": "internal_dxgi_failover", "recoveries": capture_recoveries},
                        state=self.fsm.state.value,
                    )
                prev_backend = capturer.backend

                if frame is not None:
                    last_good_frame = frame
                    last_good_frame_ts = now
                    consecutive_grab_errors = 0
                else:
                    if grab_failed:
                        consecutive_grab_errors += 1
                    stale_elapsed = (
                        now - last_good_frame_ts if last_good_frame_ts is not None else 999.0
                    )
                    if (
                        capturer.backend == "dxgi"
                        and last_good_frame is not None
                        and stale_elapsed <= 2.0
                        and consecutive_grab_errors < 2
                    ):
                        frame = last_good_frame
                    elif capturer.backend == "dxgi" and (
                        consecutive_grab_errors >= 2 or stale_elapsed > 2.0
                    ):
                        capturer.close()
                        capturer = self._capturer_factory(False)
                        prev_backend = capturer.backend
                        capture_recoveries += 1
                        consecutive_grab_errors = 0
                        journal.log_event(
                            "CAPTURE_FAILOVER_MSS",
                            {"reason": "stale_or_repeated_error", "recoveries": capture_recoveries},
                            state=self.fsm.state.value,
                        )
                        try:
                            frame = capturer.grab(region=self.window_rect)
                            if frame is not None:
                                last_good_frame = frame
                                last_good_frame_ts = now
                        except Exception:
                            frame = None
                    elif last_good_frame is not None and stale_elapsed <= 2.0:
                        frame = last_good_frame

                # 2. Live OCR: read-only jackpot banner + auto-sync bankroll -> RTT & CUSUM.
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
                        if bal_read.is_valid and bal_read.value is not None:
                            new_bal = float(bal_read.value)
                            journal.log_balance_read(
                                source="balance_ocr",
                                value=new_bal,
                                raw_text=bal_read.raw_text,
                                confidence=bal_read.confidence,
                                runner_up_margin=bal_read.runner_up_margin,
                                abstained=False,
                            )
                            if (
                                last_shot_dispatch_ts is not None
                                and abs(new_bal - last_balance_before_shot) > 1e-6
                            ):
                                rtt_estimator.observe(last_shot_dispatch_ts, now)
                                payout = max(0.0, new_bal - (last_balance_before_shot - last_shot_stake))
                                return_ratio = payout / max(last_shot_stake, 1e-6)
                                cusum.update(return_ratio)
                                total_wagered += last_shot_stake
                                total_returned += payout
                                last_shot_dispatch_ts = None
                            current_balance = new_bal

                # 3. Periodic 10-second cusum_history persistence.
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

                # 4. Active regime, adaptive controller, RL advisor, and budget risk check.
                active_phase = (
                    cusum.phase if cusum.sample_count >= cusum.min_samples else preplay_report.phase
                )
                active_mult = (
                    cusum.multiplier
                    if cusum.sample_count >= cusum.min_samples
                    else preplay_report.opening_multiplier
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

                # 5. Human pacing check (automatic micro-pauses, cold cooldowns, full breaks).
                pace = pacing.evaluate(adj.shot_interval_ms, now=now)
                if pace.should_rest:
                    if self.fsm.state == SessionState.Firing:
                        self.fsm.transition(SessionState.Armed, f"Resting: {pace.reason}")
                    self._publish_snapshot(
                        LiveStatusSnapshot(
                            state=self.fsm.state.value,
                            mode=last_mode,
                            break_remaining_s=pace.rest_remaining_s,
                            break_reason=pace.reason,
                            backend=capturer.backend,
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
                            capture_recoveries=capture_recoveries,
                            status_message=f"Pacing rest ({pace.reason}: {pace.rest_remaining_s:.1f}s)",
                        )
                    )
                    self._stop_event.wait(min(0.25, max(0.05, pace.rest_remaining_s)))
                    continue

                # 6. Target detection + 1-bounce ballistics intercept + gated shot emission.
                status_msg = "Scanning playfield..."
                if frame is not None and now >= next_shot_allowed_ts:
                    targets_local = detector.detect(frame, pf_roi_local, timestamp=now)
                    targets_screen = [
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
                            timestamp=t.timestamp,
                            track_age_frames=t.track_age_frames,
                        )
                        for t in targets_local
                    ]
                    chosen = self._select_best_target(
                        targets_screen,
                        float(turret_origin[0]),
                        float(turret_origin[1]),
                        min_ev_threshold=adj.min_ev_threshold,
                        ev_distance_weight=ev_distance_weight,
                    )
                    if chosen is not None and not self.fsm.is_estop_latched:
                        prefer_ricochet = self.config.max_ricochet_bounces >= 1 and (
                            chosen.ricochet_bounces > 0 or adj.mode_label == "PRESSING"
                        )
                        aim = ballistics.solve_intercept(
                            float(turret_origin[0]),
                            float(turret_origin[1]),
                            chosen,
                            rtt_ms=rtt_estimator.estimate_ms,
                            bounds=(
                                float(pf_roi_screen[0]),
                                float(pf_roi_screen[1]),
                                float(pf_roi_screen[2]),
                                float(pf_roi_screen[3]),
                            ),
                            prefer_ricochet=prefer_ricochet,
                        )
                        if self.fsm.state == SessionState.Armed:
                            self.fsm.transition(SessionState.Firing, "Target acquired")

                        if self.fsm.is_firing_allowed:
                            fired = True if self.dry_run else self._click_fn(aim.x, aim.y)
                            if fired:
                                shots_fired += 1
                                last_shot_dispatch_ts = now
                                last_shot_stake = budget_decision.stake
                                last_balance_before_shot = current_balance
                                pacing.record_shot(is_cold=(active_phase == "COLD"))
                                next_shot_allowed_ts = now + (pace.jittered_interval_ms / 1000.0)
                                journal.log_shot(
                                    target_id=chosen.target_id,
                                    aim_x=aim.x,
                                    aim_y=aim.y,
                                    stake=budget_decision.stake,
                                    balance_before=current_balance,
                                    rtt_ms=rtt_estimator.estimate_ms,
                                    cusum_phase=active_phase,
                                    mode_label=adj.mode_label,
                                )
                                status_msg = (
                                    f"{'DRY-FIRE' if self.dry_run else 'FIRED'} "
                                    f"T#{chosen.target_id} -> ({aim.x:.0f}, {aim.y:.0f})"
                                )
                elif frame is None:
                    status_msg = "Awaiting capture frame..."

                self._publish_snapshot(
                    LiveStatusSnapshot(
                        state=self.fsm.state.value,
                        mode=last_mode,
                        break_remaining_s=0.0,
                        break_reason="",
                        backend=capturer.backend,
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
                        capture_recoveries=capture_recoveries,
                        status_message=status_msg,
                    )
                )
                self._stop_event.wait(0.03)
        finally:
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
                    capture_recoveries=capture_recoveries,
                )
            except Exception:
                pass

            # Always write concise 1-page post-session debrief.
            try:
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
                    capture_recoveries=capture_recoveries,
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

            capturer.close()
            journal.close()
            history.close()

            self._publish_snapshot(
                LiveStatusSnapshot(
                    state=self.fsm.state.value,
                    mode=last_mode,
                    break_remaining_s=0.0,
                    break_reason="",
                    backend=capturer.backend,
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
                    capture_recoveries=capture_recoveries,
                    stop_reason=stop_reason,
                    status_message=f"Stopped ({stop_reason})",
                )
            )
