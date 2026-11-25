"""Composition root runtime wiring and startup provenance/DPI verification."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Callable

from budget.policy import BudgetPolicyEngine
from capture.dxgi import FrameCapturer, get_system_dpi_scale
from config.profiles import find_profile_by_fingerprint, load_learned_params
from harness.types import JoeFishConfig, SessionState
from policy.cusum import PageHinkleyCusum
from predict.ballistics import BallisticsSolver, RollingRttEstimator
from safety.provenance import compute_tree_fingerprint, load_and_verify_config
from safety.session_fsm import JoeFishSessionFsm
from telemetry.journal import TelemetryJournal
from vision.balance_reader import VerifiedBalanceReader


DPI_MISMATCH_TOLERANCE: float = 0.01


def resolve_bundled_path(rel_path: str | Path) -> Path:
    """Resolve a path directly, under sys._MEIPASS when frozen, or relative to repo root."""
    candidate = Path(rel_path)
    if candidate.is_file() or candidate.is_absolute():
        return candidate
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / candidate
        if bundled.exists():
            return bundled
    repo_root = Path(__file__).resolve().parent.parent
    repo_candidate = repo_root / candidate
    if repo_candidate.exists():
        return repo_candidate
    return candidate


class JoeFishRuntime:
    """Verified runtime container wiring capture, vision, predict, policy, budget, safety, telemetry."""

    def __init__(
        self,
        root: str | Path,
        config_path: str | Path,
        anchor_balance: float,
        *,
        journal_path: str | Path = "telemetry/live_session/session.db",
        learned_params_path: str | Path = "config/learned_params.json",
        system_dpi_fn: Callable[[], float] | None = None,
        check_dpi_on_all_platforms: bool = False,
    ) -> None:
        self.root: Path = Path(root).resolve()
        self.config_path: Path = resolve_bundled_path(config_path)
        self.anchor_balance: float = float(anchor_balance)

        self.fsm: JoeFishSessionFsm = JoeFishSessionFsm()
        self.tree_sha256: str = compute_tree_fingerprint(self.root)
        self.config: JoeFishConfig = load_and_verify_config(self.config_path)
        self.learned_generation, self.learned_params = load_learned_params(learned_params_path)

        self.journal: TelemetryJournal = TelemetryJournal(journal_path)
        self.journal.log_event(
            "RUNTIME_INIT",
            {
                "tree_sha256": self.tree_sha256,
                "config_path": str(self.config_path),
                "table_fingerprint": self.config.table_fingerprint,
                "room_name": self.config.room_name,
                "learned_generation": self.learned_generation,
            },
            state=self.fsm.state.value,
        )

        # Enforce startup Windows DPI scale check (> 0.01 divergence fails closed).
        dpi_fn = system_dpi_fn or get_system_dpi_scale
        self.system_dpi_scale: float = float(dpi_fn())
        if sys.platform == "win32" or check_dpi_on_all_platforms or system_dpi_fn is not None:
            divergence = abs(self.system_dpi_scale - float(self.config.dpi_scale))
            if divergence > DPI_MISMATCH_TOLERANCE:
                self.fsm.refuse("DPI_SCALE_MISMATCH")
                self.journal.log_event(
                    "DPI_SCALE_MISMATCH",
                    {
                        "system_dpi_scale": self.system_dpi_scale,
                        "config_dpi_scale": float(self.config.dpi_scale),
                        "divergence": round(divergence, 6),
                    },
                    state=self.fsm.state.value,
                )
                self.journal.close()
                raise RuntimeError(
                    f"DPI_SCALE_MISMATCH: system={self.system_dpi_scale:.4f} vs "
                    f"config={self.config.dpi_scale:.4f} (divergence={divergence:.4f} > 0.01)"
                )

        # Apply strictly soft learned-parameter overrides (never Tier-1 safety floors).
        cusum_h = float(self.learned_params.get("cusum_threshold_h", self.config.cusum_threshold_h))
        cusum_slack = float(
            self.learned_params.get("cusum_drift_slack", self.config.cusum_drift_slack)
        )
        lead_bias_ms = float(self.learned_params.get("ballistics_lead_bias_ms", 0.0))

        self.capturer: FrameCapturer = FrameCapturer(
            use_dxgi=self.config.dxgi_gpu_capture_enabled
        )
        self.balance_reader: VerifiedBalanceReader = VerifiedBalanceReader(
            min_confidence=self.config.min_digit_confidence_floor,
            min_margin=self.config.min_best_runner_up_margin,
            abstain_on_decimals=self.config.abstain_on_decimals,
        )
        self.rtt_estimator: RollingRttEstimator = RollingRttEstimator()
        self.ballistics: BallisticsSolver = BallisticsSolver(
            max_bounces=self.config.max_ricochet_bounces,
            lead_bias_ms=lead_bias_ms,
        )
        self.cusum: PageHinkleyCusum = PageHinkleyCusum(
            h=cusum_h,
            drift_slack=cusum_slack,
            min_samples=self.config.cusum_min_samples,
        )
        matched_profile = find_profile_by_fingerprint(self.config.table_fingerprint)
        self.budget: BudgetPolicyEngine = BudgetPolicyEngine(
            anchor_balance=self.anchor_balance,
            base_bet=self.config.base_bet,
            target_profit=self.config.target_profit,
            max_drawdown_percent=self.config.max_drawdown_percent,
            allowed_bets=matched_profile.allowed_bets if matched_profile is not None else None,
        )

        # Progress FSM through verified startup sequence into Armed.
        for next_state, reason in (
            (SessionState.Finding, "runtime startup verified"),
            (SessionState.ProofShot, "runtime proof readiness"),
            (SessionState.Verifying, "runtime safety verification"),
            (SessionState.Armed, "runtime armed"),
        ):
            if not self.fsm.transition(next_state, reason):
                self.fsm.refuse(f"Failed startup transition to {next_state.value}")
                self.close()
                raise RuntimeError(f"Failed to transition FSM to {next_state.value}")

        self.journal.log_event(
            "RUNTIME_ARMED",
            {
                "backend": self.capturer.backend,
                "anchor_balance": self.anchor_balance,
                "base_bet": self.config.base_bet,
                "target_profit": self.config.target_profit,
                "cusum_h": cusum_h,
                "cusum_slack": cusum_slack,
            },
            state=self.fsm.state.value,
        )

    def close(self) -> None:
        """Cleanly release capture and telemetry journal resources."""
        try:
            if hasattr(self, "capturer") and self.capturer is not None:
                self.capturer.close()
        finally:
            if hasattr(self, "journal") and self.journal is not None:
                self.journal.close()

    def __enter__(self) -> JoeFishRuntime:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
