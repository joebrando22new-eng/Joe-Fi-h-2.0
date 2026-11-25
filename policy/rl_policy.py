"""Optional ONNX RL policy advisor falling back cleanly to deterministic defaults."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np


MIN_STAKE_MULTIPLIER: float = 0.5
MAX_STAKE_MULTIPLIER: float = 1.5
MAX_EV_BIAS_ABS: float = 0.5


@dataclass(frozen=True)
class RlRecommendation:
    """Soft-parameter RL recommendation (never overrides Tier-1 safety floors)."""

    active: bool
    stake_multiplier: float
    ev_bias: float
    status: str


def _resolve_model_path(model_path: str | Path) -> Path:
    candidate = Path(model_path)
    if candidate.is_file() or candidate.is_absolute():
        return candidate
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / candidate
        if bundled.is_file():
            return bundled
    return candidate


class RlPolicyWrapper:
    """Optional ONNX Runtime policy wrapper with fail-safe deterministic fallback.

    Returns ``RlRecommendation(active=False, stake_multiplier=1.0, ev_bias=0.0, status=...)``
    whenever disabled or the ``.onnx`` model file does not exist on disk. Never fabricates
    dummy model weights.
    """

    def __init__(
        self,
        model_path: str | Path = "models/rl_policy.onnx",
        enabled: bool = False,
    ) -> None:
        self.model_path: Path = Path(model_path)
        self._resolved_path: Path = _resolve_model_path(self.model_path)
        self._enabled: bool = bool(enabled)
        self._session: Any | None = None
        self._input_name: str | None = None
        self._available: bool = False
        self._status: str = "DISABLED" if not self._enabled else "NO_MODEL_FILE"

        if not self._enabled:
            return

        if not self._resolved_path.is_file():
            self._status = "NO_MODEL_FILE"
            return

        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError:
            self._status = "ONNXRUNTIME_NOT_INSTALLED"
            return

        try:
            session = ort.InferenceSession(
                str(self._resolved_path),
                providers=["CPUExecutionProvider"],
            )
            inputs = session.get_inputs()
            if not inputs:
                self._status = "INVALID_MODEL_NO_INPUTS"
                return
            self._session = session
            self._input_name = inputs[0].name
            self._available = True
            self._status = "READY"
        except Exception as exc:
            self._session = None
            self._available = False
            self._status = f"LOAD_ERROR: {exc}"

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def available(self) -> bool:
        return self._available

    @property
    def status(self) -> str:
        return self._status

    def recommend(self, features: Sequence[float] | None = None) -> RlRecommendation:
        """Return an RL recommendation or deterministic fallback ``(False, 1.0, 0.0)``."""
        if not self._enabled:
            return RlRecommendation(
                active=False,
                stake_multiplier=1.0,
                ev_bias=0.0,
                status="DISABLED",
            )

        if not self._available or self._session is None or self._input_name is None:
            return RlRecommendation(
                active=False,
                stake_multiplier=1.0,
                ev_bias=0.0,
                status=self._status,
            )

        if not features:
            return RlRecommendation(
                active=False,
                stake_multiplier=1.0,
                ev_bias=0.0,
                status="EMPTY_FEATURES",
            )

        try:
            vec = np.asarray(features, dtype=np.float32).reshape(1, -1)
            if not np.all(np.isfinite(vec)):
                return RlRecommendation(False, 1.0, 0.0, "NON_FINITE_FEATURES")

            outputs = self._session.run(None, {self._input_name: vec})
            if not outputs:
                return RlRecommendation(False, 1.0, 0.0, "EMPTY_MODEL_OUTPUT")

            raw = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            if raw.size < 2 or not (math.isfinite(float(raw[0])) and math.isfinite(float(raw[1]))):
                return RlRecommendation(False, 1.0, 0.0, "INVALID_MODEL_OUTPUT")

            stake_mult = max(
                MIN_STAKE_MULTIPLIER,
                min(MAX_STAKE_MULTIPLIER, float(raw[0])),
            )
            ev_bias = max(-MAX_EV_BIAS_ABS, min(MAX_EV_BIAS_ABS, float(raw[1])))
            return RlRecommendation(
                active=True,
                stake_multiplier=round(stake_mult, 6),
                ev_bias=round(ev_bias, 6),
                status="ACTIVE",
            )
        except Exception:
            return RlRecommendation(
                active=False,
                stake_multiplier=1.0,
                ev_bias=0.0,
                status="INFERENCE_FALLBACK",
            )
