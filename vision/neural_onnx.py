"""Optional ONNX Runtime digit classifier that never fabricates dummy weights."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np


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


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    exps = np.exp(shifted)
    denom = float(np.sum(exps))
    if denom <= 0.0 or not np.isfinite(denom):
        return np.zeros_like(logits, dtype=np.float32)
    return (exps / denom).astype(np.float32)


class OnnxDigitClassifier:
    """ONNX Runtime 16x12 digit classifier loaded strictly when the model file exists.

    When ``model_path`` is missing on disk, ``available`` is ``False`` and ``status``
    is ``"NO_MODEL_FILE"``. Dummy ML weights are never generated.
    """

    def __init__(self, model_path: str | Path = "models/digit_classifier.onnx") -> None:
        self.model_path: Path = Path(model_path)
        self._resolved_path: Path = _resolve_model_path(self.model_path)
        self._session: Any | None = None
        self._input_name: str | None = None
        self._input_shape: tuple[Any, ...] = ()
        self._available: bool = False
        self._status: str = "NO_MODEL_FILE"

        if not self._resolved_path.is_file():
            self._available = False
            self._status = "NO_MODEL_FILE"
            return

        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError:
            self._available = False
            self._status = "ONNXRUNTIME_NOT_INSTALLED"
            return

        try:
            session = ort.InferenceSession(
                str(self._resolved_path),
                providers=["CPUExecutionProvider"],
            )
            inputs = session.get_inputs()
            if not inputs:
                self._available = False
                self._status = "INVALID_MODEL_NO_INPUTS"
                return
            self._session = session
            self._input_name = inputs[0].name
            self._input_shape = tuple(inputs[0].shape)
            self._available = True
            self._status = "READY"
        except Exception as exc:
            self._session = None
            self._available = False
            self._status = f"LOAD_ERROR: {exc}"

    @property
    def available(self) -> bool:
        """True only when a genuine .onnx model is loaded and ready for inference."""
        return self._available

    @property
    def status(self) -> str:
        """Human-readable status (e.g. 'NO_MODEL_FILE', 'READY', 'ONNXRUNTIME_NOT_INSTALLED')."""
        return self._status

    def _prepare_input(self, glyph_16x12: np.ndarray) -> np.ndarray:
        arr = np.asarray(glyph_16x12, dtype=np.float32)
        if arr.shape != (16, 12):
            raise ValueError(f"Expected 16x12 glyph array, got shape {arr.shape}")

        rank = len(self._input_shape)
        if rank == 4:
            if self._input_shape[1] == 1:
                return arr.reshape(1, 1, 16, 12)
            if self._input_shape[-1] == 1:
                return arr.reshape(1, 16, 12, 1)
            return arr.reshape(1, 1, 16, 12)
        if rank == 3:
            return arr.reshape(1, 16, 12)
        if rank == 2:
            return arr.reshape(1, 192)
        return arr.reshape(1, 1, 16, 12)

    def predict_scores(self, glyph_16x12: np.ndarray) -> dict[str, float] | None:
        """Return per-digit probability map ``{'0': ..., '9': ...}`` or ``None`` if unavailable."""
        if not self._available or self._session is None or self._input_name is None:
            return None

        tensor = self._prepare_input(glyph_16x12)
        try:
            outputs = self._session.run(None, {self._input_name: tensor})
        except Exception:
            return None

        if not outputs:
            return None
        raw = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        if raw.size < 10 or not np.all(np.isfinite(raw[:10])):
            return None

        vec = raw[:10]
        if float(np.min(vec)) >= 0.0 and float(np.max(vec)) <= 1.0 and abs(float(np.sum(vec)) - 1.0) <= 1e-3:
            probs = vec
        else:
            probs = _softmax(vec)

        return {str(d): float(probs[d]) for d in range(10)}

    def predict_glyph(self, glyph_16x12: np.ndarray) -> tuple[str, float, float] | None:
        """Return ``(best_digit, best_prob, runner_up_prob)`` or ``None`` if unavailable."""
        scores = self.predict_scores(glyph_16x12)
        if not scores:
            return None
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best_digit, best_prob = ranked[0]
        runner_up_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        return best_digit, best_prob, runner_up_prob
