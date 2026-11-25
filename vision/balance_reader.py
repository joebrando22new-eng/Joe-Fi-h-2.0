"""Fail-closed OCR digit verification enforcing Tier-1 confidence, margin, and decimal floors."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Mapping, Sequence

from harness.types import (
    BalanceRead,
    TIER1_ABSTAIN_ON_DECIMALS,
    TIER1_MIN_BEST_RUNNER_UP_MARGIN,
    TIER1_MIN_DIGIT_CONFIDENCE_FLOOR,
)


@dataclass(frozen=True)
class DigitScore:
    """Per-glyph recognition score carrying best and runner-up scores."""

    digit: str
    best_score: float
    runner_up_score: float = 0.0

    @property
    def margin(self) -> float:
        return round(self.best_score - self.runner_up_score, 12)


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _parse_digit_entry(entry: Any) -> tuple[str, float, float] | None:
    """Normalize a single glyph score entry into (token, best_score, margin).

    Supported formats:
    - ``DigitScore(digit, best_score, runner_up_score)``
    - 3-tuple/list ``(digit, best_score, runner_up_score)``
    - Structured dict ``{"digit"|"char"|"label"|"symbol": str, "best"|"confidence"|"score": float,
      "runner_up"|"runner_up_score"|"second_score": float}`` (or explicit ``"margin"``)
    - Candidate score map ``{"0": 0.12, "5": 0.94, "6": 0.79, ...}``
    """
    if isinstance(entry, DigitScore):
        best = _as_finite_float(entry.best_score)
        runner_up = _as_finite_float(entry.runner_up_score)
        if best is None or runner_up is None:
            return None
        return str(entry.digit), best, round(best - runner_up, 12)

    if isinstance(entry, (tuple, list)):
        if len(entry) != 3:
            return None
        token = str(entry[0])
        best = _as_finite_float(entry[1])
        runner_up = _as_finite_float(entry[2])
        if best is None or runner_up is None:
            return None
        return token, best, round(best - runner_up, 12)

    if isinstance(entry, Mapping):
        token_key = next(
            (k for k in ("digit", "char", "label", "symbol") if k in entry),
            None,
        )
        if token_key is not None:
            token = str(entry[token_key])
            best_key = next(
                (k for k in ("best", "best_score", "confidence", "score") if k in entry),
                None,
            )
            if best_key is None:
                return None
            best = _as_finite_float(entry[best_key])
            if best is None:
                return None
            if "margin" in entry:
                margin = _as_finite_float(entry["margin"])
                if margin is None:
                    return None
                return token, best, round(margin, 12)
            ru_key = next(
                (k for k in ("runner_up", "runner_up_score", "second_score") if k in entry),
                None,
            )
            if ru_key is None:
                return None
            runner_up = _as_finite_float(entry[ru_key])
            if runner_up is None:
                return None
            return token, best, round(best - runner_up, 12)

        # Otherwise interpret as a {candidate_token: score} mapping.
        if not entry:
            return None
        scored: list[tuple[str, float]] = []
        for k, v in entry.items():
            fval = _as_finite_float(v)
            if fval is None:
                return None
            scored.append((str(k), fval))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        best_token, best_score = scored[0]
        if len(scored) >= 2:
            margin = round(best_score - scored[1][1], 12)
        else:
            # Fail closed when no runner-up class exists to verify separation.
            margin = 0.0
        return best_token, best_score, margin

    return None


class VerifiedBalanceReader:
    """Fail-closed verifier converting per-digit OCR scores into a ``BalanceRead``.

    Enforces Tier-1 safety floors:
    - ``min_confidence >= 0.86``
    - ``min_margin >= 0.05``
    - ``abstain_on_decimals is True``
    """

    def __init__(
        self,
        min_confidence: float = TIER1_MIN_DIGIT_CONFIDENCE_FLOOR,
        min_margin: float = TIER1_MIN_BEST_RUNNER_UP_MARGIN,
        abstain_on_decimals: bool = TIER1_ABSTAIN_ON_DECIMALS,
    ) -> None:
        conf = _as_finite_float(min_confidence)
        if conf is None or conf < TIER1_MIN_DIGIT_CONFIDENCE_FLOOR or conf > 1.0:
            raise ValueError(
                f"min_confidence must be in [{TIER1_MIN_DIGIT_CONFIDENCE_FLOOR}, 1.0], "
                f"got {min_confidence!r}"
            )
        margin = _as_finite_float(min_margin)
        if margin is None or margin < TIER1_MIN_BEST_RUNNER_UP_MARGIN or margin > 1.0:
            raise ValueError(
                f"min_margin must be in [{TIER1_MIN_BEST_RUNNER_UP_MARGIN}, 1.0], "
                f"got {min_margin!r}"
            )
        if abstain_on_decimals is not True:
            raise ValueError("abstain_on_decimals must be True (Tier-1 safety floor)")

        self.min_confidence: float = conf
        self.min_margin: float = margin
        self.abstain_on_decimals: bool = True

    def evaluate_digits(
        self,
        digit_scores: Sequence[Any] | None,
        *,
        timestamp: float | None = None,
        source: str = "ocr",
    ) -> BalanceRead:
        """Evaluate per-glyph scores and return a verified or abstained ``BalanceRead``."""
        ts = time.monotonic() if timestamp is None else float(timestamp)

        if not digit_scores:
            return BalanceRead(
                value=None,
                raw_text="",
                confidence=0.0,
                runner_up_margin=0.0,
                abstained=True,
                abstain_reason="empty_read",
                has_decimal=False,
                timestamp=ts,
                source=source,
            )

        tokens: list[str] = []
        best_scores: list[float] = []
        margins: list[float] = []

        for entry in digit_scores:
            parsed = _parse_digit_entry(entry)
            if parsed is None:
                return BalanceRead(
                    value=None,
                    raw_text="".join(tokens),
                    confidence=min(best_scores) if best_scores else 0.0,
                    runner_up_margin=min(margins) if margins else 0.0,
                    abstained=True,
                    abstain_reason="malformed_digit_score",
                    has_decimal=False,
                    timestamp=ts,
                    source=source,
                )
            token, best, margin = parsed
            tokens.append(token)
            best_scores.append(best)
            margins.append(margin)

        raw_text = "".join(tokens)
        min_conf = min(best_scores)
        min_margin = min(margins)

        # Reject decimals fail-closed before parsing any number.
        if "." in raw_text or any(tok == "." for tok in tokens):
            return BalanceRead(
                value=None,
                raw_text=raw_text,
                confidence=min_conf,
                runner_up_margin=min_margin,
                abstained=True,
                abstain_reason="decimal_detected",
                has_decimal=True,
                timestamp=ts,
                source=source,
            )

        # Reject any non-ASCII-digit characters fail-closed.
        if not raw_text or any(len(tok) != 1 or tok not in "0123456789" for tok in tokens):
            return BalanceRead(
                value=None,
                raw_text=raw_text,
                confidence=min_conf,
                runner_up_margin=min_margin,
                abstained=True,
                abstain_reason="non_digit_symbol",
                has_decimal=False,
                timestamp=ts,
                source=source,
            )

        if min_conf < self.min_confidence:
            return BalanceRead(
                value=None,
                raw_text=raw_text,
                confidence=min_conf,
                runner_up_margin=min_margin,
                abstained=True,
                abstain_reason="low_confidence",
                has_decimal=False,
                timestamp=ts,
                source=source,
            )

        if min_margin < self.min_margin:
            return BalanceRead(
                value=None,
                raw_text=raw_text,
                confidence=min_conf,
                runner_up_margin=min_margin,
                abstained=True,
                abstain_reason="low_margin",
                has_decimal=False,
                timestamp=ts,
                source=source,
            )

        return BalanceRead(
            value=float(int(raw_text)),
            raw_text=raw_text,
            confidence=min_conf,
            runner_up_margin=min_margin,
            abstained=False,
            abstain_reason=None,
            has_decimal=False,
            timestamp=ts,
            source=source,
        )
