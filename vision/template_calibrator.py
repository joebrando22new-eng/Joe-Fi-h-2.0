"""Gold-channel glyph segmentation, 16x12 normalization, and atomic template calibration."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


GLYPH_HEIGHT: int = 16
GLYPH_WIDTH: int = 12
MAX_TEMPLATES_PER_DIGIT: int = 12
DIGITS: tuple[str, ...] = tuple(str(d) for d in range(10))


@dataclass(frozen=True)
class SegmentedGlyph:
    """A single glyph segmented from a gold-channel HUD crop."""

    bbox: tuple[int, int, int, int]
    patch_16x12: np.ndarray
    is_decimal: bool = False


def isolate_gold_mask(crop_bgr: np.ndarray) -> np.ndarray:
    """Isolate bright gold/yellow BGR pixels (r>=155, g>=115, r-b>=45, g-b>=25)."""
    arr = np.asarray(crop_bgr)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros((0, 0), dtype=bool)
    b = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    r = arr[:, :, 2].astype(np.int16)
    return (r >= 155) & (g >= 115) & ((r - b) >= 45) & ((g - b) >= 25)


def _bilinear_resize(patch: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy bilinear resize of a 2D float32 array to (out_h, out_w)."""
    src = np.asarray(patch, dtype=np.float32)
    in_h, in_w = src.shape
    if in_h == 0 or in_w == 0 or out_h <= 0 or out_w <= 0:
        return np.zeros((max(0, out_h), max(0, out_w)), dtype=np.float32)

    if in_h == 1:
        y_coords = np.zeros(out_h, dtype=np.float32)
    else:
        y_coords = np.linspace(0.0, float(in_h - 1), out_h, dtype=np.float32)

    if in_w == 1:
        x_coords = np.zeros(out_w, dtype=np.float32)
    else:
        x_coords = np.linspace(0.0, float(in_w - 1), out_w, dtype=np.float32)

    y0 = np.floor(y_coords).astype(np.int32)
    x0 = np.floor(x_coords).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)

    wy = (y_coords - y0)[:, None]
    wx = (x_coords - x0)[None, :]

    top = src[y0][:, x0] * (1.0 - wx) + src[y0][:, x1] * wx
    bot = src[y1][:, x0] * (1.0 - wx) + src[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def normalize_glyph_16x12(binary_patch: np.ndarray) -> np.ndarray:
    """Normalize a segmented binary glyph onto a 16x12 float32 canvas preserving aspect ratio.

    Maintains a 1-pixel border (fitting inside 14x10) so narrow digits like '1'
    preserve their aspect ratio and retain non-zero variance for NCC matching.
    """
    src = np.asarray(binary_patch, dtype=np.float32)
    if src.ndim != 2 or src.shape[0] == 0 or src.shape[1] == 0:
        return np.zeros((GLYPH_HEIGHT, GLYPH_WIDTH), dtype=np.float32)

    in_h, in_w = src.shape
    inner_h = GLYPH_HEIGHT - 2  # 14
    inner_w = GLYPH_WIDTH - 2   # 10

    scale = min(inner_h / float(in_h), inner_w / float(in_w))
    target_h = max(1, min(inner_h, int(round(in_h * scale))))
    target_w = max(1, min(inner_w, int(round(in_w * scale))))

    resized = _bilinear_resize(src, target_h, target_w)
    canvas = np.zeros((GLYPH_HEIGHT, GLYPH_WIDTH), dtype=np.float32)
    y_off = (GLYPH_HEIGHT - target_h) // 2
    x_off = (GLYPH_WIDTH - target_w) // 2
    canvas[y_off : y_off + target_h, x_off : x_off + target_w] = resized
    return canvas


def segment_gold_glyphs(crop_bgr: np.ndarray) -> list[SegmentedGlyph]:
    """Segment gold-channel digits by vertical projection and normalize each to 16x12."""
    mask = isolate_gold_mask(crop_bgr)
    if mask.size == 0 or not np.any(mask):
        return []

    col_active = mask.any(axis=0)
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for x, active in enumerate(col_active):
        if active and not in_run:
            start = x
            in_run = True
        elif not active and in_run:
            runs.append((start, x))
            in_run = False
    if in_run:
        runs.append((start, len(col_active)))

    raw_segments: list[tuple[int, int, int, int, np.ndarray]] = []
    for x0, x1 in runs:
        sub = mask[:, x0:x1]
        if int(sub.sum()) < 2:
            continue
        ys = np.flatnonzero(sub.any(axis=1))
        if ys.size == 0:
            continue
        y0 = int(ys[0])
        y1 = int(ys[-1]) + 1
        raw_segments.append((x0, y0, x1, y1, mask[y0:y1, x0:x1]))

    if not raw_segments:
        return []

    heights = [y1 - y0 for (_, y0, _, y1, _) in raw_segments]
    tall_heights = [h for h in heights if h >= 5]
    med_h = float(np.median(tall_heights)) if tall_heights else float(np.median(heights))
    band_top = min(y0 for (_, y0, _, _, _) in raw_segments)
    band_bot = max(y1 for (_, _, _, y1, _) in raw_segments)
    band_h = max(1, band_bot - band_top)

    glyphs: list[SegmentedGlyph] = []
    for x0, y0, x1, y1, patch in raw_segments:
        gw = x1 - x0
        gh = y1 - y0
        is_decimal = (
            med_h >= 6.0
            and gh <= 0.40 * med_h
            and gw <= 0.45 * med_h
            and y0 >= band_top + 0.55 * band_h
        )
        normalized = normalize_glyph_16x12(patch.astype(np.float32))
        glyphs.append(
            SegmentedGlyph(
                bbox=(x0, y0, x1, y1),
                patch_16x12=normalized,
                is_decimal=is_decimal,
            )
        )

    return glyphs


def normalized_cross_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Compute zero-mean normalized cross-correlation (clamped to [0.0, 1.0])."""
    arr_a = np.asarray(a, dtype=np.float32)
    arr_b = np.asarray(b, dtype=np.float32)
    if arr_a.shape != arr_b.shape or arr_a.size == 0:
        return 0.0
    za = arr_a - float(arr_a.mean())
    zb = arr_b - float(arr_b.mean())
    denom = float(np.linalg.norm(za) * np.linalg.norm(zb))
    if denom <= 1e-8:
        return 0.0
    score = float(np.sum(za * zb)) / denom
    if not np.isfinite(score):
        return 0.0
    return max(0.0, min(1.0, score))


def _resolve_read_path(path: Path) -> Path:
    if path.is_file() or path.is_absolute():
        return path
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / path
        if bundled.is_file():
            return bundled
    return path


class DigitTemplateCalibrator:
    """Manages calibrated 16x12 gold-channel digit templates with atomic persistence."""

    def __init__(
        self,
        path: str | Path = "telemetry/templates/session_templates.json",
        max_per_digit: int = MAX_TEMPLATES_PER_DIGIT,
    ) -> None:
        if max_per_digit < 1:
            raise ValueError(f"max_per_digit must be >= 1, got {max_per_digit!r}")
        self.path: Path = Path(path)
        self.max_per_digit: int = int(max_per_digit)
        self._templates: dict[str, list[np.ndarray]] = {d: [] for d in DIGITS}
        self._load_existing()

    def _load_existing(self) -> None:
        resolved = _resolve_read_path(self.path)
        if not resolved.is_file():
            return
        try:
            payload = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to load templates from {resolved}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object in {resolved}")

        raw_templates = payload.get("templates", payload)
        if not isinstance(raw_templates, dict):
            raise ValueError(f"Invalid templates mapping in {resolved}")

        for digit in DIGITS:
            entries = raw_templates.get(digit, [])
            if not isinstance(entries, list):
                continue
            loaded: list[np.ndarray] = []
            for mat in entries[-self.max_per_digit :]:
                arr = np.asarray(mat, dtype=np.float32)
                if arr.shape == (GLYPH_HEIGHT, GLYPH_WIDTH) and np.all(np.isfinite(arr)):
                    loaded.append(arr)
            self._templates[digit] = loaded

    def get_templates(self) -> dict[str, list[np.ndarray]]:
        """Return shallow copy of stored normalized 16x12 templates per digit."""
        return {d: list(self._templates[d]) for d in DIGITS}

    def coverage_summary(self, min_samples: int = 3) -> dict[str, Any]:
        """Return per-digit template counts and readiness summary across digits 0-9."""
        if min_samples < 1:
            raise ValueError(f"min_samples must be >= 1, got {min_samples!r}")
        counts = {d: len(self._templates[d]) for d in DIGITS}
        covered = [d for d in DIGITS if counts[d] >= min_samples]
        missing = [d for d in DIGITS if counts[d] < min_samples]
        return {
            "counts": counts,
            "min_samples": int(min_samples),
            "covered_digits": covered,
            "missing_digits": missing,
            "total_templates": sum(counts.values()),
            "ready": len(missing) == 0,
        }

    def save(self) -> Path:
        """Atomically persist templates via sibling .tmp + os.fsync() + os.replace()."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_name(f"{self.path.name}.tmp")

        payload = {
            "shape": [GLYPH_HEIGHT, GLYPH_WIDTH],
            "max_per_digit": self.max_per_digit,
            "templates": {
                d: [np.round(t, 4).tolist() for t in self._templates[d][-self.max_per_digit :]]
                for d in DIGITS
            },
        }
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"

        try:
            with open(tmp_path, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

        return self.path

    def add_confirmed_crop(self, crop_bgr: np.ndarray, truth_digits: str) -> int:
        """Segment a verified gold-channel crop, store up to 12 templates/digit, and persist atomically."""
        cleaned = str(truth_digits).strip()
        if not cleaned or any(ch not in DIGITS for ch in cleaned):
            raise ValueError(
                f"truth_digits must contain only ASCII digits 0-9 (no decimals), got {truth_digits!r}"
            )

        glyphs = segment_gold_glyphs(crop_bgr)
        if any(g.is_decimal for g in glyphs):
            raise ValueError("Decimal glyph detected in crop; cannot calibrate decimal crops")

        if len(glyphs) != len(cleaned):
            raise ValueError(
                f"Segmented glyph count ({len(glyphs)}) does not match "
                f"truth_digits length ({len(cleaned)}) for {cleaned!r}"
            )

        for digit_char, glyph in zip(cleaned, glyphs):
            bucket = self._templates[digit_char]
            bucket.append(glyph.patch_16x12.copy())
            if len(bucket) > self.max_per_digit:
                del bucket[: len(bucket) - self.max_per_digit]

        self.save()
        return len(cleaned)
