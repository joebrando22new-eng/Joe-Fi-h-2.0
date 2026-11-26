"""White-text Entries/Jackpot glyph segmentation, 16x12 normalization, and atomic template calibration."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable

import numpy as np


GLYPH_HEIGHT: int = 16
GLYPH_WIDTH: int = 12
MAX_TEMPLATES_PER_DIGIT: int = 12
DIGITS: tuple[str, ...] = tuple(str(d) for d in range(10))


@dataclass(frozen=True)
class SegmentedGlyph:
    """A single glyph segmented from a binary HUD text mask."""

    bbox: tuple[int, int, int, int]
    patch_16x12: np.ndarray
    is_decimal: bool = False


def isolate_entries_mask(bgr_crop: np.ndarray) -> np.ndarray:
    """Isolate bright low-saturation white text pixels (Entries, MAJOR, MINOR) in BGR."""
    arr = np.asarray(bgr_crop)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros((0, 0), dtype=bool)
    b = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    r = arr[:, :, 2].astype(np.int16)
    min_ch = np.minimum(np.minimum(r, g), b)
    max_ch = np.maximum(np.maximum(r, g), b)
    return (min_ch >= 185) & ((max_ch - min_ch) <= 50)


def isolate_grand_mask(bgr_crop: np.ndarray) -> np.ndarray:
    """Isolate bright peach/pink GRAND jackpot pill text pixels in BGR."""
    arr = np.asarray(bgr_crop)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros((0, 0), dtype=bool)
    g = arr[:, :, 1].astype(np.int16)
    r = arr[:, :, 2].astype(np.int16)
    return (r >= 170) & (g >= 110)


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


def _raw_column_slices(bool_mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Extract raw active vertical column runs as ``(x1, x2, y1, y2, height)`` tuples."""
    if bool_mask.ndim != 2 or bool_mask.size == 0 or not np.any(bool_mask):
        return []
    col_active = bool_mask.any(axis=0)
    padded = np.empty(col_active.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = col_active
    padded[-1] = 0
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    raw_slices: list[tuple[int, int, int, int, int]] = []
    for x1_np, x2_np in zip(starts, ends):
        x1 = int(x1_np)
        x2 = int(x2_np)
        sub = bool_mask[:, x1:x2]
        if int(sub.sum()) < 2:
            continue
        ys = np.flatnonzero(sub.any(axis=1))
        if ys.size == 0:
            continue
        y1 = int(ys[0])
        y2 = int(ys[-1]) + 1
        raw_slices.append((x1, x2, y1, y2, y2 - y1))
    return raw_slices


def detect_decimal_places(mask: np.ndarray) -> int:
    """Return ``2`` if a compact bottom-baseline decimal dot precedes the final 2 digits, else ``0``.

    Distinguishes a 2-decimal balance dot (e.g. ``1,942.90`` -> dot height <= 45% of digit height,
    followed by exactly 2 full-height digits) from a thousands comma (followed by 3 digits).
    """
    bool_mask = np.asarray(mask, dtype=bool)
    raw_slices = _raw_column_slices(bool_mask)
    if len(raw_slices) < 4:
        return 0
    max_glyph_height = max(gh for _, _, _, _, gh in raw_slices)
    if max_glyph_height < 6:
        return 0
    mask_h = bool_mask.shape[0]

    # Classify each slice as full digit vs small lower-baseline punctuation.
    classified: list[tuple[str, int, int, int, int, int]] = []
    for x1, x2, y1, y2, gh in raw_slices:
        if gh < max_glyph_height * 0.55 and y1 > mask_h * 0.45:
            classified.append(("PUNCT", x1, x2, y1, y2, gh))
        else:
            classified.append(("DIGIT", x1, x2, y1, y2, gh))

    # Look for compact dot right before the last 2 full-height digits.
    if (
        len(classified) >= 4
        and classified[-1][0] == "DIGIT"
        and classified[-2][0] == "DIGIT"
        and classified[-3][0] == "PUNCT"
        and classified[-4][0] == "DIGIT"
    ):
        _, px1, px2, py1, _py2, pgh = classified[-3]
        pw = px2 - px1
        if pgh <= max(4, int(round(max_glyph_height * 0.45))) and py1 >= int(mask_h * 0.50) and pw <= pgh + 2:
            return 2
    return 0


def segment_glyphs(mask: np.ndarray) -> list[SegmentedGlyph]:
    """Segment glyphs from a 2D boolean mask with tight (x1, x2, y1, y2) bounds.

    Drops lower-baseline comma/period noise where
    ``glyph_height < max_glyph_height * 0.55 and y1 > mask.shape[0] * 0.45``
    and strips a leading wide circular coin icon when separated from the digit run.
    """
    bool_mask = np.asarray(mask, dtype=bool)
    raw_slices = _raw_column_slices(bool_mask)
    if not raw_slices:
        return []

    max_glyph_height = max(gh for _, _, _, _, gh in raw_slices)
    if max_glyph_height < 4:
        return []
    mask_h = bool_mask.shape[0]

    digit_slices: list[tuple[int, int, int, int]] = []
    for x1, x2, y1, y2, glyph_height in raw_slices:
        if glyph_height < max_glyph_height * 0.55 and y1 > mask_h * 0.45:
            continue
        digit_slices.append((x1, y1, x2, y2))

    # Strip an accidental leading circular gold coin icon on the far left of a balance pill.
    if len(digit_slices) >= 4:
        rest_widths = sorted(s[2] - s[0] for s in digit_slices[1:])
        rest_heights = sorted(s[3] - s[1] for s in digit_slices[1:])
        med_w = float(rest_widths[len(rest_widths) // 2])
        med_h = float(rest_heights[len(rest_heights) // 2])
        x1_0, y1_0, x2_0, y2_0 = digit_slices[0]
        w0 = float(x2_0 - x1_0)
        h0 = max(1.0, float(y2_0 - y1_0))
        gap_to_next = float(digit_slices[1][0] - x2_0)
        if (
            w0 >= med_w * 1.45
            and (w0 / h0) >= 0.78
            and gap_to_next >= med_h * 0.70
        ):
            digit_slices = digit_slices[1:]

    glyphs: list[SegmentedGlyph] = []
    for x1, y1, x2, y2 in digit_slices:
        patch = bool_mask[y1:y2, x1:x2].astype(np.float32)
        normalized = normalize_glyph_16x12(patch)
        glyphs.append(
            SegmentedGlyph(
                bbox=(x1, y1, x2, y2),
                patch_16x12=normalized,
                is_decimal=False,
            )
        )

    return glyphs


def segment_gold_glyphs(crop_bgr: np.ndarray) -> list[SegmentedGlyph]:
    """Segment bright gold-channel digits into normalized 16x12 glyphs."""
    return segment_glyphs(isolate_gold_mask(crop_bgr))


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
    repo_root = Path(__file__).resolve().parent.parent
    repo_candidate = repo_root / path
    if repo_candidate.is_file():
        return repo_candidate
    return path


class DigitTemplateCalibrator:
    """Manages calibrated 16x12 HUD digit templates with optional seed bank and atomic persistence."""

    def __init__(
        self,
        path: str | Path = "telemetry/templates/session_templates.json",
        max_per_digit: int = MAX_TEMPLATES_PER_DIGIT,
        mask_fn: Callable[[np.ndarray], np.ndarray] = isolate_entries_mask,
        fallback_path: str | Path | None = None,
    ) -> None:
        if max_per_digit < 1:
            raise ValueError(f"max_per_digit must be >= 1, got {max_per_digit!r}")
        self.path: Path = Path(path)
        self.fallback_path: Path | None = Path(fallback_path) if fallback_path is not None else None
        self.max_per_digit: int = int(max_per_digit)
        self._mask_fn: Callable[[np.ndarray], np.ndarray] = mask_fn
        self._templates: dict[str, list[np.ndarray]] = {d: [] for d in DIGITS}
        self._version: int = 0
        self._load_existing()

    @property
    def version(self) -> int:
        """Monotonic revision counter incremented whenever template bank contents change."""
        return self._version

    def _load_file_into_bank(self, target_path: Path, *, only_missing: bool = False) -> bool:
        resolved = _resolve_read_path(target_path)
        if not resolved.is_file():
            return False
        try:
            payload = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to load templates from {resolved}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object in {resolved}")

        raw_templates = payload.get("templates", payload)
        if not isinstance(raw_templates, dict):
            raise ValueError(f"Invalid templates mapping in {resolved}")

        loaded_any = False
        for digit in DIGITS:
            if only_missing and self._templates[digit]:
                continue
            entries = raw_templates.get(digit, [])
            if not isinstance(entries, list):
                continue
            loaded: list[np.ndarray] = []
            for mat in entries[-self.max_per_digit :]:
                arr = np.asarray(mat, dtype=np.float32)
                if arr.shape == (GLYPH_HEIGHT, GLYPH_WIDTH) and np.all(np.isfinite(arr)):
                    loaded.append(arr)
            if loaded:
                self._templates[digit] = loaded
                loaded_any = True
        return loaded_any

    def _load_existing(self) -> None:
        changed = self._load_file_into_bank(self.path, only_missing=False)
        if self.fallback_path is not None:
            try:
                if self._load_file_into_bank(self.fallback_path, only_missing=True):
                    changed = True
            except ValueError:
                pass
        if changed:
            self._version += 1

    def seed_missing_from(self, seed_path: str | Path) -> int:
        """Fill any uncalibrated digits from a verified template bundle without overwriting user samples."""
        before = sum(len(v) for v in self._templates.values())
        if self._load_file_into_bank(Path(seed_path), only_missing=True):
            self._version += 1
        after = sum(len(v) for v in self._templates.values())
        return max(0, after - before)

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
        """Atomically persist templates via unique sibling .tmp + os.fsync() + retryable os.replace()."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_name(
            f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )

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
            last_err: PermissionError | None = None
            for attempt in range(3):
                try:
                    os.replace(tmp_path, self.path)
                    last_err = None
                    break
                except PermissionError as exc:
                    last_err = exc
                    if attempt < 2:
                        time.sleep(0.015 * (attempt + 1))
            if last_err is not None:
                raise last_err
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

        return self.path

    def add_confirmed_crop(
        self,
        crop_bgr: np.ndarray,
        truth_digits: str,
        *,
        mask_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        fallback_mask_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        allow_decimal_display: bool = False,
    ) -> int:
        """Segment a verified HUD crop using isolate_entries_mask by default and persist atomically."""
        raw_truth = str(truth_digits).strip()
        if "." in raw_truth and not allow_decimal_display:
            raise ValueError(
                f"truth_digits cannot contain decimals, got {truth_digits!r}"
            )
        cleaned = raw_truth.replace(",", "")
        if allow_decimal_display:
            cleaned = cleaned.replace(".", "")
        if not cleaned or any(ch not in DIGITS for ch in cleaned):
            raise ValueError(
                f"truth_digits must contain only ASCII digits 0-9 (optional commas, no decimals), "
                f"got {truth_digits!r}"
            )

        active_mask_fn = mask_fn or self._mask_fn
        glyphs = segment_glyphs(active_mask_fn(crop_bgr))
        if len(glyphs) != len(cleaned) and fallback_mask_fn is not None:
            alt_glyphs = segment_glyphs(fallback_mask_fn(crop_bgr))
            if len(alt_glyphs) == len(cleaned):
                glyphs = alt_glyphs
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

        self._version += 1
        self.save()
        return len(cleaned)
