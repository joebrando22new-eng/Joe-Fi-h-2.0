"""Live white-text Entries/Jackpot OCR and downsampled playfield motion target tracker."""

from __future__ import annotations

from collections import deque
import math
import time
from typing import Callable, Mapping, Sequence

import numpy as np

from harness.types import BalanceRead, TargetState
from vision.balance_reader import DigitScore, VerifiedBalanceReader
from vision.neural_onnx import OnnxDigitClassifier
from vision.template_calibrator import (
    DIGITS,
    DigitTemplateCalibrator,
    isolate_entries_mask,
    isolate_gold_mask,
    isolate_grand_mask,
    normalized_cross_correlation,
    segment_glyphs,
)


Rect = tuple[int, int, int, int]


def _crop_bgr(frame_bgr: np.ndarray, roi: Rect | None) -> tuple[np.ndarray, int, int]:
    """Crop ``(left, top, right, bottom)`` safely within BGR frame bounds."""
    arr = np.asarray(frame_bgr)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros((0, 0, 3), dtype=np.uint8), 0, 0

    h, w = arr.shape[:2]
    if roi is None:
        return arr[:, :, :3], 0, 0

    x1, y1, x2, y2 = (int(v) for v in roi)
    x1 = max(0, min(w, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h, y1))
    y2 = max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 0, 3), dtype=np.uint8), x1, y1
    return arr[y1:y2, x1:x2, :3], x1, y1


class LiveGoldChannelOcr:
    """NCC digit OCR defaulting to bright white Entries/Jackpot masking with optional ONNX check."""

    def __init__(
        self,
        templates: Mapping[str, Sequence[np.ndarray]] | DigitTemplateCalibrator | None = None,
        balance_reader: VerifiedBalanceReader | None = None,
        onnx_classifier: OnnxDigitClassifier | None = None,
        neural_enabled: bool = False,
        mask_fn: Callable[[np.ndarray], np.ndarray] = isolate_entries_mask,
    ) -> None:
        self._calibrator: DigitTemplateCalibrator | None = (
            templates if isinstance(templates, DigitTemplateCalibrator) else None
        )
        self._static_templates: dict[str, list[np.ndarray]] | None = None
        if templates is not None and not isinstance(templates, DigitTemplateCalibrator):
            self._static_templates = {
                str(k): [np.asarray(t, dtype=np.float32) for t in v]
                for k, v in templates.items()
            }

        self.balance_reader: VerifiedBalanceReader = balance_reader or VerifiedBalanceReader()
        self.onnx_classifier: OnnxDigitClassifier | None = onnx_classifier
        self.neural_enabled: bool = bool(neural_enabled)
        self._mask_fn: Callable[[np.ndarray], np.ndarray] = mask_fn

    def _active_templates(self) -> dict[str, list[np.ndarray]]:
        if self._calibrator is not None:
            return self._calibrator.get_templates()
        if self._static_templates is not None:
            return self._static_templates
        return {}

    def _score_glyph_ncc(
        self,
        patch_16x12: np.ndarray,
        template_bank: Mapping[str, Sequence[np.ndarray]],
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        for digit in DIGITS:
            samples = template_bank.get(digit)
            if not samples:
                continue
            best = max(normalized_cross_correlation(patch_16x12, tmpl) for tmpl in samples)
            scores[digit] = best
        return scores

    def read_crop(
        self,
        crop_bgr: np.ndarray,
        *,
        mask_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        timestamp: float | None = None,
        source: str = "ocr",
    ) -> BalanceRead:
        """Read digits from an already-cropped BGR image using isolate_entries_mask by default."""
        ts = time.monotonic() if timestamp is None else float(timestamp)
        active_mask_fn = mask_fn or self._mask_fn
        glyphs = segment_glyphs(active_mask_fn(crop_bgr))
        if not glyphs:
            return self.balance_reader.evaluate_digits([], timestamp=ts, source=source)

        template_bank = self._active_templates()
        populated_digits = [d for d in DIGITS if template_bank.get(d)]
        if not populated_digits:
            return BalanceRead(
                value=None,
                raw_text="",
                confidence=0.0,
                runner_up_margin=0.0,
                abstained=True,
                abstain_reason="no_templates",
                has_decimal=False,
                timestamp=ts,
                source=source,
            )

        enforce_neural = (
            self.neural_enabled
            and self.onnx_classifier is not None
            and self.onnx_classifier.available
        )

        digit_scores: list[DigitScore] = []
        raw_chars: list[str] = []
        for glyph in glyphs:
            ncc_map = self._score_glyph_ncc(glyph.patch_16x12, template_bank)
            if len(ncc_map) < 2:
                return BalanceRead(
                    value=None,
                    raw_text="".join(raw_chars),
                    confidence=0.0,
                    runner_up_margin=0.0,
                    abstained=True,
                    abstain_reason="insufficient_template_classes",
                    has_decimal=False,
                    timestamp=ts,
                    source=source,
                )

            ranked = sorted(ncc_map.items(), key=lambda item: item[1], reverse=True)
            best_digit, best_score = ranked[0]
            runner_up_score = ranked[1][1]
            raw_chars.append(best_digit)

            if enforce_neural and self.onnx_classifier is not None:
                neural_pred = self.onnx_classifier.predict_glyph(glyph.patch_16x12)
                if neural_pred is None or neural_pred[0] != best_digit:
                    return BalanceRead(
                        value=None,
                        raw_text="".join(raw_chars),
                        confidence=best_score,
                        runner_up_margin=round(best_score - runner_up_score, 12),
                        abstained=True,
                        abstain_reason="neural_disagreement",
                        has_decimal=False,
                        timestamp=ts,
                        source=source,
                    )

            digit_scores.append(DigitScore(best_digit, best_score, runner_up_score))

        return self.balance_reader.evaluate_digits(digit_scores, timestamp=ts, source=source)

    def read_frame(
        self,
        frame_bgr: np.ndarray,
        balance_roi: Rect,
        *,
        mask_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        timestamp: float | None = None,
        source: str = "ocr",
    ) -> BalanceRead:
        """Crop ``balance_roi`` from a BGR frame and return a verified ``BalanceRead``."""
        crop, _, _ = _crop_bgr(frame_bgr, balance_roi)
        return self.read_crop(crop, mask_fn=mask_fn, timestamp=timestamp, source=source)

    def read_balance(
        self,
        frame_bgr: np.ndarray,
        balance_roi: Rect | None = None,
        *,
        mask_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        timestamp: float | None = None,
        source: str = "ocr",
    ) -> BalanceRead:
        """Read Entries balance from a frame+ROI or pre-cropped BGR image using isolate_entries_mask."""
        active_mask_fn = mask_fn or self._mask_fn
        if balance_roi is None:
            return self.read_crop(
                frame_bgr, mask_fn=active_mask_fn, timestamp=timestamp, source=source
            )
        return self.read_frame(
            frame_bgr, balance_roi, mask_fn=active_mask_fn, timestamp=timestamp, source=source
        )

    read = read_balance


class JackpotOcrReader:
    """Strictly read-only jackpot banner OCR tracker (never modifies bankroll)."""

    def __init__(self, ocr: LiveGoldChannelOcr) -> None:
        self._ocr: LiveGoldChannelOcr = ocr
        self._last_value: float | None = None
        self._peak_value: float | None = None
        self._last_read: BalanceRead | None = None

    @property
    def last_value(self) -> float | None:
        """Most recent verified jackpot value, or None if no valid read yet."""
        return self._last_value

    @property
    def peak_value(self) -> float | None:
        """Highest verified jackpot value observed during this session."""
        return self._peak_value

    @property
    def last_read(self) -> BalanceRead | None:
        """Most recent BalanceRead (including abstained reads) for telemetry."""
        return self._last_read

    def read_frame(
        self,
        frame_bgr: np.ndarray,
        jackpot_roi: Rect,
        *,
        timestamp: float | None = None,
    ) -> BalanceRead:
        """Read jackpot_roi without touching any bankroll state."""
        result = self._ocr.read_frame(
            frame_bgr,
            jackpot_roi,
            timestamp=timestamp,
            source="jackpot_ocr",
        )
        self._last_read = result
        if result.is_valid and result.value is not None:
            self._last_value = result.value
            if self._peak_value is None or result.value > self._peak_value:
                self._peak_value = result.value
        return result

    read = read_frame


class MotionTargetDetector:
    """Downsampled grayscale frame-difference motion tracker inside ``playfield_roi``."""

    def __init__(
        self,
        downsample: int = 4,
        diff_threshold: float = 18.0,
        min_blob_pixels: int = 4,
        max_match_distance: float = 120.0,
        max_targets: int = 12,
    ) -> None:
        if downsample < 1:
            raise ValueError(f"downsample must be >= 1, got {downsample!r}")
        if diff_threshold <= 0.0:
            raise ValueError(f"diff_threshold must be > 0, got {diff_threshold!r}")
        if min_blob_pixels < 1:
            raise ValueError(f"min_blob_pixels must be >= 1, got {min_blob_pixels!r}")

        self.downsample: int = int(downsample)
        self.diff_threshold: float = float(diff_threshold)
        self.min_blob_pixels: int = int(min_blob_pixels)
        self.max_match_distance: float = float(max_match_distance)
        self.max_targets: int = int(max_targets)

        self._prev_gray: np.ndarray | None = None
        self._prev_ts: float | None = None
        self._prev_origin: tuple[int, int] | None = None
        self._tracks: dict[int, TargetState] = {}
        self._next_target_id: int = 1

    def reset(self) -> None:
        """Clear previous frame state and active target tracks."""
        self._prev_gray = None
        self._prev_ts = None
        self._prev_origin = None
        self._tracks.clear()

    def _extract_blobs(
        self,
        diff: np.ndarray,
        origin_x: int,
        origin_y: int,
    ) -> list[tuple[float, float, float, float, float, float]]:
        """Extract moving blobs via 4-connected BFS over a 1px-bridged downsampled motion mask.

        Bridging 1-2 downsampled-pixel interior gaps prevents a moving target from splitting
        into separate leading/trailing edge ghosts, while centroid, area, and intensity are
        computed strictly from true motion pixels.

        Returns tuples of ``(x, y, width, height, ev_score, confidence)``.
        """
        motion = diff >= self.diff_threshold
        active_count = int(np.count_nonzero(motion))
        if active_count == 0:
            return []

        # Guard against full-screen flashes or scene transitions.
        if float(active_count) / float(motion.size) > 0.80:
            return []

        dh, dw = motion.shape
        # 3x3 binary dilation links adjacent leading/trailing edges of a single moving target.
        padded = np.pad(motion, 1, mode="constant", constant_values=False)
        bridged = (
            padded[:-2, :-2]
            | padded[:-2, 1:-1]
            | padded[:-2, 2:]
            | padded[1:-1, :-2]
            | padded[1:-1, 1:-1]
            | padded[1:-1, 2:]
            | padded[2:, :-2]
            | padded[2:, 1:-1]
            | padded[2:, 2:]
        )

        active_coords = np.argwhere(motion)
        visited = np.zeros((dh, dw), dtype=bool)
        blobs: list[tuple[float, float, float, float, float, float]] = []
        ds = float(self.downsample)

        for start_r, start_c in active_coords:
            sr = int(start_r)
            sc = int(start_c)
            if visited[sr, sc]:
                continue
            visited[sr, sc] = True
            queue: deque[tuple[int, int]] = deque([(sr, sc)])
            rows: list[int] = []
            cols: list[int] = []
            intensity_sum = 0.0

            while queue:
                r, c = queue.popleft()
                if motion[r, c]:
                    rows.append(r)
                    cols.append(c)
                    intensity_sum += float(diff[r, c])

                if r > 0 and bridged[r - 1, c] and not visited[r - 1, c]:
                    visited[r - 1, c] = True
                    queue.append((r - 1, c))
                if r + 1 < dh and bridged[r + 1, c] and not visited[r + 1, c]:
                    visited[r + 1, c] = True
                    queue.append((r + 1, c))
                if c > 0 and bridged[r, c - 1] and not visited[r, c - 1]:
                    visited[r, c - 1] = True
                    queue.append((r, c - 1))
                if c + 1 < dw and bridged[r, c + 1] and not visited[r, c + 1]:
                    visited[r, c + 1] = True
                    queue.append((r, c + 1))

            count = len(rows)
            if count < self.min_blob_pixels:
                continue

            min_r, max_r = min(rows), max(rows)
            min_c, max_c = min(cols), max(cols)
            mean_r = sum(rows) / float(count)
            mean_c = sum(cols) / float(count)

            x = origin_x + (mean_c + 0.5) * ds
            y = origin_y + (mean_r + 0.5) * ds
            width = (max_c - min_c + 1) * ds
            height = (max_r - min_r + 1) * ds

            mean_diff = intensity_sum / float(count)
            area_px = float(count) * (ds * ds)
            confidence = min(1.0, mean_diff / 128.0)
            ev_score = math.sqrt(area_px) * (mean_diff / 255.0)
            blobs.append((x, y, width, height, ev_score, confidence))

        return blobs

    def detect(
        self,
        frame_bgr: np.ndarray,
        playfield_roi: Rect | None = None,
        *,
        timestamp: float | None = None,
    ) -> list[TargetState]:
        """Update tracker with a new BGR frame and return active ``TargetState`` targets."""
        ts = time.monotonic() if timestamp is None else float(timestamp)
        crop, origin_x, origin_y = _crop_bgr(frame_bgr, playfield_roi)
        if crop.size == 0:
            return []

        b = crop[:, :, 0].astype(np.float32)
        g = crop[:, :, 1].astype(np.float32)
        r = crop[:, :, 2].astype(np.float32)
        gray = 0.114 * b + 0.587 * g + 0.299 * r
        down = gray[:: self.downsample, :: self.downsample]

        if (
            self._prev_gray is None
            or self._prev_gray.shape != down.shape
            or self._prev_origin != (origin_x, origin_y)
        ):
            self._prev_gray = down
            self._prev_ts = ts
            self._prev_origin = (origin_x, origin_y)
            self._tracks.clear()
            return []

        dt = max(1e-3, ts - (self._prev_ts if self._prev_ts is not None else ts))
        diff = np.abs(down - self._prev_gray)
        blobs = self._extract_blobs(diff, origin_x, origin_y)

        # Minimum-distance-first nearest-neighbor association against previous tracks.
        candidate_pairs: list[tuple[float, int, int]] = []
        for b_idx, (bx, by, _, _, _, _) in enumerate(blobs):
            for tid, prev in self._tracks.items():
                dist = math.hypot(bx - prev.x, by - prev.y)
                if dist <= self.max_match_distance:
                    candidate_pairs.append((dist, b_idx, tid))
        candidate_pairs.sort(key=lambda item: item[0])

        matched_blob_to_tid: dict[int, int] = {}
        used_track_ids: set[int] = set()
        for _, b_idx, tid in candidate_pairs:
            if b_idx in matched_blob_to_tid or tid in used_track_ids:
                continue
            matched_blob_to_tid[b_idx] = tid
            used_track_ids.add(tid)

        updated_tracks: dict[int, TargetState] = {}
        for b_idx, (x, y, width, height, ev_score, confidence) in enumerate(blobs):
            if b_idx in matched_blob_to_tid:
                tid = matched_blob_to_tid[b_idx]
                prev = self._tracks[tid]
                vx = (x - prev.x) / dt
                vy = (y - prev.y) / dt
                age = prev.track_age_frames + 1
            else:
                tid = self._next_target_id
                self._next_target_id += 1
                vx = 0.0
                vy = 0.0
                age = 1

            updated_tracks[tid] = TargetState(
                tid,
                x,
                y,
                vx,
                vy,
                ev_score,
                width=width,
                height=height,
                confidence=confidence,
                timestamp=ts,
                track_age_frames=age,
            )

        self._prev_gray = down
        self._prev_ts = ts
        self._tracks = updated_tracks

        ordered = sorted(updated_tracks.values(), key=lambda t: t.ev_score, reverse=True)
        return ordered[: self.max_targets]
