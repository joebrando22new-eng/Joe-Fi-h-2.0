"""Unit tests for the vision/ package (balance_reader, neural_onnx, live_vision, template_calibrator)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from harness.types import BalanceRead, TargetState
from vision.balance_reader import DigitScore, VerifiedBalanceReader
from vision.live_vision import JackpotOcrReader, LiveGoldChannelOcr, MotionTargetDetector
from vision.neural_onnx import OnnxDigitClassifier
from vision.template_calibrator import DigitTemplateCalibrator


# Distinct 7-segment-like 7x5 bitmaps for digits 0-9 used to synthesize realistic gold HUD crops.
_GLYPH_BITMAPS: dict[str, tuple[str, ...]] = {
    "0": (
        ".###.",
        "#...#",
        "#..##",
        "#.#.#",
        "##..#",
        "#...#",
        ".###.",
    ),
    "1": (
        "..#..",
        ".##..",
        "..#..",
        "..#..",
        "..#..",
        "..#..",
        ".###.",
    ),
    "2": (
        ".###.",
        "#...#",
        "....#",
        "..##.",
        ".#...",
        "#....",
        "#####",
    ),
    "3": (
        "####.",
        "....#",
        "....#",
        ".###.",
        "....#",
        "....#",
        "####.",
    ),
    "4": (
        "#...#",
        "#...#",
        "#...#",
        "#####",
        "....#",
        "....#",
        "....#",
    ),
    "5": (
        "#####",
        "#....",
        "####.",
        "....#",
        "....#",
        "#...#",
        ".###.",
    ),
    "6": (
        ".###.",
        "#....",
        "####.",
        "#...#",
        "#...#",
        "#...#",
        ".###.",
    ),
    "7": (
        "#####",
        "....#",
        "...#.",
        "..#..",
        ".#...",
        ".#...",
        ".#...",
    ),
    "8": (
        ".###.",
        "#...#",
        "#...#",
        ".###.",
        "#...#",
        "#...#",
        ".###.",
    ),
    "9": (
        ".###.",
        "#...#",
        "#...#",
        ".####",
        "....#",
        "...#.",
        ".##..",
    ),
    ".": (
        ".....",
        ".....",
        ".....",
        ".....",
        ".....",
        ".##..",
        ".##..",
    ),
    ",": (
        ".....",
        ".....",
        ".....",
        ".....",
        ".....",
        "..#..",
        ".##..",
    ),
}


def _render_gold_text(
    text: str,
    *,
    scale: int = 2,
    spacing: int = 4,
    pad: int = 6,
    gold_bgr: tuple[int, int, int] = (242, 245, 248),
    bg_bgr: tuple[int, int, int] = (80, 40, 20),
) -> np.ndarray:
    """Render crisp synthetic white Entries/Jackpot BGR text matching isolate_entries_mask."""
    glyph_h = 7 * scale
    glyph_w = 5 * scale
    total_w = pad * 2 + len(text) * glyph_w + max(0, len(text) - 1) * spacing
    total_h = pad * 2 + glyph_h
    img = np.empty((total_h, total_w, 3), dtype=np.uint8)
    img[:, :] = bg_bgr

    x_cursor = pad
    for ch in text:
        pattern = _GLYPH_BITMAPS[ch]
        for r_idx, row in enumerate(pattern):
            for c_idx, cell in enumerate(row):
                if cell == "#":
                    y0 = pad + r_idx * scale
                    x0 = x_cursor + c_idx * scale
                    img[y0 : y0 + scale, x0 : x0 + scale] = gold_bgr
        x_cursor += glyph_w + spacing
    return img


class _MockOnnxClassifier:
    def __init__(self, forced_digit: str, available: bool = True) -> None:
        self._forced = forced_digit
        self.available = available
        self.status = "READY" if available else "NO_MODEL_FILE"

    def predict_glyph(self, glyph_16x12: np.ndarray) -> tuple[str, float, float] | None:
        if not self.available:
            return None
        return self._forced, 0.99, 0.01


def test_verified_balance_reader_enforces_tier1_floors() -> None:
    with pytest.raises(ValueError):
        VerifiedBalanceReader(min_confidence=0.85)
    with pytest.raises(ValueError):
        VerifiedBalanceReader(min_margin=0.04)
    with pytest.raises(ValueError):
        VerifiedBalanceReader(abstain_on_decimals=False)

    reader = VerifiedBalanceReader()

    # Empty read abstains
    empty = reader.evaluate_digits([])
    assert isinstance(empty, BalanceRead)
    assert empty.abstained is True
    assert empty.value is None

    # Low confidence (0.85 < 0.86) abstains
    low_conf = reader.evaluate_digits([("5", 0.85, 0.60)])
    assert low_conf.abstained is True
    assert low_conf.value is None
    assert low_conf.abstain_reason == "low_confidence"

    # Low margin (0.03 < 0.05) abstains
    low_margin = reader.evaluate_digits([("5", 0.94, 0.91)])
    assert low_margin.abstained is True
    assert low_margin.value is None
    assert low_margin.abstain_reason == "low_margin"

    # Decimal abstains
    decimal_read = reader.evaluate_digits([("1", 0.96, 0.70), (".", 0.99, 0.10), ("5", 0.95, 0.70)])
    assert decimal_read.abstained is True
    assert decimal_read.has_decimal is True
    assert decimal_read.value is None
    assert decimal_read.abstain_reason == "decimal_detected"

    # Valid read (0.94 confidence, 0.15 margin) accepted
    valid = reader.evaluate_digits([("5", 0.94, 0.79), ("0", 0.96, 0.75)])
    assert valid.abstained is False
    assert valid.is_valid is True
    assert valid.value == 50.0
    assert valid.raw_text == "50"

    # Also supports DigitScore and score-map dicts
    valid_ds = reader.evaluate_digits([DigitScore("2", 0.95, 0.70), DigitScore("5", 0.94, 0.79)])
    assert valid_ds.is_valid is True and valid_ds.value == 25.0

    valid_map = reader.evaluate_digits([{"7": 0.94, "1": 0.79}, {"0": 0.95, "8": 0.75}])
    assert valid_map.is_valid is True and valid_map.value == 70.0


def test_onnx_digit_classifier_missing_file_reports_no_model_file(tmp_path: Path) -> None:
    clf = OnnxDigitClassifier(tmp_path / "missing_model.onnx")
    assert clf.available is False
    assert clf.status == "NO_MODEL_FILE"
    assert clf.predict_scores(np.zeros((16, 12), dtype=np.float32)) is None
    assert clf.predict_glyph(np.zeros((16, 12), dtype=np.float32)) is None


def test_template_calibrator_coverage_cap_and_atomic_persistence(tmp_path: Path) -> None:
    tmpl_path = tmp_path / "session_templates.json"
    cal = DigitTemplateCalibrator(tmpl_path)

    initial_cov = cal.coverage_summary(min_samples=3)
    assert initial_cov["ready"] is False
    assert len(initial_cov["missing_digits"]) == 10
    assert initial_cov["total_templates"] == 0

    all_digits_crop = _render_gold_text("0123456789")
    for _ in range(3):
        added = cal.add_confirmed_crop(all_digits_crop, "0123456789")
        assert added == 10

    assert tmpl_path.is_file()
    assert not tmpl_path.with_name(f"{tmpl_path.name}.tmp").exists()

    cov = cal.coverage_summary(min_samples=3)
    assert cov["ready"] is True
    assert cov["missing_digits"] == []
    assert all(cov["counts"][str(d)] == 3 for d in range(10))

    # Comma-formatted Entries crop calibrates cleanly
    added_comma = cal.add_confirmed_crop(_render_gold_text("1,000"), "1,000")
    assert added_comma == 4

    # Cap at 12 normalized templates per digit
    single_five = _render_gold_text("5")
    for _ in range(15):
        cal.add_confirmed_crop(single_five, "5")
    assert cal.coverage_summary(min_samples=3)["counts"]["5"] == 12

    # Reload cleanly from disk
    reloaded = DigitTemplateCalibrator(tmpl_path)
    assert reloaded.coverage_summary(min_samples=3)["counts"]["5"] == 12
    assert reloaded.coverage_summary(min_samples=3)["ready"] is True

    # Reject decimal truth_digits and mismatched glyph count fail-closed
    with pytest.raises(ValueError):
        cal.add_confirmed_crop(_render_gold_text("12.5"), "12.5")
    with pytest.raises(ValueError):
        cal.add_confirmed_crop(_render_gold_text("123"), "12")


def test_live_gold_channel_ocr_and_jackpot_reader(tmp_path: Path) -> None:
    tmpl_path = tmp_path / "session_templates.json"
    cal = DigitTemplateCalibrator(tmpl_path)

    # Without templates -> fails closed
    empty_ocr = LiveGoldChannelOcr(cal)
    no_tmpl = empty_ocr.read_balance(_render_gold_text("1,250"))
    assert no_tmpl.abstained is True
    assert no_tmpl.abstain_reason == "no_templates"

    # Calibrate digits 0-9
    cal.add_confirmed_crop(_render_gold_text("0123456789"), "0123456789")
    ocr = LiveGoldChannelOcr(cal)

    # Place white Entries crop with comma inside a full BGR frame and read via ROI
    frame = np.full((120, 320, 3), (40, 20, 10), dtype=np.uint8)
    bal_crop = _render_gold_text("1,250")
    bh, bw = bal_crop.shape[:2]
    frame[10 : 10 + bh, 20 : 20 + bw] = bal_crop
    bal_read = ocr.read_balance(frame, (20, 10, 20 + bw, 10 + bh))
    assert bal_read.abstained is False
    assert bal_read.is_valid is True
    assert bal_read.value == 1250.0
    assert bal_read.raw_text == "1250"

    # Neural agreement check when enabled and available
    disagree_ocr = LiveGoldChannelOcr(
        cal,
        onnx_classifier=_MockOnnxClassifier("9", available=True),  # type: ignore[arg-type]
        neural_enabled=True,
    )
    disagreed = disagree_ocr.read_crop(_render_gold_text("5"))
    assert disagreed.abstained is True
    assert disagreed.abstain_reason == "neural_disagreement"

    agree_ocr = LiveGoldChannelOcr(
        cal,
        onnx_classifier=_MockOnnxClassifier("5", available=True),  # type: ignore[arg-type]
        neural_enabled=True,
    )
    agreed = agree_ocr.read_crop(_render_gold_text("5"))
    assert agreed.abstained is False and agreed.value == 5.0

    # Read-only JackpotOcrReader tracks last_value and peak_value (comma-formatted white pills)
    jp_reader = JackpotOcrReader(ocr)
    assert jp_reader.last_value is None and jp_reader.peak_value is None

    for val_str, expected_val, expected_peak in [
        ("2,396", 2396.0, 2396.0),
        ("19,728", 19728.0, 19728.0),
        ("6,200", 6200.0, 19728.0),
    ]:
        jp_frame = np.full((120, 320, 3), (30, 15, 10), dtype=np.uint8)
        jp_crop = _render_gold_text(val_str)
        jh, jw = jp_crop.shape[:2]
        jp_frame[5 : 5 + jh, 40 : 40 + jw] = jp_crop
        res = jp_reader.read_frame(jp_frame, (40, 5, 40 + jw, 5 + jh))
        assert res.is_valid is True
        assert res.source == "jackpot_ocr"
        assert jp_reader.last_value == expected_val
        assert jp_reader.peak_value == expected_peak


def test_motion_target_detector_tracks_velocity_and_ev_score() -> None:
    detector = MotionTargetDetector(downsample=4, diff_threshold=20.0, min_blob_pixels=4)
    playfield = (20, 20, 260, 180)

    def _make_frame(sprite_x: int, sprite_y: int) -> np.ndarray:
        frame = np.full((200, 300, 3), 25, dtype=np.uint8)
        frame[sprite_y : sprite_y + 24, sprite_x : sprite_x + 24] = (200, 220, 240)
        return frame

    # First frame initializes baseline
    t0 = detector.detect(_make_frame(60, 80), playfield, timestamp=1.0)
    assert t0 == []

    # Second frame detects moving target
    t1 = detector.detect(_make_frame(80, 80), playfield, timestamp=1.1)
    assert len(t1) >= 1
    first = t1[0]
    assert isinstance(first, TargetState)
    assert first.ev_score > 0.0
    assert playfield[0] <= first.x <= playfield[2]
    assert playfield[1] <= first.y <= playfield[3]

    # Third frame tracks same target_id with positive rightward velocity
    t2 = detector.detect(_make_frame(100, 80), playfield, timestamp=1.2)
    assert len(t2) >= 1
    second = t2[0]
    assert second.target_id == first.target_id
    assert second.vx > 0.0
    assert second.ev_score > 0.0
    assert second.track_age_frames == 2

    # Static next frame yields no motion targets
    t3 = detector.detect(_make_frame(100, 80), playfield, timestamp=1.3)
    assert t3 == []
