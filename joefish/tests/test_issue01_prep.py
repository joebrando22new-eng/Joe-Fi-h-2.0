"""Issue 1 tests: src/prep.py preprocessing, segmentation, height variance, topology."""
import cv2
import numpy as np
import prep


def _draw_7seg_mask(digit, w=36, h=60):
    img = np.zeros((h, w), dtype=np.uint8)
    bits = prep.TOPOLOGY[str(digit)]
    mid = h // 2
    if bits[0] == "1":
        cv2.rectangle(img, (4, 2), (w - 5, 8), 255, -1)
    if bits[1] == "1":
        cv2.rectangle(img, (w - 8, 8), (w - 2, mid - 3), 255, -1)
    if bits[2] == "1":
        cv2.rectangle(img, (w - 8, mid + 3), (w - 2, h - 8), 255, -1)
    if bits[3] == "1":
        cv2.rectangle(img, (4, h - 9), (w - 5, h - 3), 255, -1)
    if bits[4] == "1":
        cv2.rectangle(img, (1, mid + 3), (7, h - 8), 255, -1)
    if bits[5] == "1":
        cv2.rectangle(img, (1, 8), (7, mid - 3), 255, -1)
    if bits[6] == "1":
        cv2.rectangle(img, (4, mid - 3), (w - 5, mid + 3), 255, -1)
    return img


def test_40x14_crop_segments_and_height_variance():
    crop = np.full((14, 40, 3), 15, dtype=np.uint8)
    for idx in range(3):
        x0 = 3 + idx * 12
        cv2.rectangle(crop, (x0, 2), (x0 + 7, 11), (240, 240, 240), 1)
    res = prep.prepare(crop)
    assert res is not None
    spans = prep.segments(res["joined"])
    assert len(spans) == 3
    assert prep.height_variance(res["joined"], spans) < 0.35


def test_topology_separates_0_from_8_and_5_from_6():
    m0 = _draw_7seg_mask("0")
    m8 = _draw_7seg_mask("8")
    assert prep.topology_ok("0", m0, 0, m0.shape[1], 0, m0.shape[0] - 1) is True
    assert prep.topology_ok("8", m0, 0, m0.shape[1], 0, m0.shape[0] - 1) is False
    assert prep.topology_ok("8", m8, 0, m8.shape[1], 0, m8.shape[0] - 1) is True
    assert prep.topology_ok("0", m8, 0, m8.shape[1], 0, m8.shape[0] - 1) is False

    m5 = _draw_7seg_mask("5")
    m6 = _draw_7seg_mask("6")
    assert prep.topology_ok("5", m5, 0, m5.shape[1], 0, m5.shape[0] - 1) is True
    assert prep.topology_ok("6", m5, 0, m5.shape[1], 0, m5.shape[0] - 1) is False
    assert prep.topology_ok("6", m6, 0, m6.shape[1], 0, m6.shape[0] - 1) is True
    assert prep.topology_ok("5", m6, 0, m6.shape[1], 0, m6.shape[0] - 1) is False


def test_no_thresholding_at_native_resolution(monkeypatch):
    crop = np.full((14, 40, 3), 15, dtype=np.uint8)
    cv2.rectangle(crop, (5, 2), (12, 11), (240, 240, 240), 1)
    seen_shapes = []

    orig_thresh = cv2.threshold
    orig_adapt = cv2.adaptiveThreshold

    def spy_thresh(src, *a, **kw):
        seen_shapes.append(src.shape[:2])
        return orig_thresh(src, *a, **kw)

    def spy_adapt(src, *a, **kw):
        seen_shapes.append(src.shape[:2])
        return orig_adapt(src, *a, **kw)

    monkeypatch.setattr(cv2, "threshold", spy_thresh)
    monkeypatch.setattr(cv2, "adaptiveThreshold", spy_adapt)
    out = prep.prepare(crop)
    assert out["joined"].shape == (14 * 3, 40 * 3)
    assert out["adaptive"].shape == (14 * 3, 40 * 3)
    assert all(s == (14 * 3, 40 * 3) for s in seen_shapes)
