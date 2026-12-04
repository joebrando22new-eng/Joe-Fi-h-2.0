"""Read values printed above fish, plus wave banner and progressive jackpot scroll.

Primary value source (provenance: measured); static table is fallback only.
"""
import re
import cv2
import numpy as np
import pytesseract

TOKEN = re.compile(r"^\d{1,4}$")
BANNER_RE = re.compile(r"(school\s+of\s+fish|bullets?\s+ready|here\s+comes)", re.I)
JP_NUM_RE = re.compile(r"\d[\d,]{1,9}(?:\.\d{1,2})?")


def _extract_boxes(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    boxes = []
    for morph in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        m = cv2.morphologyEx(g, morph, kernel)
        if m.max() < 15:
            continue
        _, th = cv2.threshold(m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = cv2.dilate(th, np.ones((2, 4), np.uint8), iterations=1)
        for c in cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if 10 < h < 34 and 12 < w < 100 and 0.6 < w / h < 5.5:
                boxes.append((x, y, w, h))
    # Deduplicate overlapping boxes
    dedup = []
    for x, y, w, h in boxes:
        cx, cy = x + w / 2, y + h / 2
        if any(
            abs((ox + ow / 2) - cx) < 16 and abs((oy + oh / 2) - cy) < 12
            for ox, oy, ow, oh in dedup
        ):
            continue
        dedup.append((x, y, w, h))
    return g, dedup


def _ocr_box(g, x, y, w, h):
    pad = 2
    y0, y1 = max(0, y - pad), min(g.shape[0], y + h + pad)
    x0, x1 = max(0, x - pad), min(g.shape[1], x + w + pad)
    crop = cv2.resize(g[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() < 127:
        th = cv2.bitwise_not(th)
    th = cv2.copyMakeBorder(th, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    try:
        txt = pytesseract.image_to_string(
            th, config="--psm 7 -c tessedit_char_whitelist=0123456789"
        ).strip()
    except Exception:
        return None
    if TOKEN.match(txt):
        v = int(txt)
        if 1 <= v <= 2000:
            return v
    return None


def _candidates(frame):
    g, boxes = _extract_boxes(frame)
    out = []
    for x, y, w, h in boxes:
        v = _ocr_box(g, x, y, w, h)
        if v is not None:
            out.append({"box": [x, y, w, h], "value": v, "provenance": "measured"})
    return out


def attach(frame, tracks, radius=60):
    """Stamp track.field_value (provenance='measured') from nearest printed numeral above it."""
    if not tracks:
        return tracks
    g, boxes = _extract_boxes(frame)
    for x, y, w, h in boxes:
        cx, cy = x + w / 2, y + h / 2
        best, dist = None, float(radius)
        for t in tracks:
            tx, ty = t.center
            if not (-50 < ty - cy < 120):
                continue
            d = ((tx - cx) ** 2 + (ty - cy) ** 2) ** 0.5
            if d < dist:
                best, dist = t, d
        if best is None:
            continue
        v = _ocr_box(g, x, y, w, h)
        if v is not None:
            best.field_value = v
            best.field_provenance = "measured"
    return tracks


def detect_wave_banner(frame, rect):
    """Return True if the school-of-fish wave banner is visible in rect."""
    if not rect or frame is None:
        return False
    x, y, w, h = [int(v) for v in rect]
    crop = frame[y : y + h, x : x + w]
    if crop.size == 0:
        return False
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if float(g.std()) < 18.0:
        return False
    g = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    try:
        txt = pytesseract.image_to_string(g, config="--psm 7")
    except Exception:
        return False
    return bool(BANNER_RE.search(txt or ""))


def read_jackpot(frame, rect):
    """Read progressive jackpot values from centre-top scroll. Returns dict with provenance."""
    if not rect or frame is None:
        return None
    x, y, w, h = [int(v) for v in rect]
    crop = frame[y : y + h, x : x + w]
    if crop.size == 0:
        return None
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() < 127:
        th = cv2.bitwise_not(th)
    try:
        txt = pytesseract.image_to_string(
            th, config="--psm 6 -c tessedit_char_whitelist=0123456789.,GRANDMAJORMINORMINI "
        )
    except Exception:
        return None
    nums = []
    for m in JP_NUM_RE.findall(txt or ""):
        try:
            v = float(m.replace(",", ""))
            if 10.0 <= v < 1e9:
                nums.append(v)
        except ValueError:
            continue
    if not nums:
        return None
    return {"max": max(nums), "values": nums, "provenance": "measured"}
