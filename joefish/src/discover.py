"""Unsupervised playfield discovery for readouts, cannon anchor, bullet speed, and fish clusters."""
import cv2
import numpy as np
import pytesseract


def readouts(frame, min_conf=55):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    m = cv2.morphologyEx(
        g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    )
    _, th = cv2.threshold(m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.dilate(th, np.ones((3, 5), np.uint8), iterations=2)
    out = []
    for c in cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if not (14 < h < 60 and 24 < w < 320 and 1.2 < w / h < 9):
            continue
        crop = cv2.resize(
            g[y : y + h, x : x + w], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC
        )
        d = pytesseract.image_to_data(
            crop,
            config="--psm 7 -c tessedit_char_whitelist=0123456789.,",
            output_type=pytesseract.Output.DICT,
        )
        conf = max([int(float(v)) for v, t in zip(d["conf"], d["text"]) if t.strip()] or [0])
        txt = "".join(t for t in d["text"] if t.strip())
        if conf < min_conf:
            continue
        try:
            val = float(txt.replace(",", ""))
        except ValueError:
            val = None
        out.append({"box": [x, y, w, h], "conf": conf, "value": val, "provenance": "measured"})
    return sorted(out, key=lambda r: -r["conf"])[:12]


def assign_roles(cands, ladder, ammo_max):
    roles = {}
    for c in cands:
        v = c.get("value")
        if v is None:
            continue
        if ammo_max and float(v).is_integer() and 0 <= v <= ammo_max:
            roles.setdefault("ammo", c["box"])
        if ladder and any(abs(v - l) <= max(0.02 * l, 0.001) for l in ladder):
            roles.setdefault("wager", c["box"])
    if cands:
        roles["balance"] = max(cands, key=lambda c: c.get("value") or 0)["box"]
    return roles


def cannon(frame, frames):
    pts = []
    for a, b in zip(frames, frames[1:]):
        d = cv2.absdiff(
            cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        )
        ys, xs = np.where(d > 55)
        if len(ys):
            keep = ys > a.shape[0] * 0.7
            if keep.any():
                pts.append((float(np.median(xs[keep])), float(np.percentile(ys[keep], 95))))
    if not pts:
        h, w = frame.shape[:2]
        return (w // 2, h - 30)
    return (int(np.median([p[0] for p in pts])), int(np.median([p[1] for p in pts])))


def bullet_speed(frames, origin, fps):
    ds, ts = [], []
    for i, f in enumerate(frames):
        ys, xs = np.where(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > 210)
        if len(xs) < 5:
            continue
        ds.append(float(np.percentile(np.hypot(xs - origin[0], ys - origin[1]), 90)))
        ts.append(i / fps)
    if len(ds) < 3:
        return 2000.0
    return float(max(200.0, np.polyfit(ts, ds, 1)[0]))


def clusters(frames, limit=10):
    bg = cv2.createBackgroundSubtractorMOG2(history=90, varThreshold=26)
    seen = []
    for f in frames:
        mask = cv2.morphologyEx(bg.apply(f), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if 18 < w < 260 and 18 < h < 260 and 0.3 < w / h < 3.2:
                seen.append((x, y, w, h))
    if not seen:
        return []
    feats, crops = [], []
    mid = frames[len(frames) // 2]
    for x, y, w, h in seen[:: max(1, len(seen) // 220)]:
        crop = mid[y : y + h, x : x + w]
        if crop.size == 0:
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        feats.append(
            [
                hsv[:, :, 0].mean() / 180,
                hsv[:, :, 1].mean() / 255,
                hsv[:, :, 2].mean() / 255,
                w / 220,
                h / 220,
            ]
        )
        crops.append(crop)
    if len(feats) < 4:
        return []
    data = np.float32(feats)
    k = min(limit, max(2, len(feats) // 8))
    _, labels, centers = cv2.kmeans(
        data,
        k,
        None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5),
        4,
        cv2.KMEANS_PP_CENTERS,
    )
    out = []
    for i in range(k):
        idx = np.where(labels.flatten() == i)[0]
        if not len(idx):
            continue
        out.append(
            {
                "id": f"c{i}",
                "centroid": centers[i].tolist(),
                "members": [feats[j] for j in idx],
                "n": len(idx),
                "thumb": crops[max(idx, key=lambda j: crops[j].size)],
                "provenance": "inferred",
            }
        )
    return sorted(out, key=lambda c: -c["n"])


def split(cl):
    data = np.float32(cl["members"])
    if len(data) < 4:
        return None
    _, labels, centers = cv2.kmeans(
        data,
        2,
        None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.4),
        4,
        cv2.KMEANS_PP_CENTERS,
    )
    kids = []
    for i in (0, 1):
        idx = np.where(labels.flatten() == i)[0]
        if len(idx) < 2:
            return None
        kids.append(
            {
                **cl,
                "id": f"{cl['id']}.{i}",
                "n": len(idx),
                "centroid": centers[i].tolist(),
                "members": [cl["members"][j] for j in idx],
            }
        )
    return kids


def merge(a, b):
    n = a["n"] + b["n"]
    return {
        "id": a["id"],
        "n": n,
        "thumb": a["thumb"] if a["n"] >= b["n"] else b["thumb"],
        "centroid": [(x * a["n"] + y * b["n"]) / n for x, y in zip(a["centroid"], b["centroid"])],
        "members": a["members"] + b["members"],
        "provenance": "inferred",
    }
