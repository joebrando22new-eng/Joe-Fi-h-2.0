"""Validated HUD OCR & template digit reader with quorum and jump-guard gates."""
import re
from collections import Counter, deque
from pathlib import Path
import cv2
import pytesseract
from paths import data_dir

SUFFIX = {"k": 1e3, "m": 1e6}
CONF_MIN = 45
BASE_DIR = data_dir()


def _templates(digits_dir=None):
    out = {}
    root = Path(digits_dir) if digits_dir else (Path("./digits") if Path("./digits").exists() else data_dir() / "digits")
    if not root.exists():
        return out
    for p in root.glob("*.png"):
        if p.stem.isdigit():
            img = cv2.imread(str(p))
            if img is not None:
                out[p.stem] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return out


def _prep(crop, scale=4):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() < 127:
        th = cv2.bitwise_not(th)
    return cv2.copyMakeBorder(th, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)


def normalise(text):
    t = re.sub(r"[\s$€£]", "", text or "")
    t = t.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1").replace("S", "5")
    if not t:
        return None
    mult = 1.0
    if t[-1].lower() in SUFFIX:
        mult, t = SUFFIX[t[-1].lower()], t[:-1]
    if not t or not re.fullmatch(r"[\d.,]+", t):
        return None

    def dec(s, sep):
        head, _, tail = s.rpartition(sep)
        if not head:
            return None
        return (
            s.replace(sep, "")
            if (tail and len(tail) == 3 and head != "0")
            else head.replace(sep, "") + "." + tail
        )

    if "," in t and "." in t:
        t = dec(t, ",") if t.rfind(",") > t.rfind(".") else t.replace(",", "")
    elif "," in t:
        t = dec(t, ",")
    elif t.count(".") > 1:
        t = t.replace(".", "")
    elif "." in t:
        t = dec(t, ".")
    try:
        v = float(t) * mult
    except (TypeError, ValueError):
        return None
    return v if 0 <= v < 1e9 else None


def _ocr(img):
    out = []
    for psm in (7, 8, 13):
        try:
            d = pytesseract.image_to_data(
                img,
                config=f"--psm {psm} -c tessedit_char_whitelist=0123456789.,kKmM$",
                output_type=pytesseract.Output.DICT,
            )
        except Exception:
            continue
        words = [
            (w, int(float(c)))
            for w, c in zip(d["text"], d["conf"])
            if w.strip() and int(float(c)) >= CONF_MIN
        ]
        if words:
            out.append(("".join(w for w, _ in words), max(c for _, c in words)))
    return out


def _template(img, tmpl):
    if not tmpl:
        return None
    inv = cv2.bitwise_not(img)
    boxes = [
        cv2.boundingRect(c)
        for c in cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    ]
    boxes = [b for b in boxes if 8 < b[3] < img.shape[0] * 0.9]
    if not boxes:
        return None
    out, best = [], 0.0
    for x, y, w, h in sorted(boxes):
        g = cv2.resize(inv[y : y + h, x : x + w], (20, 28))
        b, lab = -1.0, None
        for k, t in tmpl.items():
            r = cv2.matchTemplate(g, cv2.resize(t, (20, 28)), cv2.TM_CCOEFF_NORMED).max()
            if r > b:
                b, lab = r, k
        if b < 0.45:
            return None
        out.append(lab)
        best = max(best, b)
    return ("".join(out), int(best * 100))


class FieldReader:
    provenance = "measured"

    def __init__(self, rect, ladder=None, lo=0, hi=1e9, tmpl=None):
        self.rect, self.ladder, self.lo, self.hi = rect, ladder, lo, hi
        self.tmpl = tmpl or {}
        self.hist = deque(maxlen=5)
        self.last, self.last_t = None, 0.0

    def read(self, frame, now):
        x, y, w, h = [int(v) for v in self.rect]
        crop = frame[y : y + h, x : x + w]
        if crop.size == 0 or float(crop.std()) < 8.0:
            return None
        img = _prep(crop)
        cands = _ocr(img)
        t = _template(img, self.tmpl)
        if t:
            cands.append(t)
        for text, _ in cands:
            v = normalise(text)
            if v is None or not (self.lo <= v <= self.hi):
                continue
            if self.ladder and not any(
                abs(v - l) <= max(0.02 * l, 0.001) for l in self.ladder
            ):
                continue
            self.hist.append(round(v, 4))
            break
        if len(self.hist) < 3:
            return None
        value, n = Counter(self.hist).most_common(1)[0]
        if n < 3:
            return None
        if (
            self.last is not None
            and self.last > 0
            and now - self.last_t < 1.0
            and abs(value - self.last) / self.last > 0.6
        ):
            return None
        self.last, self.last_t = value, now
        return value


class HudReader:
    def __init__(self, prof, values, ladder=None, foreign=None):
        tmpl = _templates()
        self.fields, self.foreign = {}, {}
        self.latest = {}
        for name, rect in (prof.get("hud_fields") or {}).items():
            if name == "balance":
                self.fields[name] = FieldReader(rect, tmpl=tmpl)
            elif name == "wager":
                self.fields[name] = FieldReader(rect, ladder=ladder, tmpl=tmpl)
        for seat, spec in (foreign or {}).items():
            self.foreign[seat] = {
                "balance": FieldReader(spec["balance"], tmpl=tmpl),
                "wager": FieldReader(spec["wager"], ladder=ladder, tmpl=tmpl),
            }

    def get(self, name, default=None):
        return self.latest.get(name, default)

    def update(self, frame, now):
        out = {}
        for n, r in self.fields.items():
            v = r.read(frame, now)
            if v is not None:
                out[n] = v
                self.latest[n] = v
        return out

    def update_foreign(self, frame, now):
        out = {}
        for seat, fs in self.foreign.items():
            b = fs["balance"].read(frame, now)
            w = fs["wager"].read(frame, now)
            if b is not None or w is not None:
                out[seat] = {"balance": b, "wager": w, "provenance": "measured"}
        return out
