"""OCR paytable/rules overlay importer with validation warnings and provenance."""
import re
import cv2
import pytesseract

ROW = re.compile(
    r"(?P<name>[A-Za-z][A-Za-z '\-]{2,24}|[\u4e00-\u9fff]{2,8}).{0,24}?(?P<v>\d{1,5})\s*[x×X]"
)
NUM = re.compile(r"\d[\d.,]{0,7}")
BET = ("bet", "wager", "stake", "下注", "押注", "cược")
AMMO = ("ammo", "bullet", "bullets", "capacity", "shots", "子弹", "đạn")
REFILL = ("refill", "reload", "buy", "充值", "nạp")
RTP_LABEL = ("rtp", "return", "payout", "還元", "返還率")


def _norm(s):
    return s.strip().lower().replace("$", "")


def _num(t):
    m = NUM.search(t)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", "").rstrip("."))
    except ValueError:
        return None


def _words(frame, lang):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    try:
        d = pytesseract.image_to_data(
            g, lang=lang, config="--psm 6", output_type=pytesseract.Output.DICT
        )
    except Exception:
        return []
    return [
        {"text": t.strip(), "x": d["left"][i] / 2, "y": d["top"][i] / 2}
        for i, t in enumerate(d["text"])
        if t.strip() and int(float(d["conf"][i])) >= 40
    ]


def _lines(words):
    """Group OCR word tokens into horizontal lines so multi-token rows like 'Turtle 30x' match."""
    buckets = {}
    for w in words:
        buckets.setdefault(round(w["y"] / 18), []).append(w)
    return [
        " ".join(tok["text"] for tok in sorted(toks, key=lambda o: o["x"]))
        for _, toks in sorted(buckets.items())
    ]


def _has(w, lex):
    return any(k in _norm(w["text"]) for k in lex)


def _near(w, pool, dx=620, dy=90):
    return [o for o in pool if abs(o["y"] - w["y"]) < dy and -40 < o["x"] - w["x"] < dx]


def _ladder(words):
    for lab in [w for w in words if _has(w, BET)]:
        for dy in (30, 90):
            nums = []
            for o in _near(lab, words, 620, dy):
                for tok in re.split(r"[,/|]+", o["text"]):
                    v = _num(tok)
                    if v is not None:
                        nums.append((o["x"], v))
            run = []
            for _, v in sorted(nums, key=lambda p: p[0]):
                if not run or v > run[-1] * 1.02:
                    run.append(v)
                elif v < run[-1]:
                    break
            if len(run) >= 2:
                return run, "label"
    rows = {}
    for w in words:
        v = _num(w["text"])
        if v is not None:
            rows.setdefault(round(w["y"] / 18), []).append((w["x"], v))
    best = []
    for cells in rows.values():
        run = []
        for _, v in sorted(cells):
            if not run or v > run[-1] * 1.02:
                run.append(v)
        if len(run) > len(best):
            best = run
    return (best, "row-run") if len(best) >= 3 else ([], "none")


def _single(words, lex):
    for w in words:
        if _has(w, lex):
            cand = [
                (abs(n["x"] - w["x"]) + 4 * abs(n["y"] - w["y"]), n)
                for n in _near(w, words, 260, 110)
                if _num(n["text"]) is not None
            ]
            if cand:
                return _num(min(cand, key=lambda p: p[0])[1]["text"])
    return None


def _rtp(words):
    for w in words:
        if _has(w, RTP_LABEL):
            for n in _near(w, words, 200, 60):
                m = re.search(r"(\d{1,2}(?:\.\d+)?)\s*%", n["text"])
                if m and 80 <= float(m.group(1)) <= 100:
                    return float(m.group(1)) / 100
    return None


def _check_ladder(l):
    w = []
    if not l:
        return l, ["no ladder found"]
    if not 2 <= len(l) <= 12:
        w.append("ladder length")
    if any(b <= a for a, b in zip(l, l[1:])):
        w.append("not increasing")
    r = [b / a for a, b in zip(l, l[1:]) if a]
    if r and (min(r) < 1.05 or max(r) > 10):
        w.append("implausible ratios")
    return l, w


def parse_overlay(frame, lang="eng"):
    words = _words(frame, lang)
    rows, seen = [], set()
    for text in [w["text"] for w in words] + _lines(words):
        for m in ROW.finditer(text):
            n = re.sub(r"\s+", "_", m.group("name").strip().lower())
            if n in seen:
                continue
            seen.add(n)
            v = int(m.group("v"))
            rows.append(
                {
                    "name": n,
                    "value": v,
                    "shots_est": max(1, int(round(v**0.55))),
                    "tier": min(7, max(1, int(v**0.30))),
                    "provenance": "measured",
                }
            )
    lad, how = _ladder(words)
    lad, lw = _check_ladder(lad)
    ammo = _single(words, AMMO)
    aw = (
        []
        if ammo and float(ammo).is_integer() and 10 <= ammo <= 99999
        else ["ammo implausible"]
    )
    return {
        "rows": rows,
        "ladder": lad,
        "ladder_from": how,
        "ammo": ammo,
        "refill_cost": _single(words, REFILL),
        "modeled_rtp": _rtp(words),
        "provenance": "measured",
        "warnings": ([] if rows else ["no rows found"]) + lw + aw,
    }
