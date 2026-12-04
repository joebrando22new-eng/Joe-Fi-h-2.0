"""Issue 2 tests: src/readverify.py anchor/delta confirmation and refusal semantics."""
import cv2
import numpy as np
import prep
import readverify


def _render_glyph(digit, w=14, h=24, fg=(245, 245, 245), bg=(18, 18, 18)):
    canvas = np.full((h, w, 3), bg, np.uint8)
    bits = prep.TOPOLOGY[str(digit)]
    mid = h // 2
    if str(digit) == "1":
        cv2.rectangle(canvas, (w - 3, 1), (w - 2, h - 2), fg, -1)
        cv2.rectangle(canvas, (4, 6), (w - 3, 6), fg, -1)
        return canvas
    if str(digit) == "4":
        cv2.rectangle(canvas, (1, 1), (1, mid), fg, -1)
        cv2.rectangle(canvas, (w - 2, 1), (w - 2, h - 2), fg, -1)
        cv2.rectangle(canvas, (1, mid), (w - 2, mid + 1), fg, -1)
        return canvas
    x_bar = 4 if str(digit) in ("2", "3", "5", "9") else 3
    if bits[0] == "1":
        cv2.rectangle(canvas, (3, 1), (w - 4, 2), fg, -1)
    if bits[1] == "1":
        cv2.rectangle(canvas, (w - 3, 4), (w - 2, mid - 2), fg, -1)
    if bits[2] == "1":
        cv2.rectangle(canvas, (w - 3, mid + 3), (w - 2, h - 4), fg, -1)
    if bits[3] == "1":
        cv2.rectangle(canvas, (x_bar, h - 3), (w - 4, h - 2), fg, -1)
    if bits[4] == "1":
        cv2.rectangle(canvas, (1, mid + 3), (2, h - 4), fg, -1)
    if bits[5] == "1":
        cv2.rectangle(canvas, (1, 4), (2, mid - 2), fg, -1)
    if bits[6] == "1":
        cv2.rectangle(canvas, (x_bar, mid), (w - 4, mid + 1), fg, -1)
    return canvas


def _make_templates(tmp_path):
    ddir = tmp_path / "digits"
    ddir.mkdir()
    strip = np.full((30, 200, 3), 18, np.uint8)
    for i, d in enumerate("0123456789"):
        strip[3:27, 5 + i * 19 : 5 + i * 19 + 14] = _render_glyph(d)
    p = prep.prepare(strip)["joined"]
    for i, (sx, sw) in enumerate(prep.segments(p)):
        ys = np.where((p[:, sx : sx + sw] > 0).any(axis=1))[0]
        top, bot = int(ys[0]), int(ys[-1])
        cv2.imwrite(str(ddir / f"{i}.png"), p[top : bot + 1, sx : sx + sw])
    return ddir


def _make_hud_frame(text, box=(150, 555, 100, 32)):
    frame = np.full((625, 1366, 3), 25, np.uint8)
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), (18, 18, 18), -1)
    for idx, ch in enumerate(str(text)):
        gx = x + 6 + idx * 19
        frame[y + 4 : y + 28, gx : gx + 14] = _render_glyph(ch)
    return frame


def test_verifier_anchor_delta_unexplained_and_frozen(tmp_path):
    ddir = _make_templates(tmp_path)
    box = [150, 555, 100, 32]
    v = readverify.Verifier([1.0, 2.0, 5.0, 10.0], digits_dir=ddir)

    # 1. Anchor match confirms
    f_anchor = _make_hud_frame("2000", box)
    r1 = v.read(f_anchor, box, anchor=2000.0, last_accepted=None, last_stake=20.0)
    assert r1 == readverify.Read(True, 2000.0, "anchor")

    # 2. Exact negative delta of stake confirms
    f_delta = _make_hud_frame("1980", box)
    r2 = v.read(f_delta, box, anchor=2000.0, last_accepted=2000.0, last_stake=20.0)
    assert r2 == readverify.Read(True, 1980.0, "delta")

    # 3. Unexplained delta refuses with delta in message
    f_bad = _make_hud_frame("1950", box)
    r3 = v.read(f_bad, box, anchor=2000.0, last_accepted=2000.0, last_stake=20.0)
    assert r3.confirmed is False
    assert r3.reason == "unconfirmed -50.00"

    # 4. Frozen frame read twice confirms once then refuses "unconfirmed 0.00"
    r_first = v.read(f_anchor, box, anchor=2000.0, last_accepted=None, last_stake=20.0)
    assert r_first.confirmed is True
    assert r_first.reason == "anchor"
    r_frozen = v.read(f_anchor, box, anchor=2000.0, last_accepted=r_first.value, last_stake=20.0)
    assert r_frozen.confirmed is False
    assert r_frozen.reason == "unconfirmed 0.00"
