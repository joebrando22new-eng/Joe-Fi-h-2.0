"""Slice a 0-9 digit strip image into per-digit templates under digits/ using prep.prepare (upscaled first)."""
import argparse
import os
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import prep


def render_glyph(digit, w=14, h=24, fg=(245, 245, 245), bg=(18, 18, 18)):
    """Render a topology-valid 7-segment glyph onto a dark plate."""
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


def bootstrap_strip():
    strip = np.full((30, 200, 3), 18, np.uint8)
    for i, d in enumerate("0123456789"):
        strip[3:27, 5 + i * 19 : 5 + i * 19 + 14] = render_glyph(d)
    return strip


def slice_strip(src, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    prepped = prep.prepare(src)
    if prepped is None:
        raise RuntimeError("empty strip image")
    joined = prepped["joined"]
    spans = prep.segments(joined)
    if len(spans) < 10:
        raise RuntimeError(f"expected 10 digit segments, found {len(spans)}")
    written = []
    for i, (sx, sw) in enumerate(spans[:10]):
        ys = np.where((joined[:, sx : sx + sw] > 0).any(axis=1))[0]
        if not len(ys):
            raise RuntimeError(f"empty span for digit {i}")
        top, bot = int(ys[0]), int(ys[-1])
        out_path = os.path.join(out_dir, f"{i}.png")
        cv2.imwrite(out_path, joined[top : bot + 1, sx : sx + sw])
        written.append(out_path)
    return written


def main(src_path=None, out_dir=None, bootstrap=False):
    out_dir = str(out_dir or (ROOT / "digits"))
    if bootstrap or not src_path:
        src = bootstrap_strip()
    else:
        src = cv2.imread(src_path)
        if src is None:
            raise FileNotFoundError(f"could not read image: {src_path}")
    return slice_strip(src, out_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", nargs="?")
    p.add_argument("--out", default=str(ROOT / "digits"))
    p.add_argument("--bootstrap", action="store_true")
    a = p.parse_args()
    main(a.src, a.out, bootstrap=a.bootstrap or not a.src)
