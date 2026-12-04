"""Slice a 0-9 digit strip image into per-digit templates under digits/."""
import os
import sys
import cv2


def main(src_path, out_dir="digits"):
    src = cv2.imread(src_path)
    if src is None:
        raise FileNotFoundError(f"could not read image: {src_path}")
    os.makedirs(out_dir, exist_ok=True)
    g = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    boxes = [
        cv2.boundingRect(c)
        for c in cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    ]
    if not boxes:
        raise RuntimeError("no digit contours found")
    h = max(b[3] for b in boxes)
    for i, (x, y, w, hh) in enumerate(sorted([b for b in boxes if b[3] > h * 0.6])[:10]):
        cv2.imwrite(os.path.join(out_dir, f"{i}.png"), th[y : y + hh, x : x + w])


if __name__ == "__main__":
    main(sys.argv[1])
