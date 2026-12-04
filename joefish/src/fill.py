"""Read sprite damage/fill bar fraction in lower strip of bounding box."""
import cv2
import numpy as np


def fill_fraction(frame, box):
    """Read the damage bar in the lower strip of the sprite bbox."""
    x1, y1, x2, y2 = [int(v) for v in box]
    band = frame[max(y1, y2 - 6) : y2, x1:x2]
    if band.size == 0 or band.shape[1] < 8:
        return 0.0, 0.0
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    live = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 90)).any(axis=0)
    if not live.any():
        return 0.0, 0.0
    idx = np.where(live)[0]
    span = idx[-1] - idx[0] + 1
    filled = live[idx[0] : idx[-1] + 1].sum()
    return float(filled / span), min(1.0, span / band.shape[1])
