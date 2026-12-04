"""Issue 5 tests: contend.py lifetime estimation + fill.py damage bar reader."""
import cv2
import numpy as np
import pytest
from contend import Contention
from detect import Track
from fill import fill_fraction


def test_contention_infinite_finite_and_prune():
    c = Contention(window=12)
    t = Track(7, "gold", (100, 100, 180, 160), fill=0.0)
    assert c.lifetime_ms(t, 1.0) == float("inf")

    # Single hit still yields infinite lifetime
    c.note(7, 1.0)
    assert c.lifetime_ms(t, 1.1) == float("inf")

    # Two hits over 0.5s => rate=4 hits/s; fill=0.5 => remaining 0.5 / 4 * 1000 = 125ms
    c.note(7, 1.5)
    t.fill = 0.5
    assert c.lifetime_ms(t, 1.5) == pytest.approx(125.0)

    c.prune(set())
    assert c.lifetime_ms(t, 1.6) == float("inf")


def test_fill_fraction_empty_and_lit_band():
    empty = np.zeros((100, 120, 3), dtype=np.uint8)
    assert fill_fraction(empty, (10, 10, 90, 60)) == (0.0, 0.0)

    # Draw bright green saturated bar across half of a 40px box width (cols 10..30 of 10..50)
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    cv2.rectangle(frame, (10, 54), (29, 59), (0, 220, 40), -1)
    frac, coverage = fill_fraction(frame, (10, 10, 50, 60))
    assert frac == pytest.approx(1.0)
    assert coverage == pytest.approx(0.5)
