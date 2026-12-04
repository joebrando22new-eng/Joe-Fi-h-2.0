"""Issue 14 tests: Ledger shot schema (contention_s, distance_px, gun) and outcome resolution."""
import numpy as np

from detect import Track
from learn import Model
from ledger import Ledger
from readverify import Read


def test_shot_row_records_contention_distance_gun_and_resolves_outcome(tmp_path):
    vals = {"gold": (40.0, 7)}
    led = Ledger("dragonfury.club", 0.95, vals, 1, path=str(tmp_path / "returns.jsonl"))
    model = Model(str(tmp_path / "m"))
    t = Track(5, "gold", (500, 250, 560, 300), field_value=40)
    x = np.ones(10, np.float32) * 0.3

    row = led.shot(
        t,
        0.50,
        x,
        contention_s=0.25,
        distance_px=438.6,
        gun=0.50,
        payout=40.0,
        now=10.0,
    )
    assert row["contention_s"] > 0
    assert row["distance_px"] > 0
    assert row["gun"] > 0
    assert row["outcome"] == "pending"

    # Unconfirmed read must not resolve
    assert led.on_confirmed_read(Read(False, 0.0, "unconfirmed +20.00"), 100.0, model=model)[0] is False
    assert row["outcome"] == "pending"

    # Non-matching delta must not resolve
    assert led.on_confirmed_read(Read(True, 105.0, "payout"), 100.0, model=model)[0] is False
    assert row["outcome"] == "pending"

    # Confirmed read with delta == gun * payout (0.50 * 40 = 20.00) resolves on first match
    ok, reason = led.on_confirmed_read(Read(True, 120.0, "payout"), 100.0, model=model)
    assert ok is True and reason == "resolved"
    assert row["outcome"] == "hit"
    assert row["return_amount"] == 20.0
    assert led.returned == 20.0
    assert model.hits == 1

    # Subsequent identical read cannot double-resolve the already resolved shot
    assert led.on_confirmed_read(Read(True, 140.0, "payout"), 120.0, model=model)[0] is False
