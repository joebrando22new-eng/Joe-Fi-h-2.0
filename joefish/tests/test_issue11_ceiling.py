"""Issue 11 tests: Ceiling 24h cap, slot limit, session reset, and panel exposure."""
from fastapi.testclient import TestClient

from ceiling import Ceiling
import panel


def test_three_slots_used_refuses_fourth():
    c = Ceiling(per_24h=150, slots=3)
    now = 1000.0
    for i in range(3):
        ok, reason = c.can_redeem(30.0, now + i)
        assert ok is True and reason == "ok"
        c.record(30.0, now + i)
    ok4, reason4 = c.can_redeem(30.0, now + 10)
    assert ok4 is False
    assert reason4 == "slots used"


def test_session_reset_refuses_at_cap():
    c = Ceiling(per_24h=500, slots=1, session_reset=500)
    assert c.can_redeem(499.0, 100.0) == (True, "ok")
    assert c.can_redeem(500.0, 100.0) == (False, "session reset")


def test_panel_can_redeem_endpoint_and_engine_ceiling():
    client = TestClient(panel.app)
    r_ok = client.get("/api/can_redeem?amount=100&slug=golden_toad").json()
    assert r_ok == {"ok": True, "reason": "ok"}

    r_cap = client.get("/api/can_redeem?amount=500&slug=golden_toad").json()
    assert r_cap == {"ok": False, "reason": "session reset"}

    import time

    now = time.time()
    panel.eng.ceiling = Ceiling(per_24h=150, slots=3)
    panel.eng.ceiling.record(50.0, now - 3)
    panel.eng.ceiling.record(50.0, now - 2)
    panel.eng.ceiling.record(50.0, now - 1)
    try:
        r_panel = client.get("/api/can_redeem?amount=10").json()
        assert r_panel == {"ok": False, "reason": "slots used"}
    finally:
        panel.eng.ceiling = None
