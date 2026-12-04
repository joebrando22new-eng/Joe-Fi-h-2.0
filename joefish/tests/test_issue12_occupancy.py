"""Issue 12 tests: occupancy gate refuses when observer.others() + 1 < min_seats."""
import asyncio
import time
from pathlib import Path
import cv2
import numpy as np

from adapters.base import Adapter, Frame
from engine import Engine

ROOT = Path(__file__).resolve().parent.parent


def test_occupancy_gate_zero_shots_with_min_seats_5_and_2_cannons(tmp_path):
    presses = []
    releases = []

    class TwoCannonAdapter(Adapter):
        name = "fake"

        async def open(self, spec):
            self.step = 0

        async def frame(self, after=0.0, timeout=0.25):
            await asyncio.sleep(0.02)
            self.step += 1
            img = np.zeros((625, 1366, 3), dtype=np.uint8)
            img[:, :] = (40, 25, 10)
            x = 250 + (self.step * 18) % 700
            cv2.ellipse(img, (x + 40, 285), (40, 25), 0, 0, 360, (30, 200, 240), -1)
            cv2.rectangle(img, (x, 310), (x + 76, 314), (0, 220, 40), -1)
            # Only 1 foreign cannon flashes (+ our cannon = 2 cannons total < min_seats 5)
            if self.step % 2 == 0:
                cv2.circle(img, (148, 25), 4, (255, 255, 255), -1)
                cv2.circle(img, (x + 40, 285), 4, (255, 255, 255), -1)
            return Frame(img, time.monotonic())

        async def move(self, x, y, held=False):
            pass

        async def press(self, x, y):
            presses.append((x, y))

        async def release(self, x, y):
            releases.append((x, y))

        async def tap(self, key):
            pass

        async def close(self):
            pass

        def bounds(self):
            return (0, 115, 1366, 625)

    (tmp_path / "profiles").mkdir()
    (tmp_path / "profiles" / "golden_toad.yaml").write_text(
        (ROOT / "profiles" / "golden_toad.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "config.yaml").write_text(
        (ROOT / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )

    eng = Engine(base_dir=tmp_path, adapter_factory=lambda _: TwoCannonAdapter())
    eng.start(dry_run=False, adapter="browser", spec={"url": "https://dragonfury.club"}, slug="golden_toad")
    deadline = time.time() + 3.0
    while time.time() < deadline:
        if eng.observer and eng.observer.others() >= 1:
            time.sleep(0.25)
            break
        time.sleep(0.03)
    eng.stop()
    if eng.thread is not None:
        eng.thread.join(timeout=5)

    assert eng.status["shots"] == 0
    assert presses == []
    logs = []
    while not eng.events.empty():
        logs.append(eng.events.get_nowait())
    assert any("occupancy seats 2/5" in l for l in logs)
