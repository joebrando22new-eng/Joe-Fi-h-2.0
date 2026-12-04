"""Issue 20 tests: dead path removal, Verifier costcal, panel registry wiring, and table fidelity."""
import asyncio
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from adapters.base import Adapter, Frame
from controls import Controls
import costcal
import make_digits
import panel
from readverify import Verifier
from tremor import Tremor


def test_dead_files_and_symbols_absent():
    assert not (ROOT / "src" / "fields.py").exists()

    banned = ("hold_q", "contested(", "contest_tol", "FieldReader", "HudReader")
    scan_roots = [ROOT / "src", ROOT / "tools", ROOT / "installer"]
    for sroot in scan_roots:
        for p in sroot.rglob("*"):
            if p.suffix not in (".py", ".spec") or p.name == Path(__file__).name:
                continue
            txt = p.read_text(encoding="utf-8")
            for tok in banned:
                assert tok not in txt, f"Dead symbol {tok!r} still present in {p}"


def test_tables_match_docs_spec_verbatim():
    spec_tables = sorted((ROOT / "docs" / "spec" / "tables").glob("*.yaml"))
    live_tables = sorted((ROOT / "tables").glob("*.yaml"))
    assert [p.name for p in spec_tables] == [p.name for p in live_tables]
    for sp, lp in zip(spec_tables, live_tables):
        assert lp.read_bytes() == sp.read_bytes(), f"{lp.name} drifted from docs/spec/tables"


def test_panel_profiles_and_spec_include_registry_and_assets():
    client = TestClient(panel.app)
    plist = client.get("/api/profiles").json()
    slugs = {r["slug"]: r for r in plist}
    assert {"golden_toad", "monster_awaken", "kirin_storm"} <= set(slugs)
    assert slugs["golden_toad"]["status"] == "live"
    assert slugs["kirin_storm"]["status"] == "avoid"

    gt = client.get("/api/profile/golden_toad").json()
    assert gt["status"] == "live"
    assert gt["target_band"] == [20, 60]
    assert gt["stake_ladder"] == [0.10, 0.20, 0.50, 1.00]
    assert gt["ceiling_per_24h"] == 500
    assert gt["rect"] == [0, 115, 1366, 625]
    assert gt["cannon_anchor"] == [168, 575]
    assert gt["hud_fields"]["balance"] == [150, 555, 110, 30]

    spec_src = (ROOT / "installer" / "joefish_agent.spec").read_text(encoding="utf-8")
    for mod in ("ceiling", "config_valid", "contend", "duty", "exam", "fill", "prep", "readverify", "registry", "status_gate"):
        assert f'"{mod}"' in spec_src
    assert '"../tables"' in spec_src and '"../digits"' in spec_src


def test_costcal_with_real_verifier():
    rect = [150, 555, 110, 30]
    ladder = [1.0, 2.0, 5.0]

    class SegBalanceAdapter(Adapter):
        name = "fake"

        def __init__(self):
            self.bal = 500
            self.level = 1
            self.step = 0

        async def frame(self, after=0.0, timeout=0.25):
            await asyncio.sleep(0.005)
            self.step += 1
            img = np.zeros((625, 1366, 3), dtype=np.uint8)
            img[:, :] = (40, 25, 10)
            img[555:585, 150:260] = (18, 18, 18)
            for idx, ch in enumerate(f"{int(self.bal):03d}"):
                img[558:582, 156 + idx * 19 : 156 + idx * 19 + 14] = make_digits.render_glyph(ch)
            return Frame(img, float(self.step) * 0.05)

        async def move(self, x, y, held=False):
            pass

        async def press(self, x, y):
            self.bal -= int(ladder[self.level - 1])

        async def release(self, x, y):
            pass

        async def tap(self, key):
            if key == "+":
                self.level += 1
            elif key == "-":
                self.level = max(1, self.level - 1)

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    adapter = SegBalanceAdapter()
    ctl = Controls(adapter, cfg, Tremor(0.0, 0.0))
    verifier = Verifier(ladder, digits_dir=ROOT / "digits")

    costs = asyncio.run(
        costcal.measure(
            adapter,
            ctl,
            verifier,
            (168, 575),
            samples=2,
            levels=(1, 2),
            box=rect,
            anchor=500.0,
            ladder=ladder,
        )
    )
    assert costs == {1: 1.0, 2: 2.0}
