"""Issue 17 tests: table status gates (live / shadow / unprofiled / avoid) and moving_pill -> avoid."""
import asyncio
from pathlib import Path
import time
import numpy as np
import pytest
import yaml

from adapters.base import Adapter, Frame
from engine import Engine
from exam import Exam
import registry
from status_gate import check_status

ROOT = Path(__file__).resolve().parent.parent


def test_arming_avoid_table_refuses_with_status_avoid(tmp_path):
    eng = Engine(base_dir=ROOT)
    tables = registry.load(ROOT / "tables")
    assert tables["kirin_storm"]["status"] == "avoid"

    ex = Exam()
    ok, reason = ex.set_anchor(100.0, 0.10, profile=tables["kirin_storm"])
    assert ok is False and reason == "status avoid"

    with pytest.raises(ValueError) as exc:
        eng.start(dry_run=False, adapter="browser", spec={"url": "https://dragonfury.club"}, slug="kirin_storm")
    assert "status avoid" in str(exc.value)


def test_moving_pill_hud_forces_avoid_on_load(tmp_path):
    tdir = tmp_path / "tables"
    tdir.mkdir()
    (tdir / "_base.yaml").write_text(
        (ROOT / "tables" / "_base.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    prof = yaml.safe_load((ROOT / "tables" / "golden_toad.yaml").read_text(encoding="utf-8"))
    prof["hud_type"] = "moving_pill"
    prof["status"] = "live"  # even if YAML claims live, moving_pill overrides to avoid
    (tdir / "golden_toad.yaml").write_text(yaml.safe_dump(prof, sort_keys=False), encoding="utf-8")

    tables = registry.load(tdir)
    assert tables["golden_toad"]["status"] == "avoid"


def test_shadow_runs_without_budget_and_unprofiled_requires_flag(tmp_path):
    class QuietAdapter(Adapter):
        async def open(self, spec):
            pass

        async def frame(self, after=0.0, timeout=0.25):
            await asyncio.sleep(0.01)
            return Frame(np.zeros((625, 1366, 3), np.uint8), time.monotonic())

        async def close(self):
            pass

    tdir = tmp_path / "tables"
    tdir.mkdir()
    (tdir / "_base.yaml").write_text(
        (ROOT / "tables" / "_base.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tdir / "monster_awaken.yaml").write_text(
        (ROOT / "tables" / "monster_awaken.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    unp = yaml.safe_load((ROOT / "tables" / "golden_toad.yaml").read_text(encoding="utf-8"))
    unp["id"] = "mystery_table"
    unp["status"] = "unprofiled"
    (tdir / "mystery_table.yaml").write_text(yaml.safe_dump(unp, sort_keys=False), encoding="utf-8")

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["start_balance"] = 0  # shadow must run without budget!
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # shadow refuses live arming, runs cleanly in shadow mode with 0 balance
    eng = Engine(base_dir=tmp_path, adapter_factory=lambda _: QuietAdapter())
    with pytest.raises(ValueError) as exc:
        eng.start(dry_run=False, adapter="browser", spec={}, slug="monster_awaken")
    assert "status shadow" in str(exc.value)

    eng.start(dry_run=True, adapter="browser", spec={}, slug="monster_awaken")
    time.sleep(0.15)
    assert eng.running() is True and eng.dry is True
    eng.stop()
    eng.thread.join(timeout=5)

    # unprofiled refuses without flag, allows observation with flag, refuses arming
    with pytest.raises(ValueError) as exc_u:
        eng.start(dry_run=True, adapter="browser", spec={}, slug="mystery_table", allow_unprofiled=False)
    assert "status unprofiled" in str(exc_u.value)

    eng.start(dry_run=True, adapter="browser", spec={}, slug="mystery_table", allow_unprofiled=True)
    time.sleep(0.15)
    assert eng.running() is True and eng.dry is True
    eng.stop()
    eng.thread.join(timeout=5)

    assert check_status({"status": "live"}, arm=True) == (True, "ok")
