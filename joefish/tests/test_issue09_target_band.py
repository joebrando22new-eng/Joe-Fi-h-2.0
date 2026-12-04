"""Issue 9 tests: inclusive target_band filtering skips out-of-band classes."""
from pathlib import Path
import yaml

from aim import Aimer
from detect import Track
from habits import HabitBook
from learn import Model
from observe import Observer

ROOT = Path(__file__).resolve().parent.parent


def _make_aimer(tmp_path, band):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    values = {
        "small": (2.0, 1, "exact"),
        "mid": (20.0, 4, "exact"),
        "crimson": (60.0, 10, "exact"),
        "boss": (300.0, 22, "exact"),
    }
    model = Model(str(tmp_path / "m"))
    obs = Observer((168, 575), 1366, 625)
    book = HabitBook(str(tmp_path / "h.json"))
    return Aimer(cfg, values, model, obs, lambda: 1.0, (168, 575), 1366, 625, book, target_band=band), values


def test_boss_300_skipped_on_20_60_and_selected_on_20_300(tmp_path):
    boss = Track(1, "boss", (400, 200, 520, 300), last_seen=10.0)
    params = {"allow": ["small", "mid", "crimson", "boss"], "priority": {}}

    aimer_narrow, _ = _make_aimer(tmp_path, [20, 60])
    assert aimer_narrow.score(boss, params, 10.0) == 0.0
    pick, reason = aimer_narrow.select([boss], params, 10.0)
    assert pick is None
    assert "20..60" in reason

    aimer_wide, _ = _make_aimer(tmp_path, [20, 300])
    pick_w, reason_w = aimer_wide.select([boss], params, 10.0)
    assert pick_w is not None and pick_w[2] is boss and reason_w == "ok"


def test_target_band_is_inclusive_on_both_ends(tmp_path):
    aimer, _ = _make_aimer(tmp_path, [20, 60])
    params = {"allow": ["small", "mid", "crimson", "boss"], "priority": {}}
    t_lo = Track(1, "mid", (400, 200, 450, 240), last_seen=10.0)
    t_hi = Track(2, "crimson", (500, 200, 560, 250), last_seen=10.0)
    t_under = Track(3, "small", (300, 200, 330, 225), last_seen=10.0)

    assert aimer.in_band(t_lo) is True
    assert aimer.in_band(t_hi) is True
    assert aimer.in_band(t_under) is False
    assert aimer.choose([t_under], params, 10.0) is None
    assert aimer.choose([t_lo], params, 10.0) is not None
    assert aimer.choose([t_hi], params, 10.0) is not None
