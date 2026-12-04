"""Issue 16 tests: HSV _base.yaml merge, per-profile override, and hue 0..179 validation."""
from pathlib import Path
import pytest
import yaml

import registry

ROOT = Path(__file__).resolve().parent.parent


def _setup_tables(tmp_path, override_dict):
    tdir = tmp_path / "tables"
    tdir.mkdir()
    (tdir / "_base.yaml").write_text(
        (ROOT / "tables" / "_base.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    prof = yaml.safe_load((ROOT / "tables" / "golden_toad.yaml").read_text(encoding="utf-8"))
    prof.update(override_dict)
    (tdir / "golden_toad.yaml").write_text(yaml.safe_dump(prof, sort_keys=False), encoding="utf-8")
    return tdir


def test_hue_180_aborts_registry_load(tmp_path):
    tdir = _setup_tables(
        tmp_path,
        {"hsv": {"gold": [[15, 120, 130], [180, 255, 255]]}},
    )
    with pytest.raises(ValueError) as exc:
        registry.load(tdir)
    assert "hue 180" in str(exc.value)


def test_missing_red_and_crimson_aborts_registry_load(tmp_path):
    tdir = _setup_tables(
        tmp_path,
        {"hsv": {"red": None, "crimson": None}},
    )
    with pytest.raises(ValueError) as exc:
        registry.load(tdir)
    assert "no red range" in str(exc.value)


def test_hsv_override_merges_with_base_preserving_red_and_crimson(tmp_path):
    tdir = _setup_tables(
        tmp_path,
        {"hsv": {"gold": [[18, 130, 140], [32, 255, 255]]}},
    )
    tables = registry.load(tdir)
    hsv = tables["golden_toad"]["hsv"]
    assert hsv["gold"] == [[18, 130, 140], [32, 255, 255]]
    assert hsv["red"] == [[0, 130, 110], [10, 255, 255]]
    assert hsv["crimson"] == [[170, 120, 110], [179, 255, 255]]
