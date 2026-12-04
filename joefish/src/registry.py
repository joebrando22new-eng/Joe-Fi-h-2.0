"""Per-table registry loader with fail-closed validation against tables/_base.yaml."""
from pathlib import Path
import yaml
from paths import bundle_dir

STATUS = ("live", "shadow", "unprofiled", "avoid")


def _merge(base, over):
    for k, v in over.items():
        if k == "hsv" and isinstance(v, dict):
            base.setdefault("hsv", {}).update(v)
        else:
            base[k] = v
    return base


def _resolve_dir(dir_):
    if dir_ is not None:
        return Path(dir_)
    local = Path("./tables")
    return local if local.exists() else (bundle_dir() / "tables")


def load(dir_=None):
    root = _resolve_dir(dir_)
    base_path = root / "_base.yaml"
    if not base_path.exists():
        raise ValueError(f"missing base table: {base_path}")
    with open(base_path, encoding="utf-8") as f:
        base = yaml.safe_load(f) or {}
    out = {}
    for p in sorted(root.glob("*.yaml")):
        if p.name.startswith("_"):
            continue
        with open(p, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        seed = {
            k: ({hk: list(hv) for hk, hv in v.items()} if isinstance(v, dict) else v)
            for k, v in base.items()
        }
        prof = _merge(seed, raw)
        errs = validate(prof)
        if errs:
            raise ValueError(f"{p.name}: {'; '.join(errs)}")
        out[prof["id"]] = prof
    if not out:
        raise ValueError(f"no table profiles loaded from {root}")
    return out


def validate(p):
    e = []
    if not p.get("id"):
        e.append("id missing")
    band = p.get("target_band") or [0, 0]
    lo, hi = (band[0], band[1]) if len(band) == 2 else (0, 0)
    if lo >= hi:
        e.append(f"target_band {lo}..{hi}")
    if not p.get("stake_ladder"):
        e.append("empty stake_ladder")
    if any(s <= 0 for s in p.get("stake_ladder", [])):
        e.append("non-positive stake")
    if not any(lo <= v <= hi for v in p.get("classes", {}).values()):
        e.append("no class in band")
    if p.get("session_reset_at") and p["session_reset_at"] < p.get("ceiling_per_24h", 0):
        e.append("reset below ceiling")
    if p.get("plate") != "entries":
        e.append(f"plate {p.get('plate')}")
    if p.get("status") not in STATUS:
        e.append(f"status {p.get('status')}")
    for k, v in (p.get("hsv") or {}).items():
        for triple in v:
            if not 0 <= triple[0] <= 179:
                e.append(f"hsv {k} hue {triple[0]}")
    if "gold" not in p.get("hsv", {}):
        e.append("no gold range")
    if not ({"red", "crimson"} & set(p.get("hsv", {}))):
        e.append("no red range")
    return e
