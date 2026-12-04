"""Per-table registry loader with fail-closed validation against tables/_base.yaml."""
from pathlib import Path
import yaml
from paths import bundle_dir

STATUS = ("live", "shadow", "unprofiled", "avoid")


def _merge(base, over):
    for k, v in over.items():
        if k == "hsv":
            if v is None:
                base["hsv"] = {}
            elif isinstance(v, dict):
                merged_hsv = base.setdefault("hsv", {})
                for hk, hv in v.items():
                    if hv is None:
                        merged_hsv.pop(hk, None)
                    else:
                        merged_hsv[hk] = hv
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
            k: (
                {hk: [list(t) for t in hv] for hk, hv in v.items()}
                if k == "hsv" and isinstance(v, dict)
                else dict(v)
                if isinstance(v, dict)
                else v
            )
            for k, v in base.items()
        }
        prof = _merge(seed, raw)
        if prof.get("hud_type") == "moving_pill":
            prof["status"] = "avoid"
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
    hsv = p.get("hsv") or {}
    for k, v in hsv.items():
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            e.append(f"hsv {k} malformed")
            continue
        tlo, thi = v[0], v[1]
        for triple in (tlo, thi):
            if not 0 <= triple[0] <= 179:
                e.append(f"hsv {k} hue {triple[0]}")
            if not (0 <= triple[1] <= 255 and 0 <= triple[2] <= 255):
                e.append(f"hsv {k} sv out of bounds")
        if any(a > b for a, b in zip(tlo, thi)):
            e.append(f"hsv {k} inverted")
    if "gold" not in hsv:
        e.append("no gold range")
    if not ({"red", "crimson"} & set(hsv)):
        e.append("no red range")
    return e
