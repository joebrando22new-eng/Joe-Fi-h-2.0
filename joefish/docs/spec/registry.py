import yaml
from pathlib import Path

STATUS = ("live", "shadow", "unprofiled", "avoid")

def _merge(base, over):
    for k, v in over.items():
        if k == "hsv" and isinstance(v, dict):
            base.setdefault("hsv", {}).update(v)
        else:
            base[k] = v
    return base

def load(dir_="./tables"):
    base = yaml.safe_load(open(Path(dir_) / "_base.yaml"))
    out = {}
    for p in Path(dir_).glob("*.yaml"):
        if p.name.startswith("_"):
            continue
        prof = _merge({k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()},
                      yaml.safe_load(open(p)))
        errs = validate(prof)
        if errs:
            raise ValueError(f"{p.name}: {'; '.join(errs)}")
        out[prof["id"]] = prof
    return out

def validate(p):
    e = []
    lo, hi = p.get("target_band", [0, 0])
    if lo >= hi:
        e.append(f"band {lo}..{hi}")
    if not p.get("stake_ladder"):
        e.append("empty ladder")
    if any(s <= 0 for s in p.get("stake_ladder", [])):
        e.append("non-positive stake")
    if not any(v >= lo for v in p.get("classes", {}).values()):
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
