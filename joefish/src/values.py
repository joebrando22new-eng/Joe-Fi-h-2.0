"""Fallback fish value resolution with explicit provenance metadata."""
import difflib
from pathlib import Path
import yaml
from paths import bundle_dir

BASE_DIR = bundle_dir()
DIR = BASE_DIR / "values"


def _load(n):
    p = DIR / f"{n}.yaml"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(profile):
    if profile.get("values_file"):
        lib = _load(profile["values_file"])
        if lib:
            return lib["rows"], {**lib["meta"], "resolved_from": profile["values_file"]}
    if profile.get("title"):
        for p in sorted(DIR.glob("*.yaml")):
            with open(p, encoding="utf-8") as f:
                lib = yaml.safe_load(f)
            if lib.get("meta", {}).get("title", "").lower() == profile["title"].lower():
                return lib["rows"], {**lib["meta"], "resolved_from": p.stem}
    arch = _load(f"_archetype_{profile.get('archetype', 'classic')}") or _load("_generic")
    return arch["rows"], {**arch["meta"], "resolved_from": "archetype"}


def for_cluster(name, rows, height_feat):
    best, score = None, 0.0
    for r in rows:
        for cand in [r["name"], *r.get("aliases", [])]:
            s = difflib.SequenceMatcher(None, name.lower(), cand.lower()).ratio()
            if s > score:
                best, score = r, s
    if best and score >= 0.55:
        return best, round(score, 2), False
    tier = min(7, max(1, int(round(height_feat * 22))))
    return next((r for r in rows if r.get("tier") == tier), rows[0]), 0.3, True


def build(profile, clusters):
    rows, meta = resolve(profile)
    out = {}
    for c in clusters:
        row, conf, is_tier_guess = for_cluster(c["name"], rows, c["centroid"][4])
        prov = "inferred" if is_tier_guess else meta.get("confidence", "inferred")
        out[c["name"]] = {
            "value": row["value"],
            "shots_est": row["shots_est"],
            "confidence": conf,
            "provenance": prov,
            "from": meta["resolved_from"],
            "source": meta.get("source", ""),
        }
    return out, meta
