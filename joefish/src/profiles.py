"""Game profile discovery, loading, and persistence."""
import hashlib
import re
from pathlib import Path
import yaml
from paths import data_dir

BASE_DIR = data_dir()
DIR = BASE_DIR / "profiles"
DIR.mkdir(exist_ok=True)


def signature(adapter, spec):
    if adapter == "browser":
        return re.sub(r"^www\.", "", re.sub(r"^https?://", "", spec["url"]).split("/")[0])
    if adapter == "adb":
        return f"adb:{spec['serial']}"
    return spec["window_title"].lower()


def slug(sig):
    return hashlib.sha1(sig.encode()).hexdigest()[:12]


def find(adapter, spec):
    sig = signature(adapter, spec)
    for p in DIR.glob("*.yaml"):
        with open(p, encoding="utf-8") as f:
            if (yaml.safe_load(f) or {}).get("signature") == sig:
                return p
    return None


def load(p):
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def save(prof):
    prof["slug"] = prof.get("slug") or slug(prof["signature"])
    path = DIR / f"{prof['slug']}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(prof, f, sort_keys=False)
    return path


def listing():
    out = []
    for p in sorted(DIR.glob("*.yaml")):
        with open(p, encoding="utf-8") as f:
            d = yaml.safe_load(f) or {}
        out.append(
            {
                "slug": d.get("slug") or p.stem,
                "signature": d.get("signature"),
                "adapter": d.get("adapter"),
                "classes": len(d.get("values", {})),
            }
        )
    return out
