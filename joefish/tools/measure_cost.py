"""CLI helper to measure real credit cost per wager level and write it to the profile."""
import argparse
import asyncio
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adapters import make
from budget import Budget
from controls import Controls
import costcal
from readverify import Verifier
import registry
from tremor import Tremor


async def run(slug, samples, anchor):
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tables = registry.load(ROOT / "tables")
    if slug not in tables:
        raise ValueError(f"unknown profile {slug}")
    prof_path = ROOT / "profiles" / f"{slug}.yaml"
    with open(prof_path, encoding="utf-8") as f:
        geom = yaml.safe_load(f) or {}
    prof = {**geom, **tables[slug]}

    adapter = make(prof.get("adapter", cfg["adapter"]))
    spec = {
        "url": cfg["url"],
        "profile_dir": cfg.get("profile_dir", "./chrome-profile"),
        "viewport": cfg.get("viewport", [1366, 768]),
        "rect": prof["rect"],
    }
    await adapter.open(spec)
    try:
        tremor = Tremor(cfg["tremor"]["sigma_px"], cfg["tremor"]["saccade_p"])
        ctl = Controls(adapter, cfg, tremor)
        budget = Budget(cfg, cfg["start_balance"], prof)
        verifier = Verifier(budget.ladder, digits_dir=ROOT / "digits")
        bal_box = (prof.get("hud_fields") or {}).get("balance")
        costs = await costcal.measure(
            adapter,
            ctl,
            verifier,
            tuple(prof["cannon_anchor"]),
            samples=samples,
            box=bal_box,
            anchor=anchor,
            ladder=budget.ladder,
        )
        if costs:
            geom["cost_per_level"] = costs
            geom["cost_provenance"] = "measured"
            with open(prof_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(geom, f, sort_keys=False)
        print("Measured cost_per_level:", costs)
        return costs
    finally:
        await adapter.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--slug", default="golden_toad")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--anchor", type=float, required=True)
    args = p.parse_args()
    asyncio.run(run(args.slug, args.samples, args.anchor))
