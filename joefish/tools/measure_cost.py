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
from fields import HudReader
from tremor import Tremor


async def run(slug, samples):
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    prof_path = ROOT / "profiles" / f"{slug}.yaml"
    with open(prof_path, encoding="utf-8") as f:
        prof = yaml.safe_load(f)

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
        values = {k: (float(v["value"]), int(v["shots_est"])) for k, v in prof["values"].items()}
        hud = HudReader(prof, values, ladder=budget.ladder_values())
        costs = await costcal.measure(
            adapter, ctl, hud, tuple(prof["cannon_anchor"]), samples=samples
        )
        if costs:
            prof["cost_per_level"] = costs
            prof["cost_provenance"] = "measured"
            with open(prof_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(prof, f, sort_keys=False)
        print("Measured cost_per_level:", costs)
        return costs
    finally:
        await adapter.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--slug", default="golden_toad")
    p.add_argument("--samples", type=int, default=4)
    args = p.parse_args()
    asyncio.run(run(args.slug, args.samples))
