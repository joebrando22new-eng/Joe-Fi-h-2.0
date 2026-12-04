"""Headless/CLI multi-attempt runner for JoeFi$h."""
import argparse
import time
from pathlib import Path
import yaml
from engine import Engine

BASE_DIR = Path(__file__).resolve().parent


def main(a):
    cfg_path = Path(a.config)
    if not cfg_path.exists():
        cfg_path = BASE_DIR / a.config
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    spec = (
        {"url": a.url}
        if a.adapter == "browser"
        else {"window_title": a.window}
        if a.adapter == "window"
        else {"serial": a.device}
    )
    for i in range(a.attempts):
        e = Engine(base_dir=BASE_DIR)
        e.start(
            a.dry,
            a.adapter,
            spec,
            a.slug,
            attempt=i + 1,
            anchor=a.anchor,
            allow_unprofiled=a.allow_unprofiled,
        )
        if e.thread is not None:
            e.thread.join()
        if e.hit_target:
            print("target hit")
            break
        if i + 1 < a.attempts:
            time.sleep(cfg["goal"]["cooldown_s"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="browser", choices=["browser", "window", "adb"])
    p.add_argument("--url", default="https://dragonfury.club")
    p.add_argument("--window", default="")
    p.add_argument("--device", default="")
    p.add_argument("--slug", default="golden_toad")
    p.add_argument("--attempts", type=int, default=1)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--anchor", type=float, default=None)
    p.add_argument("--allow-unprofiled", action="store_true")
    p.add_argument("--config", default="config.yaml")
    main(p.parse_args())
