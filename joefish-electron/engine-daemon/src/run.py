import argparse
import pathlib
import re

from engine.verdict_gate import load as load_verdict
from agent.tick import run

SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "site-packages", "build", "dist"}


def audit_click_path():
    out = []
    for p in pathlib.Path(".").rglob("*.py"):
        if any(part in SKIP_DIRS or part.startswith(".") for part in p.parts[:-1]):
            continue
        if p.parts[0] in {"engine", "agent"} or p.name == "run.py":
            continue
        if re.search(r"pyautogui\.click|\.click\(", p.read_text(errors="ignore")):
            out.append(str(p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--ticks", type=int, default=4000)
    ap.add_argument("--report", default="platform-report.json")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        from agent.detector_sim import SimDetector

        r = run(SimDetector(seed=7), "PROBE", ticks=800, dry_run=True)
        assert r["shots"] > 0, "engine never fired"
        live = run(SimDetector(seed=11), "NUMERIC", ticks=600, dry_run=False)
        assert live["end"] >= 0, "negative bankroll"
        print("selftest ok:", r, "live-sim:", live)
        return

    off = audit_click_path()
    if off:
        print("WARNING: click outside agent/:", *off, sep="\n  ")

    verdict, _ = load_verdict(a.report, force=a.force)
    if not a.sim:
        raise SystemExit("wire ScreenDetector before live use")

    from agent.detector_sim import SimDetector

    print("verdict=%s dry_run=%s" % (verdict, a.dry_run))
    print(run(SimDetector(seed=7), verdict, ticks=a.ticks, dry_run=a.dry_run))


if __name__ == "__main__":
    main()
