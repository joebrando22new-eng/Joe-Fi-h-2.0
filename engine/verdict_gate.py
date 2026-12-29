import json
import os

REQUIRED = {"NUMERIC", "ORACLE", "PROBE", "NONE"}


def load(path="platform-report.json", force=False):
    if not os.path.exists(path):
        raise SystemExit("no platform-report.json - run verify_platform.py first")
    with open(path, encoding="utf-8") as fh:
        r = json.load(fh)
    v = r.get("verdict")
    if v not in REQUIRED:
        raise SystemExit("unusable verdict %r" % v)
    if r.get("confidence", 0) < 0.67 and not force:
        raise SystemExit(
            "confidence %d%% < 67%% - rerun probes or pass --force"
            % int(r["confidence"] * 100)
        )
    return v, r
