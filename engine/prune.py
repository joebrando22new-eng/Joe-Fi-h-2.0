import json
import os
import sys
from collections import defaultdict


def _write_atomic(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    log = argv[0] if len(argv) > 0 else "pattern-log.jsonl"
    n_min = int(argv[1]) if len(argv) > 1 else 50
    out_path = log.replace(".jsonl", "-out.jsonl")
    if not os.path.exists(log):
        raise SystemExit("no pattern log %s - run a session first" % log)

    counts, vals = defaultdict(int), defaultdict(list)
    with open(log, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                name = json.loads(line)["name"]
                counts[name.split(":")[0]] += 1
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    o = json.loads(line)
                    # Judge chip change over the horizon, not absolute bankroll.
                    vals[o["name"].split(":")[0]].append(o.get("delta", o.get("chips", 0)))

    report, disabled = [], []
    for name, n in counts.items():
        v = vals.get(name, [])
        if len(v) < n_min:
            continue
        m = sum(v) / len(v)
        report.append({"name": name, "n": len(v), "mean": round(m, 1)})
        if m < 0:
            disabled.append(name)

    _write_atomic("disabled.json", {"disabled": disabled, "report": report})
    for r in sorted(report, key=lambda r: r["mean"]):
        print("%9.1f n=%-5d %s" % (r["mean"], r["n"], r["name"]))
    print("\n%d disabled" % len(disabled))


if __name__ == "__main__":
    main()
