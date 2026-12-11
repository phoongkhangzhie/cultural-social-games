#!/usr/bin/env python3
"""Per-model Romano parochialism parse-failure rate (spec §4/§5.7 -- "re-verify per-model
non-ok/refusal rates on CLEAN records; do not carry the constant `parse_note` string as
fact"). One streaming pass over `game=='parochialism'` records, `outcome != 'ok'` fraction.
"""
from __future__ import annotations

import gzip
import json
import os
from scoring.paths import SWEEP_DIR, METRICS_DIR, metric  # noqa: E402


def compute_parsefail_rate(records_path: str) -> dict:
    opener = gzip.open if records_path.endswith(".gz") else open
    n = n_fail = 0
    with opener(records_path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("game") != "parochialism":
                continue
            n += 1
            if r.get("outcome") != "ok":
                n_fail += 1
    rate = (n_fail / n) if n else float("nan")
    return {"n": n, "n_fail": n_fail, "parsefail_rate": rate}


def main() -> None:
    import argparse
    import csv
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default=str(SWEEP_DIR))
    ap.add_argument("--out", default=metric("phaseD-romano-parsefail.csv"))
    args = ap.parse_args()

    models = sorted(d for d in os.listdir(args.runs_dir)
                    if os.path.isdir(os.path.join(args.runs_dir, d)))
    rows = []
    for model in models:
        rp = os.path.join(args.runs_dir, model, "seed_0", "records.jsonl.gz")
        if not os.path.exists(rp):
            continue
        res = compute_parsefail_rate(rp)
        print(f"{model:30s} parsefail_rate={res['parsefail_rate']:.4%}  "
              f"(n_fail={res['n_fail']}/{res['n']})")
        rows.append({"model": model, **res})

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "n", "n_fail", "parsefail_rate"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
