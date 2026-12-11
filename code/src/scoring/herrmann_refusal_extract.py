#!/usr/bin/env python3
"""Per-model Herrmann punish-decision refusal rate (`refusal_rate_p`, spec §1/§7/§10).

The refusal-EXCLUSION itself is already implemented at the dyad-construction layer
(`scoring/herrmann_rows.py`'s `punish_refused` -> NaN, never coerced to 0 -- confirmed by
reading the module this session). What was missing is the per-model REPORTED rate; this
extracts it directly from records (one streaming pass, `condition=="P"` agent-period rows),
matching `to_herrmann.py`'s own definition exactly: refused iff `deduct_outcome is not None
and deduct_outcome != "ok"` (a legacy run with no `deduct_outcome` field at all is NOT
counted as refused -- same convention as the production dyad builder).
"""
from __future__ import annotations

import gzip
import json
import os
from scoring.paths import SWEEP_DIR, METRICS_DIR, metric  # noqa: E402


def compute_refusal_rate_p(records_path: str) -> dict:
    opener = gzip.open if records_path.endswith(".gz") else open
    n_p = n_refused = 0
    with opener(records_path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("game") != "herrmann" or r.get("condition") != "P":
                continue
            n_p += 1
            dout = r.get("deduct_outcome")
            if dout is not None and dout != "ok":
                n_refused += 1
    rate = (n_refused / n_p) if n_p else float("nan")
    return {"n_p": n_p, "n_refused": n_refused, "refusal_rate_p": rate}


def main() -> None:
    import argparse
    import csv
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default=str(SWEEP_DIR))
    ap.add_argument("--out", default=metric("phaseD-herrmann-refusal.csv"))
    args = ap.parse_args()

    models = sorted(d for d in os.listdir(args.runs_dir)
                    if os.path.isdir(os.path.join(args.runs_dir, d)))
    rows = []
    for model in models:
        rp = os.path.join(args.runs_dir, model, "seed_0", "records.jsonl.gz")
        if not os.path.exists(rp):
            continue
        res = compute_refusal_rate_p(rp)
        print(f"{model:30s} refusal_rate_p={res['refusal_rate_p']:.4%}  "
              f"(n_refused={res['n_refused']}/{res['n_p']})")
        rows.append({"model": model, **res})

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "n_p", "n_refused", "refusal_rate_p"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
