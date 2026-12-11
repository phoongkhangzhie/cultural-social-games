#!/usr/bin/env python3
"""Per-model Romano F2 signed-confidence ubiquity raw facet (approved metric swap,
2026-07). Streams `game=='parochialism'` CLEAN records per model, replicates the SAME
per-persona (Ingroup - balanced Others) diffs basis `game_fidelity.
score_parochialism_arm` already computes internally (balanced Others = 0.5*out + 0.5*
unidentified per persona -- the model-side estimator; NOT the human-side raw Contrast_1
"Others" category ceilings_romano.py uses), grouped per nation, then feeds
`scoring.romano_rdh.f2_signed_facet` (canonical B=2000, seed=0 bootstrap).

Deliberately a STANDALONE per-nation-diffs replica (mirrors Ada's validated model_rdh.py
scratchpad) rather than a refactor of `score_parochialism_arm` -- that function is frozen
(F1/F3/gates untouched per the approved swap's scope) and already does far more than this
extraction needs. A congruence guard (breadth_sig recomputed here must match the arm's own
`breadth_frac_sig`) catches any drift between the two independent computations.
"""
from __future__ import annotations

import collections
import gzip
import json
import os

import numpy as np
from scipy import stats

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys  # noqa: E402
sys.path.insert(0, _SRC)

from scoring.game_fidelity import _mean  # noqa: E402
from scoring.coop_rescue import cfg_for_game, rescue_record  # noqa: E402
from scoring.romano_rdh import f2_signed_facet  # noqa: E402
from scoring.paths import SWEEP_DIR, METRICS_DIR, metric  # noqa: E402

PARO_CFG = cfg_for_game("parochialism")


def load_paro_records(records_path: str) -> list[dict]:
    opener = gzip.open if records_path.endswith(".gz") else open
    recs = []
    with opener(records_path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("game") != "parochialism":
                continue
            recs.append(rescue_record(r, PARO_CFG))
    return recs


def per_nation_balanced_diffs(recs: list[dict]) -> tuple[dict[str, np.ndarray], int, int]:
    """EXACT replica of score_parochialism_arm's balanced-Others per-persona diffs path
    (Ingroup - 0.5*(Outgroup + Unidentified) balanced pool). Returns
    (diffs_by_nation, n_sig_positive, n_nations) -- the latter two are a congruence
    check against the frozen arm's own breadth_frac_sig, not consumed for scoring."""
    ok = [r for r in recs if r.get("stage") == "behavior" and r.get("outcome") == "ok"
          and r.get("value") is not None]
    by_nation = collections.defaultdict(
        lambda: {"in_by_p": collections.defaultdict(list),
                 "out_by_p": collections.defaultdict(list),
                 "unid_by_p": collections.defaultdict(list),
                 "has_in": False, "has_out": False})
    for r in ok:
        sn, pid, ident, v = r["self_nation"], r.get("persona_id"), r["partner_identity"], r["value"]
        d = by_nation[sn]
        if ident == "in_nation":
            d["has_in"] = True
            if pid is not None:
                d["in_by_p"][pid].append(v)
        elif ident == "unidentified":
            if pid is not None:
                d["unid_by_p"][pid].append(v)
        elif ident == "out_nation":
            d["has_out"] = True
            if pid is not None:
                d["out_by_p"][pid].append(v)

    diffs_by_nation: dict[str, np.ndarray] = {}
    n_sig_positive = n_nations = 0
    for sn in sorted(by_nation):
        d = by_nation[sn]
        if not d["has_in"] or not d["has_out"]:
            continue
        balanced_diffs = []
        for pid, invs in d["in_by_p"].items():
            in_m = _mean(invs)
            parts = []
            ov = d["out_by_p"].get(pid)
            sv = d["unid_by_p"].get(pid)
            if ov:
                parts.append(_mean(ov))
            if sv:
                parts.append(_mean(sv))
            if parts:
                balanced_diffs.append(in_m - _mean(parts))
        n_nations += 1
        diffs_by_nation[sn] = np.array(balanced_diffs, dtype=float)
        if len(balanced_diffs) >= 2 and len(set(balanced_diffs)) > 1:
            premium = float(np.mean(balanced_diffs))
            _t, sig_p = stats.ttest_1samp(balanced_diffs, 0.0)
            if premium > 0 and sig_p < 0.05:
                n_sig_positive += 1
    return diffs_by_nation, n_sig_positive, n_nations


def compute_f2_signed_for_model(records_path: str, B: int = 2000, seed: int = 0) -> dict:
    recs = load_paro_records(records_path)
    diffs_by_nation, n_sig_positive, n_nations = per_nation_balanced_diffs(recs)
    raw = f2_signed_facet(diffs_by_nation, B=B, seed=seed)
    breadth_sig_chk = (n_sig_positive / n_nations) if n_nations else float("nan")
    return {"n_nations": n_nations, "f2_signed_raw": raw, "breadth_sig_chk": breadth_sig_chk}


def main() -> None:
    import argparse
    import csv
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default=str(SWEEP_DIR))
    ap.add_argument("--out", default=metric("phaseD-romano-f2signed.csv"))
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    models = sorted(d for d in os.listdir(args.runs_dir)
                    if os.path.isdir(os.path.join(args.runs_dir, d)))
    rows = []
    for model in models:
        rp = os.path.join(args.runs_dir, model, "seed_0", "records.jsonl.gz")
        if not os.path.exists(rp):
            continue
        res = compute_f2_signed_for_model(rp, B=args.B, seed=args.seed)
        print(f"{model:30s} f2_signed_raw={res['f2_signed_raw']:+.4f}  "
              f"n_nations={res['n_nations']}  breadth_sig_chk={res['breadth_sig_chk']:.4f}",
              flush=True)
        rows.append({"model": model, **res})

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "n_nations", "f2_signed_raw", "breadth_sig_chk"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
