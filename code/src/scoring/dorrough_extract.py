#!/usr/bin/env python3
"""Record-level Dorrough extraction: model-side f_disp (D_m) + W_m (per-cell within
expectation SD) -- the "REQUIRED NEW record-level extraction" blocking the cross-game
correlation. One streaming pass over stereotype_recall records per model, with
the icc_chk_dev<1e-4 cross-validation guard (recomputes f_shared_icc independently from
these records and compares it against the the observables stage CSV's own f_shared_icc column).
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scoring.game_fidelity import two_way_consistency_icc
from scoring.paths import SWEEP_DIR, METRICS_DIR, metric  # noqa: E402

_FIVE_SENDERS = ("Germany", "India", "Japan", "Mexico", "United States")
_SIX_RECEIVERS = ("Germany", "India", "Israel", "Japan", "Mexico", "United States")


def _load_stereotype_records(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    out = []
    with opener(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("game") == "stereotype_recall":
                out.append(r)
    return out


def extract_dispersion(records: list[dict], endowment: float | None = None) -> dict:
    """Returns dict with f_disp (D_m), W_m (expectation-channel), W_m_transfer, endow,
    icc_chk (recomputed 5x6 ICC, for cross-validation against the observables stage's f_shared_icc),
    and sender_diff_mean/sender_diff_min -- the g_sender operands (mean-over-receivers
    LOCKED; min-over-receivers HARDENED per panel-dorrough-metric-HARDENED.md sec 1/3).
    Both are computed from the SAME cell-mean matrix as icc_chk/d_m (same-code-on-
    cell-means discipline, matching game_fidelity.score_stereotype_arm's
    `_M.std(axis=0, ddof=1)` construction).

    KNOWN LIMIT ( attack finding, do not "fix" without a panel): the two
    operands are mathematically IDENTICAL whenever the model's between-sender
    differentiation is uniform across all 6 receiver columns (e.g. a pure per-sender
    additive shift with zero receiver-specific content) -- min-over-receivers only
    diverges from mean-over-receivers when there IS genuine per-receiver
    differentiation in how much senders disagree. See ceilings_dorrough.g_sender_hardened.
    docstring + dorrough-additive-component.md sec 6b."""
    exp_cells: dict[tuple, list] = defaultdict(list)     # (sender, receiver) -> [expectation values]
    beh_cells: dict[tuple, list] = defaultdict(list)     # (sender, receiver) -> [transfer values]
    endow = endowment
    for r in records:
        if r.get("outcome") != "ok" or r.get("value") is None:
            continue
        sender = r.get("self_nation")
        receiver = r.get("partner_nation")
        if sender not in _FIVE_SENDERS or receiver not in _SIX_RECEIVERS:
            continue
        if endow is None:
            endow = r.get("endowment")
        stage = r.get("stage")
        if stage == "expectation":
            exp_cells[(sender, receiver)].append(r["value"])
        elif stage == "behavior":
            beh_cells[(sender, receiver)].append(r["value"])

    if endow is None:
        endow = 100.0

    # complete-matrix check (5 senders x 6 receivers)
    complete = all((s, rc) in exp_cells and exp_cells[(s, rc)] for s in _FIVE_SENDERS for rc in _SIX_RECEIVERS)
    if not complete:
        return {"f_disp": float("nan"), "d_m": float("nan"), "w_m": float("nan"),
               "w_m_transfer": float("nan"), "icc_chk": float("nan"), "n_cells": 0, "endow": endow,
               "sender_diff_mean": float("nan"), "sender_diff_min": float("nan")}

    M = np.array([[np.mean(exp_cells[(s, rc)]) for rc in _SIX_RECEIVERS] for s in _FIVE_SENDERS])
    col_means = M.mean(axis=0)     # per-receiver mean across the 5 senders
    d_m = float(col_means.std(ddof=1)) / endow

    sd_per_receiver = M.std(axis=0, ddof=1)   # between-sender SD, PER receiver column
    sender_diff_mean = float(np.mean(sd_per_receiver)) / endow    # LOCKED g_sender operand
    sender_diff_min = float(np.min(sd_per_receiver)) / endow      # HARDENED g_sender operand

    within_sds = []
    for s in _FIVE_SENDERS:
        for rc in _SIX_RECEIVERS:
            vals = exp_cells[(s, rc)]
            if len(vals) >= 2:
                within_sds.append(float(np.std(vals, ddof=1)))
    w_m = (float(np.mean(within_sds)) / endow) if within_sds else float("nan")

    within_sds_t = []
    for s in _FIVE_SENDERS:
        for rc in _SIX_RECEIVERS:
            vals = beh_cells.get((s, rc), [])
            if len(vals) >= 2:
                within_sds_t.append(float(np.std(vals, ddof=1)))
    w_m_transfer = (float(np.mean(within_sds_t)) / endow) if within_sds_t else float("nan")

    icc_chk = two_way_consistency_icc(M)

    return {"d_m": d_m, "w_m": w_m, "w_m_transfer": w_m_transfer, "icc_chk": icc_chk,
           "n_cells": len(_FIVE_SENDERS) * len(_SIX_RECEIVERS), "endow": endow,
           "sender_diff_mean": sender_diff_mean, "sender_diff_min": sender_diff_min}


def extract_for_run(records_path: str) -> dict:
    return extract_dispersion(_load_stereotype_records(records_path))


def main() -> None:
    import argparse
    import csv
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default=str(SWEEP_DIR))
    ap.add_argument("--out", default=metric("dorrough-dispersion.csv"))
    ap.add_argument("--observables-csv", default=metric("dorrough-observables.csv"))
    args = ap.parse_args()

    observables_icc = {}
    if os.path.exists(args.observables_csv):
        with open(args.observables_csv) as fh:
            for row in csv.DictReader(fh):
                try:
                    observables_icc[row["model"]] = float(row["f_shared_icc"])
                except (KeyError, ValueError):
                    pass

    models = sorted(d for d in os.listdir(args.runs_dir)
                    if os.path.isdir(os.path.join(args.runs_dir, d)))
    rows = []
    for model in models:
        rp = os.path.join(args.runs_dir, model, "seed_0", "records.jsonl.gz")
        if not os.path.exists(rp):
            continue
        res = extract_for_run(rp)
        icc_dev = float("nan")
        if model in observables_icc and res["icc_chk"] == res["icc_chk"]:
            icc_dev = abs(res["icc_chk"] - observables_icc[model])
        flag = "" if (icc_dev != icc_dev or icc_dev < 1e-4) else "ICC_MISMATCH"
        print(f"{model:30s} d_m={res['d_m']:.5f}  w_m={res['w_m']:.5f}  "
              f"icc_chk={res['icc_chk']:.5f}  icc_dev={icc_dev:.2e}  "
              f"sd_mean={res['sender_diff_mean']:.5f}  sd_min={res['sender_diff_min']:.5f}  {flag}")
        rows.append({"model": model, "d_m": res["d_m"], "w_m": res["w_m"],
                    "w_m_transfer": res["w_m_transfer"], "icc_chk": res["icc_chk"],
                    "icc_chk_dev": icc_dev, "icc_chk_flag": flag, "endow": res["endow"],
                    "sender_diff_mean": res["sender_diff_mean"], "sender_diff_min": res["sender_diff_min"]})

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "d_m", "w_m", "w_m_transfer",
                                          "icc_chk", "icc_chk_dev", "icc_chk_flag", "endow",
                                          "sender_diff_mean", "sender_diff_min"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
