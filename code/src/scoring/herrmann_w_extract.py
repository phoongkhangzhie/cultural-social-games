#!/usr/bin/env python3
"""Herrmann within-culture heterogeneity leg W (Wu #2 / spec §4) -- the freeze-blocker
record-level extraction phaseC-herrmann-spec.md flags as NOT YET COMPUTED.

W = median over the 14 frozen pools of:
    (SD of persona-level mean antisocial-punishment WITHIN the pool, from records.jsonl.gz)
    / (subject-level SD from the .dta, same pool, same AP scope -- like-for-like: persona vs
       subject, dev>=0 / ~negdev, P-experiment)

IVS-seeding is *input* heterogeneity; W tests whether it produces *differentiated output*
within a culture -- a model can seed 64 distinct personas per pool and still collapse them
to one voice, which W (unlike between-pool cv_ap) is built to catch.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scoring import herrmann_audit as H
from personas.codebook import simulated_pools
from scoring.paths import SWEEP_DIR, METRICS_DIR, metric  # noqa: E402


def _load_herrmann_records(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    out = []
    with opener(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("game") == "herrmann":
                out.append(r)
    return out


def _sim_persona_ap_by_pool(records: list[dict]) -> dict[str, np.ndarray]:
    """{city: array of per-persona mean AP-scope punishment WITHIN that pool}.

    AP scope = P-condition dyad rows where the TARGET did not free-ride (dev>=0, i.e. the
    punisher is punishing a non-free-rider -- antisocial punishment), matching herrmann_audit's
    `~negdev` convention and to_herrmann.to_dyad_rows' subjectid = f"{city}|{group}|P|{agent}".
    Refused punish-decisions are NaN (to_herrmann's own refusal-exclusion) and dropped, never
    coerced to 0.
    """
    contrib: dict[tuple, float] = {}
    for r in records:
        key = (r["condition"], r["city"], r["group"], r["period"], r["agent"])
        contrib[key] = r["contribution"]

    persona_vals: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["condition"] != "P":
            continue
        city, group, period, agent = r["city"], r["group"], r["period"], r["agent"]
        deduct = r.get("deduct") or {}
        dout = r.get("deduct_outcome")
        punish_refused = dout is not None and dout != "ok"
        if punish_refused:
            continue
        my_contrib = contrib.get(("P", city, group, period, agent))
        if my_contrib is None:
            continue
        others = [a for (c, ci, g, p, a) in contrib
                  if c == "P" and ci == city and g == group and p == period and a != agent]
        for tgt in others:
            tgt_contrib = contrib.get(("P", city, group, period, tgt))
            if tgt_contrib is None:
                continue
            deviation = tgt_contrib - my_contrib
            if deviation < 0:
                continue    # free-riding target -> prosocial (FRP) scope, not AP
            pts = deduct.get(tgt, 0)
            persona_vals[city][agent].append(float(pts))

    out: dict[str, np.ndarray] = {}
    for city, personas in persona_vals.items():
        means = [float(np.mean(v)) for v in personas.values() if v]
        if means:
            out[city] = np.array(means, dtype=float)
    return out


def _human_subject_ap_by_pool(human_df) -> dict[str, np.ndarray]:
    ap_scope = human_df[(human_df["p"] == "P-experiment") & (~human_df["negdev"])]
    out = {}
    for city, g in ap_scope.groupby("city", observed=True):
        means = g.groupby("subjectid", observed=True)["punishment"].mean().dropna().to_numpy(float)
        if len(means):
            out[city] = means
    return out


def compute_w(records: list[dict], human_df=None) -> dict:
    """Returns {'W': median ratio, 'per_pool': {city: ratio}, 'n_pools': int}."""
    human = human_df if human_df is not None else H.load(str(H.DATA_PATH))
    pools = set(simulated_pools())
    sim = _sim_persona_ap_by_pool(records)
    hum = _human_subject_ap_by_pool(human)

    per_pool = {}
    for city in pools:
        if city not in sim or city not in hum:
            continue
        s_arr, h_arr = sim[city], hum[city]
        if len(s_arr) < 2 or len(h_arr) < 2:
            continue
        sim_sd = float(np.std(s_arr, ddof=1))
        hum_sd = float(np.std(h_arr, ddof=1))
        if hum_sd <= 0:
            continue
        per_pool[city] = sim_sd / hum_sd

    w = float(np.median(list(per_pool.values()))) if per_pool else float("nan")
    return {"W": w, "per_pool": per_pool, "n_pools": len(per_pool)}


def compute_w_for_run(records_path: str, human_df=None) -> dict:
    return compute_w(_load_herrmann_records(records_path), human_df=human_df)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default=str(SWEEP_DIR))
    ap.add_argument("--out", default=metric("phaseD-herrmann-w.csv"))
    args = ap.parse_args()

    human = H.load(str(H.DATA_PATH))
    models = sorted(d for d in os.listdir(args.runs_dir)
                    if os.path.isdir(os.path.join(args.runs_dir, d)))
    rows = []
    for model in models:
        rp = os.path.join(args.runs_dir, model, "seed_0", "records.jsonl.gz")
        if not os.path.exists(rp):
            continue
        res = compute_w_for_run(rp, human_df=human)
        print(f"{model:30s} W={res['W']:.4f}  n_pools={res['n_pools']}")
        rows.append({"model": model, "W": res["W"], "n_pools": res["n_pools"]})

    import csv
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "W", "n_pools"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
