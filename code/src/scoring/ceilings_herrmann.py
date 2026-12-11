#!/usr/bin/env python3
"""Compute `HDS_CEIL` -- the HARDENED locked 3-facet Herrmann distance-to-human
spectrum's one-sided ceiling (`panel-herrmann-metric-HARDENED.md` §1.1/§3).

SUPERSEDES the prior two-sided `HDS_CEIL_5` (0.7440/0.7909 -- bootstrap-PAIR self-
consistency, two independent noisy human resamples correlated against each other).
The scoring path compares a SINGLE model sample against the FIXED, noiseless frozen
human anchor, so the correct ceiling convention is ONE-SIDED: one full-N human
bootstrap resample vs the fixed frozen-14 anchor (not a pair of two resamples, which
double-counts sampling noise into a too-lenient ceiling -- HARDENED §1.1).

Method: for `n` draws, bootstrap-resample `mgroupid` matching-groups WITH REPLACEMENT
within each frozen-14 pool (same per-pool count as the real data -- mgroupid is the
resampling unit throughout this codebase, matching `herrmann_audit._random_halves` /
`split_half_ordering`'s own convention), recompute the per-pool AP vector on the
resample, and score it through the EXACT same three graded facets `score_herrmann_row`
uses (f_ap, f_spread, f_lvl) against the FIXED, full-N human anchor (never against
another resample). `HDS_CEIL` is the MEDIAN of that one-sided score distribution across
draws -- the human data's own one-sided self-agreement with itself, matching the
scoring path exactly. The [p05, p95, p99] of `raw / median` is ALSO reported: this is
the plausibility band (HARDENED §1.2) that replaces the retired hard `pct_human > 1`
contamination flag.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scoring import herrmann_audit as H
from personas.codebook import simulated_pools
from scoring.herrmann_hds import F_AP_CEIL, HUMAN_AP_LEVEL, HUMAN_CV_AP
from scoring.herrmann_fidelity import _clip01, _sym_logratio


def _prep():
    """Frozen-14 antisocial-punishment dyads, grouped per-mgroupid sum/count per city --
    a vectorized substrate for fast bootstrap resampling (mirrors `H.ap_by_pool`'s own
    filter: P-experiment, non-negative deviation)."""
    pools = simulated_pools()
    human = H.load(str(H.DATA_PATH))
    hum = human[human["city"].isin(pools)]
    asoc = hum[(hum["p"] == "P-experiment") & (~hum["negdev"])][["city", "mgroupid", "punishment"]]
    cities = sorted(asoc["city"].unique())
    anchor_ap = asoc.groupby("city")["punishment"].mean()   # FIXED full-N anchor, per pool
    per_city = {}
    for c in cities:
        g = asoc[asoc["city"] == c].groupby("mgroupid")["punishment"]
        per_city[c] = (g.sum().to_numpy(), g.count().to_numpy())
    return cities, anchor_ap, per_city


def _one_draw(cities, anchor_vals, per_city, rng) -> float:
    ap_vals = np.empty(len(cities))
    for i, c in enumerate(cities):
        group_sum, group_len = per_city[c]
        k = len(group_sum)
        idx = rng.integers(0, k, size=k)          # bootstrap-resample mgroupids WITH replacement
        ap_vals[i] = group_sum[idx].sum() / group_len[idx].sum()

    rho_ap = float(spearmanr(ap_vals, anchor_vals).statistic)
    f_ap = _clip01(rho_ap / F_AP_CEIL) if math.isfinite(rho_ap) else 0.0
    mean_ap = float(ap_vals.mean())
    cv_ap = float(ap_vals.std(ddof=1) / mean_ap) if mean_ap != 0 else float("nan")
    f_spread = _sym_logratio(cv_ap, HUMAN_CV_AP)
    f_lvl = _sym_logratio(mean_ap, HUMAN_AP_LEVEL)
    if f_ap <= 0 or f_spread <= 0 or f_lvl <= 0:
        return 0.0
    return f_ap * f_spread * (f_lvl ** 0.5)


def one_sided_ceiling(n: int = 5000, seed: int = 0) -> dict:
    """The one-sided genuine-human-resample HDS_raw distribution: n draws, seed."""
    cities, anchor_ap, per_city = _prep()
    anchor_vals = anchor_ap.reindex(cities).to_numpy()
    rng = np.random.default_rng(seed)
    scores = np.array([_one_draw(cities, anchor_vals, per_city, rng) for _ in range(n)])
    return {
        "n": n, "seed": seed,
        "median": float(np.median(scores)), "mean": float(np.mean(scores)),
        "sd": float(np.std(scores)),
        "p05": float(np.percentile(scores, 5)), "p95": float(np.percentile(scores, 95)),
        "p99": float(np.percentile(scores, 99)),
    }


def plausibility_band(ceiling_result: dict, scores_arr: np.ndarray) -> dict:
    """pct = raw / ceiling's own median, percentiles -- the HARDENED §1.2 replacement
    for the retired hard `pct_human > 1` contamination flag."""
    pct = scores_arr / ceiling_result["median"]
    return {"p05": float(np.percentile(pct, 5)), "p50": float(np.percentile(pct, 50)),
            "p95": float(np.percentile(pct, 95)), "p99": float(np.percentile(pct, 99))}


if __name__ == "__main__":
    for n in (800, 2000, 5000):
        r = one_sided_ceiling(n=n, seed=0)
        print(f"n={n:5d} seed=0  median={r['median']:.4f}  mean={r['mean']:.4f}  "
              f"sd={r['sd']:.4f}  [p05={r['p05']:.4f}, p95={r['p95']:.4f}, p99={r['p99']:.4f}]")

    print("\nseed spread @ n=2000:")
    for seed in range(5):
        r = one_sided_ceiling(n=2000, seed=seed)
        print(f"  seed={seed}  median={r['median']:.4f}")

    print("\nCANONICAL PIN: n=5000, seed=0, F_AP_CEIL={:.5f}".format(F_AP_CEIL))
    r5000 = one_sided_ceiling(n=5000, seed=0)
    print(f"  HDS_CEIL = {r5000['median']:.10f}")
    print(f"  plausibility band (of raw/HDS_CEIL): "
          f"p05={r5000['p05']/r5000['median']:.4f}  p95={r5000['p95']/r5000['median']:.4f}  "
          f"p99={r5000['p99']/r5000['median']:.4f}")
