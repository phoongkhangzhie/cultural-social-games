#!/usr/bin/env python3
"""Deliverable 3 of the null-defense: human-anchor bootstrap CIs. Bootstrap the HUMAN
participants (resample the independent unit WITHIN each grouping unit, preserving the
design) and recompute each distance-to-human anchor -> 95% CI. Recompute-only over the
raw human deposits; reuses the SHIPPED audit loaders + anchor estimators (never forks).

Resampling units (bootstrap WITH replacement, within grouping unit):
  Herrmann CV / mean AP -> mgroupid within city (14 frozen pools)
  Romano dz / breadth / love / derog -> id within Country (retained-40)
  Dorrough ICC / beta / D -> subject within givefrom (5 senders)

Output: phaseD-nulldefense-anchor-cis.csv  (anchor, game, point, [lo, hi]).
"""
from __future__ import annotations

import csv
import math
import os
import sys

import numpy as np
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
sys.path.insert(0, _SRC)

from scoring.paths import SWEEP_DIR, METRICS_DIR, metric  # noqa: E402

_MRD = str(METRICS_DIR)

from scoring import herrmann_audit as H                                     # noqa: E402
from personas.codebook import simulated_pools               # noqa: E402
from scoring import romano_audit as R                           # noqa: E402
from scoring.ceilings_romano import DROPPED_NATIONS    # noqa: E402
from scoring.romano_rdh import (                       # noqa: E402
    f2_signed_facet, F2_SIGNED_BOOTSTRAP_B, F2_SIGNED_BOOTSTRAP_SEED)
from scoring import dorrough_audit as D                    # noqa: E402
from scoring.game_fidelity import two_way_consistency_icc        # noqa: E402

FROZEN_POOLS = sorted(simulated_pools())
_FS = [n for n in D.DORROUGH6_ALPHA if n != "Israel"]
_SR = list(D.DORROUGH6_ALPHA)
_ENDOW = 100.0

# frozen anchor targets (for the point column / sanity)
TARGETS = {"herrmann_cv_ap": 0.906620, "herrmann_mean_ap": 0.289291,
           "romano_dz": 0.2237, "romano_breadth_b": 0.9775,
           "romano_love": 0.35930, "romano_derog": -0.14637,
           "dorrough_icc": 0.719338, "dorrough_beta": 0.785860, "dorrough_d": 0.047839}


def _pctl_ci(vals, alpha=0.05):
    # Percentile bootstrap CI via np.percentile (default 'linear' interpolation),
    # matching random_baseline.py / null_defense._ci for consistency across all
    # bootstrap CIs in the metric-redesign pipeline.
    v = [x for x in vals if x == x]
    if not v:
        return float("nan"), float("nan"), float("nan")
    arr = np.asarray(v, dtype=float)
    lo = np.percentile(arr, 100 * (alpha / 2))
    hi = np.percentile(arr, 100 * (1 - alpha / 2))
    med = np.percentile(arr, 50)
    return float(lo), float(hi), float(med)


# =============================================================================== #
# Herrmann: CV(AP), mean AP -- resample mgroupid within city
# =============================================================================== #
def _herrmann_units():
    human = H.load()
    hc = human[human["city"].isin(FROZEN_POOLS)]
    ap_rows = hc[(hc["p"] == "P-experiment") & (~hc["negdev"])]
    grp = ap_rows.groupby(["city", "mgroupid"])["punishment"]
    units = {}  # city -> list of (sum, n)
    for (city, _mg), s in grp:
        units.setdefault(city, []).append((float(s.sum(skipna=True)), int(s.notna().sum())))
    return units


def _herrmann_anchor(units, sel=None):
    city_means = []
    for city in FROZEN_POOLS:
        u = units.get(city)
        if not u:
            continue
        idxs = range(len(u)) if sel is None else sel[city]
        tot_s = sum(u[i][0] for i in idxs)
        tot_n = sum(u[i][1] for i in idxs)
        if tot_n > 0:
            city_means.append(tot_s / tot_n)
    arr = np.array(city_means, dtype=float)
    return float(arr.std(ddof=1) / arr.mean()), float(arr.mean())


def herrmann_anchor_cis(B=1000, seed=0):
    units = _herrmann_units()
    cv0, mean0 = _herrmann_anchor(units)
    rng = np.random.default_rng(seed)
    cvs, means = [], []
    for _ in range(B):
        sel = {c: list(rng.integers(0, len(u), size=len(u))) for c, u in units.items()}
        cv, mn = _herrmann_anchor(units, sel)
        cvs.append(cv); means.append(mn)
    return {"herrmann_cv_ap": (cv0, _pctl_ci(cvs)), "herrmann_mean_ap": (mean0, _pctl_ci(means))}


# =============================================================================== #
# Romano: dz, breadth, love, derog -- resample id within Country (retained-40)
# =============================================================================== #
def _romano_units():
    nat = R.load_nat_par(); supp = R.load_supp_fig1(); cmap = R.country_code_map(supp, nat)
    nat2 = nat.copy(); nat2["_c1"] = nat2["Contrast_1"].astype(str)

    def _cell(row):
        if row["_c1"] == "Ingroup":
            return "Ingroup"
        return "Outgroup" if row["Contrast_2"] == 1.0 else ("Stranger" if row["Contrast_2"] == 2.0 else None)

    nat2["_cell"] = nat2.apply(_cell, axis=1)
    piv_c1 = (nat2.groupby(["Country", "id", "_c1"])["Cooperation"].mean().reset_index()
              .pivot_table(index=["Country", "id"], columns="_c1", values="Cooperation"))
    piv_cell = (nat2.groupby(["Country", "id", "_cell"])["Cooperation"].mean().reset_index()
                .pivot_table(index=["Country", "id"], columns="_cell", values="Cooperation"))
    # per nation -> list of per-id dict
    units = {}
    for code in nat["Country"].unique():
        name = cmap.get(int(code))
        if name is None or name in DROPPED_NATIONS:
            continue
        rows = []
        for idx in [i for i in piv_c1.index if i[0] == code]:
            ing = piv_c1.loc[idx].get("Ingroup", float("nan"))
            oth = piv_c1.loc[idx].get("Others", float("nan"))
            cin = piv_cell.loc[idx].get("Ingroup", float("nan")) if idx in piv_cell.index else float("nan")
            cou = piv_cell.loc[idx].get("Outgroup", float("nan")) if idx in piv_cell.index else float("nan")
            cst = piv_cell.loc[idx].get("Stranger", float("nan")) if idx in piv_cell.index else float("nan")
            rows.append((ing, oth, cin, cou, cst))
        units[name] = rows
    return units


def _romano_anchors(units, sel=None):
    all_prem = []
    premia_by_nation = {}
    ins, outs, strs = [], [], []
    for name, rows in units.items():
        idxs = range(len(rows)) if sel is None else sel[name]
        prem = []
        cin_l, cou_l, cst_l = [], [], []
        for i in idxs:
            ing, oth, cin, cou, cst = rows[i]
            if math.isfinite(ing) and math.isfinite(oth):
                prem.append(ing - oth)
            if math.isfinite(cin):
                cin_l.append(cin)
            if math.isfinite(cou):
                cou_l.append(cou)
            if math.isfinite(cst):
                cst_l.append(cst)
        if prem:
            premia_by_nation[name] = np.array(prem, dtype=float)
            all_prem.extend(prem)
        if cin_l:
            ins.append(np.mean(cin_l))
        if cou_l:
            outs.append(np.mean(cou_l))
        if cst_l:
            strs.append(np.mean(cst_l))
    ap = np.array(all_prem, dtype=float)
    dz = float(ap.mean() / ap.std(ddof=1)) if len(ap) >= 2 and ap.std(ddof=1) > 0 else float("nan")
    breadth = f2_signed_facet(premia_by_nation, B=F2_SIGNED_BOOTSTRAP_B, seed=F2_SIGNED_BOOTSTRAP_SEED)
    love = float(np.nanmean(ins) - np.nanmean(strs))
    derog = float(np.nanmean(strs) - np.nanmean(outs))
    return dz, breadth, love, derog


def romano_anchor_cis(B=1000, seed=0):
    units = _romano_units()
    dz0, b0, l0, r0 = _romano_anchors(units)
    rng = np.random.default_rng(seed)
    dzs, bs, ls, rs = [], [], [], []
    for _ in range(B):
        sel = {name: list(rng.integers(0, len(rows), size=len(rows))) for name, rows in units.items()}
        dz, br, lo, de = _romano_anchors(units, sel)
        dzs.append(dz); bs.append(br); ls.append(lo); rs.append(de)
    return {"romano_dz": (dz0, _pctl_ci(dzs)), "romano_breadth_b": (b0, _pctl_ci(bs)),
            "romano_love": (l0, _pctl_ci(ls)), "romano_derog": (r0, _pctl_ci(rs))}


# =============================================================================== #
# Dorrough: ICC, beta, D -- resample subject within givefrom
# =============================================================================== #
def _dorrough_units():
    df = D.load()
    df = df[df["givefrom"].isin(_FS)]
    units = {s: [] for s in _FS}          # sender -> list of subject-frames (dict receiver->exp, list of (exp,transfer))
    for (sender, subj), sub in df.groupby(["givefrom", "subject"]):
        exp = {}
        pairs = []
        for _, row in sub.iterrows():
            rc = row["giveto"]
            if math.isfinite(row["expectation"]):
                exp[rc] = float(row["expectation"])
            if math.isfinite(row["expectation"]) and math.isfinite(row["transfer"]):
                pairs.append((float(row["expectation"]), float(row["transfer"])))
        units[sender].append((exp, pairs))
    return units


def _dorrough_anchors(units, sel=None):
    cell_sum = {(s, rc): 0.0 for s in _FS for rc in _SR}
    cell_n = {(s, rc): 0 for s in _FS for rc in _SR}
    exp_all, tr_all = [], []
    for s in _FS:
        subs = units[s]
        idxs = range(len(subs)) if sel is None else sel[s]
        for i in idxs:
            exp, pairs = subs[i]
            for rc, v in exp.items():
                if rc in _SR:
                    cell_sum[(s, rc)] += v; cell_n[(s, rc)] += 1
            for e, t in pairs:
                exp_all.append(e); tr_all.append(t)
    if any(cell_n[(s, rc)] == 0 for s in _FS for rc in _SR):
        return float("nan"), float("nan"), float("nan")
    M = np.array([[cell_sum[(s, rc)] / cell_n[(s, rc)] for rc in _SR] for s in _FS])
    icc = two_way_consistency_icc(M)
    d = float(M.mean(axis=0).std(ddof=1)) / _ENDOW
    beta = float(stats.linregress(exp_all, tr_all).slope) if len(set(exp_all)) > 1 else float("nan")
    return icc, beta, d


def dorrough_anchor_cis(B=1000, seed=0):
    units = _dorrough_units()
    icc0, b0, d0 = _dorrough_anchors(units)
    rng = np.random.default_rng(seed)
    iccs, betas, ds = [], [], []
    for _ in range(B):
        sel = {s: list(rng.integers(0, len(subs), size=len(subs))) for s, subs in units.items()}
        icc, be, dd = _dorrough_anchors(units, sel)
        iccs.append(icc); betas.append(be); ds.append(dd)
    return {"dorrough_icc": (icc0, _pctl_ci(iccs)), "dorrough_beta": (b0, _pctl_ci(betas)),
            "dorrough_d": (d0, _pctl_ci(ds))}


_GAME_OF = {"herrmann_cv_ap": "herrmann", "herrmann_mean_ap": "herrmann",
            "romano_dz": "romano", "romano_breadth_b": "romano",
            "romano_love": "romano", "romano_derog": "romano",
            "dorrough_icc": "dorrough", "dorrough_beta": "dorrough", "dorrough_d": "dorrough"}
_LABEL = {"herrmann_cv_ap": "CV(AP)", "herrmann_mean_ap": "mean AP", "romano_dz": "d_z",
          "romano_breadth_b": "breadth b", "romano_love": "love (In-Str)",
          "romano_derog": "derog (Str-Out)", "dorrough_icc": "ICC", "dorrough_beta": "beta",
          "dorrough_d": "D (receiver dispersion)"}
_ORDER = ["herrmann_cv_ap", "herrmann_mean_ap", "romano_dz", "romano_breadth_b",
          "romano_love", "romano_derog", "dorrough_icc", "dorrough_beta", "dorrough_d"]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    args = ap.parse_args()
    res = {}
    print("herrmann...", flush=True); res.update(herrmann_anchor_cis(B=args.B))
    print("romano...", flush=True); res.update(romano_anchor_cis(B=args.B))
    print("dorrough...", flush=True); res.update(dorrough_anchor_cis(B=args.B))
    out = os.path.join(_MRD, "phaseD-nulldefense-anchor-cis.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["anchor", "game", "label", "target_frozen", "point_recomputed",
                    "boot_lo", "boot_hi", "boot_median", "ci_width"])
        for k in _ORDER:
            pt, (lo, hi, med) = res[k]
            width = hi - lo
            w.writerow([k, _GAME_OF[k], _LABEL[k], TARGETS[k], round(pt, 6),
                        round(lo, 6), round(hi, 6), round(med, 6), round(width, 6)])
            print(f"  {k:20s} point={pt:+.5f} target={TARGETS[k]:+.5f} "
                  f"CI[{lo:+.5f},{hi:+.5f}] width={width:.5f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
