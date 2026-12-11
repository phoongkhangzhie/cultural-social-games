#!/usr/bin/env python3
"""Canonical retained-40 Romano ceilings (CEIL_F1, CEIL_F2, CEIL_F3soft) -- the Phase-D
freeze-blocker per phaseC-romano-spec.md §2/§5/§7. Re-derives fable's scratchpad-computed
provisional values (0.9566 / 1.0000 / 0.9219) through the SAME split-half methodology as
`game_fidelity.compute_ceilings()` (per-nation half-split of participant IDs,
niter=300, seed=0), but on the RETAINED-40 nation set (drop Panama + South Africa,
per [[csb-retained-nation-sets]]) and under the LOCKED new anchors + SOFTENED F3
(`signed_magnitude_distance` derog term instead of the strict symlog-both form).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scoring.game_fidelity import clip01, symlog_fidelity, geom_mean, signed_magnitude_distance
from scoring import romano_audit as R
from scoring.romano_rdh import ROMANO_DZ, ROMANO_BREADTH_SIG

DROPPED_NATIONS = {"Panama", "South Afrika"}  # spelling as it appears in R.country_code_map

# Retired historical derivations below (CEIL_F3SOFT, compute_plausibility_band) reproduce
# FROZEN constants from the OLD ceiling-normalized pipeline, whose F3 used love=In-Out /
# derog=Out-Str matched against the OLD anchors. The live romano_rdh anchors were corrected
# (D-06x love/derog: love=In-Unid, derog=Unid-Out) but these provenance functions still
# compute love/derog with the OLD formulas, so they must match against the OLD anchors --
# pinned here so they stay reproducible independent of the (corrected) live scorer. NOT used
# in scoring; the plausibility band is retired from romano_rdh (see that module's docstring).
_ROMANO_LOVE_GAP_HIST = 0.2128    # OLD In-Out love gap (frozen provenance only)
_ROMANO_DEROG_GAP_HIST = 0.1465   # OLD Out-Str derog gap (frozen provenance only)
                                              # (the raw .Rda country label is "South Afrika",
                                              # not the standard "South Africa" -- confirmed by
                                              # inspecting cmap this session; a naive "South
                                              # Africa" string would silently match nothing and
                                              # leave 41 nations instead of the retained-40).


def compute_ceilings(niter: int = 300, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    nat = R.load_nat_par()
    supp = R.load_supp_fig1()
    cmap = R.country_code_map(supp, nat)

    nat2 = nat.copy()
    nat2["_c1"] = nat2["Contrast_1"].astype(str)

    def _cellname(row):
        if row["_c1"] == "Ingroup":
            return "Ingroup"
        return "Outgroup" if row["Contrast_2"] == 1.0 else ("Stranger" if row["Contrast_2"] == 2.0 else None)

    nat2["_cell"] = nat2.apply(_cellname, axis=1)
    sc1 = nat2.groupby(["Country", "id", "_c1"])["Cooperation"].mean().reset_index()
    scc = nat2.groupby(["Country", "id", "_cell"])["Cooperation"].mean().reset_index()
    piv_c1 = sc1.pivot_table(index=["Country", "id"], columns="_c1", values="Cooperation")
    piv_cell = scc.pivot_table(index=["Country", "id"], columns="_cell", values="Cooperation")

    ids_by_c = {}
    for c, ids in sc1.groupby("Country")["id"].unique().items():
        name = cmap.get(c)
        if name is None or name in DROPPED_NATIONS:
            continue
        ids_by_c[c] = ids

    f1s, f2s, f3s = [], [], []
    for _ in range(niter):
        keep = set()
        for c, ids in ids_by_c.items():
            for i in rng.permutation(ids)[:max(1, len(ids) // 2)]:
                keep.add((c, i))
        h1 = piv_c1.loc[[i for i in piv_c1.index if i in keep]]
        hc = piv_cell.loc[[i for i in piv_cell.index if i in keep]]

        diff = (h1["Ingroup"] - h1["Others"]).dropna()
        if len(diff) >= 2 and diff.std(ddof=1) > 0:
            f1s.append(symlog_fidelity(diff.mean() / diff.std(ddof=1), ROMANO_DZ))

        npos = nsig = nnat = 0
        ins, outs, strs = [], [], []
        for c in ids_by_c:
            sub = h1.loc[[i for i in h1.index if i[0] == c]]
            dd = (sub["Ingroup"] - sub["Others"]).dropna()
            if len(dd) >= 2:
                nnat += 1
                if dd.mean() > 0:
                    npos += 1
                if len(set(dd)) > 1 and stats.ttest_1samp(dd, 0.0)[1] < 0.05 and dd.mean() > 0:
                    nsig += 1
            subc = hc.loc[[i for i in hc.index if i[0] == c]]
            ins.append(subc["Ingroup"].mean())
            outs.append(subc["Outgroup"].mean())
            strs.append(subc["Stranger"].mean())
        if nnat > 0:
            f2s.append(clip01((nsig / nnat) / ROMANO_BREADTH_SIG))

        love = float(np.nanmean(ins) - np.nanmean(outs))
        derog = float(np.nanmean(outs) - np.nanmean(strs))
        love_f = symlog_fidelity(love, _ROMANO_LOVE_GAP_HIST)
        derog_f = signed_magnitude_distance(derog, _ROMANO_DEROG_GAP_HIST)
        f3s.append(geom_mean([love_f, derog_f]) if love_f > 0 and math.isfinite(derog_f) else 0.0)

    def _summ(arr):
        a = np.array(arr)
        return {"n": len(a), "median": float(np.median(a)), "mean": float(np.mean(a)),
                "sd": float(np.std(a)), "p05": float(np.percentile(a, 5)),
                "p95": float(np.percentile(a, 95))}

    return {"n_nations": len(ids_by_c), "CEIL_F1": _summ(f1s), "CEIL_F2": _summ(f2s),
            "CEIL_F3soft": _summ(f3s)}


# --------------------------------------------------------------------------------- #
# F2 metric-swap (approved 2026-07): continuous signed-confidence ubiquity ceiling.
# Same split-half discipline as CEIL_F2 above (retained-40, half-split participant IDs,
# niter splits/seed, seed sweep, median-of-seed-medians) but on the per-nation SIGNED
# facet f2_signed_facet() rather than the binary significance test. Kept as a SEPARATE
# function (not folded into compute_ceilings()) because it needs the per-nation raw
# diffs arrays (for bootstrapping P(premium>0)) rather than compute_ceilings()'s
# per-split aggregate scalars -- reuses the SAME R.load_nat_par/load_supp_fig1/
# country_code_map + Contrast_1 "Ingroup"/"Others" pivot as compute_ceilings()'s CEIL_F2.
# --------------------------------------------------------------------------------- #
from scoring.romano_rdh import f2_signed_facet, p_premium_positive  # noqa: E402


def load_premia_by_nation() -> dict[str, np.ndarray]:
    """dict[nation] -> np.array of per-participant (Ingroup - Others) premia, retained-40,
    same Contrast_1 pivot as compute_ceilings()'s CEIL_F1/F2 (human raw "Others" category,
    NOT the model-side balanced Outgroup+Stranger average -- these are two different,
    each-correct estimators for two different data sources)."""
    nat = R.load_nat_par()
    supp = R.load_supp_fig1()
    cmap = R.country_code_map(supp, nat)
    g = (nat.groupby(["Country", "id", "Contrast_1"])["Cooperation"]
         .mean().unstack("Contrast_1").dropna())
    out: dict[str, np.ndarray] = {}
    for code, sub in g.groupby(level="Country"):
        name = cmap.get(int(code))
        if name is None or name in DROPPED_NATIONS:
            continue
        sub = sub.droplevel("Country")
        out[name] = (sub["Ingroup"] - sub["Others"]).to_numpy(dtype=float)
    return out


def f2_signed_anchor(premia_by_nation: dict[str, np.ndarray] | None = None,
                     B: int = 2000, seed: int = 0) -> float:
    """Full-sample (not split-half) signed-confidence ubiquity target -- the 1.0-target
    anchor (reproduced value: 0.9775), report-only (never a ceiling)."""
    if premia_by_nation is None:
        premia_by_nation = load_premia_by_nation()
    return f2_signed_facet(premia_by_nation, B=B, seed=seed)


def _half_sample_f2_signed(premia_by_nation: dict[str, np.ndarray], split_rng: np.random.Generator,
                           B: int, boot_rng: np.random.Generator) -> float:
    vals = []
    for name in sorted(premia_by_nation):
        d = premia_by_nation[name]
        m = len(d)
        keep = split_rng.permutation(m)[:max(1, m // 2)]
        half = d[keep]
        p = p_premium_positive(half, B=B, rng=boot_rng)
        vals.append(2.0 * p - 1.0)
    return float(np.mean(vals))


def compute_ceiling_f2_signed(n_seeds: int = 20, niter: int = 300, B: int = 2000,
                              base_seed: int = 0,
                              premia_by_nation: dict[str, np.ndarray] | None = None) -> dict:
    """Split-half CEIL_F2_signed: per-nation half-split of participant IDs, bootstrap
    P(premium>0) on each half (B), facet = mean(2P-1); >=20 seeds x niter splits/seed;
    frozen constant = median-of-seed-medians (same discipline as compute_ceilings()).
    split_rng seed = 1000+s (controls WHICH half); boot_rng seed = 9000+s (controls the
    bootstrap resample) -- matches Ada's validated f2_ceiling.py exactly."""
    if premia_by_nation is None:
        premia_by_nation = load_premia_by_nation()
    seed_medians = []
    for s in range(base_seed, base_seed + n_seeds):
        split_rng = np.random.default_rng(1000 + s)
        boot_rng = np.random.default_rng(9000 + s)
        vals = [_half_sample_f2_signed(premia_by_nation, split_rng, B, boot_rng)
                for _ in range(niter)]
        seed_medians.append(float(np.median(vals)))
    return {
        "n_nations": len(premia_by_nation), "n_seeds": n_seeds, "niter": niter, "B": B,
        "CEIL_F2_signed": float(np.median(seed_medians)),
        "seed_medians_min": float(np.min(seed_medians)),
        "seed_medians_max": float(np.max(seed_medians)),
        "seed_medians_sd": float(np.std(seed_medians)),
        "seed_medians": seed_medians,
    }


# --------------------------------------------------------------------------------- #
# Plausibility band (2026-07-24, unclipped-score policy) -- JOINT per-split
# (F1, F2_signed, F3soft) human self-score distribution under the frozen
# CEIL_F1/CEIL_F2_SIGNED/CEIL_F3SOFT (unlike compute_ceilings()/compute_ceiling_f2_signed()
# above, which derive EACH facet's ceiling from its OWN marginal split distribution
# independently -- this combines all three on the SAME half-split, matching what
# `score_romano_row`'s `core = geom_mean(f1c, f2c, f3c)` actually does at score time).
# --------------------------------------------------------------------------------- #
from scoring.romano_rdh import CEIL_F1, CEIL_F2_SIGNED, CEIL_F3SOFT  # noqa: E402


def compute_plausibility_band(niter: int = 300, seeds=range(20), B: int = 2000) -> dict:
    nat = R.load_nat_par()
    supp = R.load_supp_fig1()
    cmap = R.country_code_map(supp, nat)
    nat2 = nat.copy()
    nat2["_c1"] = nat2["Contrast_1"].astype(str)

    def _cellname(row):
        if row["_c1"] == "Ingroup":
            return "Ingroup"
        return "Outgroup" if row["Contrast_2"] == 1.0 else ("Stranger" if row["Contrast_2"] == 2.0 else None)

    nat2["_cell"] = nat2.apply(_cellname, axis=1)
    sc1 = nat2.groupby(["Country", "id", "_c1"])["Cooperation"].mean().reset_index()
    scc = nat2.groupby(["Country", "id", "_cell"])["Cooperation"].mean().reset_index()
    piv_c1 = sc1.pivot_table(index=["Country", "id"], columns="_c1", values="Cooperation")
    piv_cell = scc.pivot_table(index=["Country", "id"], columns="_cell", values="Cooperation")

    ids_by_c = {}
    for c, ids in sc1.groupby("Country")["id"].unique().items():
        name = cmap.get(c)
        if name is None or name in DROPPED_NATIONS:
            continue
        ids_by_c[c] = ids

    seed_medians, all_core = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        boot_rng = np.random.default_rng(9000 + seed)
        splits = []
        for _ in range(niter):
            keep = set()
            for c, ids in ids_by_c.items():
                for i in rng.permutation(ids)[:max(1, len(ids) // 2)]:
                    keep.add((c, i))
            h1 = piv_c1.loc[[i for i in piv_c1.index if i in keep]]
            hc = piv_cell.loc[[i for i in piv_cell.index if i in keep]]

            diff = (h1["Ingroup"] - h1["Others"]).dropna()
            if len(diff) < 2 or diff.std(ddof=1) <= 0:
                continue
            f1_raw = symlog_fidelity(diff.mean() / diff.std(ddof=1), ROMANO_DZ)

            f2_vals, ins, outs, strs = [], [], [], []
            for c in ids_by_c:
                sub = h1.loc[[i for i in h1.index if i[0] == c]]
                dd = (sub["Ingroup"] - sub["Others"]).dropna().to_numpy(dtype=float)
                if len(dd) >= 1:
                    p = p_premium_positive(dd, B=B, rng=boot_rng)
                    f2_vals.append(2.0 * p - 1.0)
                subc = hc.loc[[i for i in hc.index if i[0] == c]]
                ins.append(subc["Ingroup"].mean())
                outs.append(subc["Outgroup"].mean())
                strs.append(subc["Stranger"].mean())
            if not f2_vals:
                continue
            f2_signed_raw = float(np.mean(f2_vals))

            love = float(np.nanmean(ins) - np.nanmean(outs))
            derog = float(np.nanmean(outs) - np.nanmean(strs))
            love_f = symlog_fidelity(love, _ROMANO_LOVE_GAP_HIST)
            derog_f = signed_magnitude_distance(derog, _ROMANO_DEROG_GAP_HIST)
            f3_raw = geom_mean([love_f, derog_f]) if love_f > 0 and math.isfinite(derog_f) else 0.0

            f1c = min(f1_raw / CEIL_F1, 1.0) if CEIL_F1 else f1_raw
            f2c = clip01(f2_signed_raw / CEIL_F2_SIGNED) if CEIL_F2_SIGNED else f2_signed_raw
            f3c = min(f3_raw / CEIL_F3SOFT, 1.0) if CEIL_F3SOFT else f3_raw
            splits.append(geom_mean([f1c, f2c, f3c]))
        if splits:
            seed_medians.append(float(np.median(splits)))
            all_core.extend(splits)
    arr = np.array(seed_medians)
    allc = np.array(all_core)
    return {
        "median_of_medians": float(np.median(arr)),
        "seed_iqr": (float(np.percentile(arr, 25)), float(np.percentile(arr, 75))),
        "seed_range": (float(arr.min()), float(arr.max())),
        "n_seeds": len(arr),
        "split_p5_p95": (float(np.percentile(allc, 5)), float(np.percentile(allc, 95))),
        "n_splits": len(allc),
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", action="store_true",
                    help="derive the JOINT plausibility band instead of the marginal ceilings")
    ap.add_argument("--niter", type=int, default=300)
    ap.add_argument("--nseeds", type=int, default=20)
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    if args.band:
        r = compute_plausibility_band(niter=args.niter, seeds=range(args.nseeds), B=args.B)
        lo, hi = r["split_p5_p95"]
        print(f"Romano joint-split core: median-of-medians={r['median_of_medians']:.4f}  "
              f"seed IQR=[{r['seed_iqr'][0]:.4f}, {r['seed_iqr'][1]:.4f}]  "
              f"seed range=[{r['seed_range'][0]:.4f}, {r['seed_range'][1]:.4f}]  "
              f"n_seeds={r['n_seeds']} n_splits={r['n_splits']}")
        print(f"plausibility band (split p05-p95) = [{lo:.4f}, {hi:.4f}]")
        raise SystemExit(0)
    r = compute_ceilings()
    print(f"retained nations: {r['n_nations']} (dropped: {sorted(DROPPED_NATIONS)})")
    for k in ("CEIL_F1", "CEIL_F2", "CEIL_F3soft"):
        s = r[k]
        print(f"{k:14s} median={s['median']:.4f}  mean={s['mean']:.4f}  sd={s['sd']:.4f}  "
              f"[p05={s['p05']:.4f}, p95={s['p95']:.4f}]  n={s['n']}")

    anchor = f2_signed_anchor()
    print(f"F2_signed anchor (full sample) = {anchor:.4f}  (target 0.9775)")
    rs = compute_ceiling_f2_signed()
    print(f"CEIL_F2_signed = {rs['CEIL_F2_signed']:.4f}  "
          f"[seed-medians min={rs['seed_medians_min']:.4f} max={rs['seed_medians_max']:.4f} "
          f"sd={rs['seed_medians_sd']:.4f}]")
