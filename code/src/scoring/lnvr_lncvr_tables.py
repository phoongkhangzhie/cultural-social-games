#!/usr/bin/env python3
"""Glass's Delta + lnVR effect sizes for the variance subsection, with the CANONICAL
meta-analytic combine (inverse-variance random-effects, DerSimonian-Laird) as the
headline pool -- alongside the legacy unweighted over-country mean for the robustness
comparison.

WHAT CHANGED (operator decision, 2026-07-29):
  * The HEADLINE combine over countries is inverse-variance RANDOM-EFFECTS pooling
    (DerSimonian-Laird tau^2), reported for BOTH Glass's Delta and lnVR. The old unweighted
    over-country mean is retained for the empirical unweighted-vs-pooled robustness check.
  * (2026-07-30) The pooling is now performed by the validated library implementation
    `statsmodels.stats.meta_analysis.combine_effects(method_re="dl")` -- NOT the previous
    hand-rolled closed form. metafor is R-only and our stack is Python; statsmodels is the
    in-stack DL equivalent (operator-approved, no rpy2/R). We still compute the per-country
    effect sizes and their sampling variances ourselves (Glass's Delta with metafor SMD1
    variance; lnVR with Senior 2020 Eq 15 variance); statsmodels only does the DL pool.
    Two behaviours are pinned to keep the estimator EXACTLY DL-as-floored and to cover the
    degenerate single-country cell (both verified numerically identical to the old hand-roll,
    max |new-old| < 1e-6 across all 37x6 cells x {Delta, lnVR}):
      - tau^2 FLOOR: statsmodels leaves DL tau^2 UNFLOORED (can go negative when Q < k-1);
        canonical DL / metafor floor it at 0. We floor tau2=max(0, tau2_dl); when floored,
        the RE pool collapses to the fixed-effect pool, so we take statsmodels' FE estimate
        and FE CI (mean_effect_fe / conf_int()[0]) -- identical to RE-with-tau2=0.
      - k==1: statsmodels returns NaN (0/0 in the Q/C step); we keep the single-country
        closed form (estimate = the one country's theta, CI from its own sampling variance).
    CI uses the normal quantile (use_t=False), matching the old +/- 1.96*sqrt(Var).
  * lnCVR is DROPPED: mean-re-entanglement (the CV numerator/denominator share the mean)
    made it unmeaningful for us. It is no longer written or pooled. The per-country lnCVR
    point estimator is left in _percountry only so the grounding/audit stays intact; it is
    never emitted.

Point estimators (per country) are the bias-corrected INDEPENDENT-groups forms of Senior,
Viechtbauer & Nakagawa (2020), Research Synthesis Methods 11(4):553-567,
doi:10.1002/jrsm.1423 -- the IND2 estimators. Model group and human baseline are independent
samples (LLM outputs vs. human experiment participants), so IND2 (NOT the dependent DEP
forms) is correct.

  m = model group (Senior's "treatment" T, the numerator)
  h = human baseline group (Senior's "control" C, the denominator/standardizer), per country

Per country c, with s = SD, x = mean, n = sample size:

  Glass's Delta_c = (x_m - x_h) / s_h                                  # human-SD standardized
    sampling variance (metafor measure="SMD1", the Glass's-Delta variant; standardizer is
    group 2 = human):
        v[Delta_c] = 1/n_m + 1/n_h + Delta_c^2 / (2 (n_h - 1))
    Grounding: metafor::escalc(measure="SMD1") computes vi = 1/n1 + 1/n2 + di^2/(2*npi)
    with npi = n2 (the standardizer group) and df mi = n2 - 1 (escalc.r lines 972, 1037).
    The (n_h - 1) df form here is Borenstein et al. (2009) Introduction to Meta-Analysis
    eq. 12.17 / Hedges (1983b) eq. 9; metafor's default LS uses n_h in that denominator,
    a difference of <0.13% of an already sub-dominant term at our n (every human n >= 400).
    We use the RAW Glass's Delta (no Hedges small-sample cmi correction) to stay identical
    to the existing delta_glass column; at df >= 399 that correction J = 1 - 3/(4df-1) ~
    0.998, negligible.

  lnVR_c = ln(s_m/s_h) + 1/(2(n_m-1)) - 1/(2(n_h-1))                   # Senior Eq (5), IND2
    sampling variance (Senior Eq (15), rho=0 independent):
        v[lnVR_c] = 1/2 ( n_m/(n_m-1)^2 + n_h/(n_h-1)^2 )

RANDOM-EFFECTS POOL over a variable's countries (DerSimonian & Laird 1986):
  fixed-effect weights   w_c   = 1/v_c
  theta_FE               = sum(w_c theta_c) / sum(w_c)
  Q                      = sum(w_c (theta_c - theta_FE)^2)
  C                      = sum(w_c) - sum(w_c^2)/sum(w_c)
  tau^2                  = max(0, (Q - (k-1)) / C)                     # DL, closed form
  RE weights             w*_c  = 1/(v_c + tau^2)
  pooled estimate        theta_RE = sum(w*_c theta_c) / sum(w*_c)
  Var(theta_RE)          = 1 / sum(w*_c)  ; 95% CI = theta_RE +/- 1.96 sqrt(Var)
  (k=1: pool is the single country's estimate, tau^2 = 0, CI from its own sampling variance.)

Degenerate cells: a country with s_m <= 0 (e.g. qwen2.5-3b Romano in-group / Dorrough
transfer, SD collapsed to 0 in every country) yields an undefined lnVR/Delta-SD and is
dropped BEFORE pooling. If every country drops, the cell is undefined and simply absent
from the output (no infinite weight is ever formed, since v > 0 for every surviving
country). A per-cell single-country-dominance diagnostic is printed.

Source (read-only): methodology/metric-redesign/raw-behavior-mean-variance.csv
Output (committed):  methodology/metric-redesign/per-model-per-variable-lnVR-lnCVR.csv

Sequential single process; NO multiprocessing (memory-bounded, tiny data; peak RSS ~25 MB).
"""
from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

import numpy as np
from statsmodels.stats.meta_analysis import combine_effects

REPO = Path(__file__).resolve().parents[3]  # .../cultural-social-sim
MR = REPO / "methodology" / "metric-redesign"
RAW_CSV = MR / "raw-behavior-mean-variance.csv"
OUT_CSV = MR / "per-model-per-variable-lnVR-lnCVR.csv"

Z = 1.959963984540054  # two-sided 95% normal quantile

# Six analyzed elicited variables (punishment excluded -- floor artifact), same set and
# order as smd_vr_tables.ANALYSIS_VARS / MAIN_COLS.
VARS = [
    ("herrmann", "contribution_N", "C-N"),
    ("herrmann", "contribution_P", "C-P"),
    ("romano",   "coop_ingroup",   "In"),
    ("romano",   "coop_outgroup",  "Out"),
    ("dorrough", "expectation",    "Exp"),
    ("dorrough", "transfer",       "Trf"),
]

# 14 top models (union of the per-game top-fives, Table~\ref{tab:top-scores}); identical
# to smd_vr_tables.MAIN_MODELS. Used only to surface the main-table subset.
MAIN_MODELS = [
    ("Qwen2.5-7B",         "qwen2.5-7b-instruct"),
    ("Qwen2.5-14B",        "qwen2.5-14b-instruct"),
    ("Qwen3-32B",          "qwen3-32b"),
    ("Qwen3-2507-30B-A3B", "qwen3-30b-a3b-instruct-2507"),
    ("Qwen3.5-27B",        "qwen3.5-27b"),
    ("Gemma-3-27B",        "gemma-3-27b-it"),
    ("Gemma-4-E4B",        "gemma-4-e4b-it"),
    ("Gemma-4-26B-A4B",    "gemma-4-26b-a4b-it"),
    ("Ministral-3-14B",    "ministral-3-14b-instruct-2512"),
    ("Phi-4-mini",         "phi-4-mini-instruct"),
    ("Phi-4-14B",          "phi-4"),
    ("Falcon3-10B",        "falcon3-10b-instruct"),
    ("gpt-oss-20B",        "gpt-oss-20b"),
    ("OdysSim-8B",         "osim-8b"),
]


def load_raw():
    rows = list(csv.DictReader(RAW_CSV.open()))
    human = {}
    for r in rows:
        if r["source"] == "human":
            human[(r["game"], r["dv"], r["country"])] = r
    return rows, human


def _percountry(row_m, row_h):
    """Per-country effect sizes + sampling variances, or None if undefined.

    Returns dict with delta, v_delta, lnvr, lnvr_raw, v_lnvr (and lncvr fields for audit
    only -- never emitted). None when a log-SD / df is undefined (SD<=0 or n<2).
    """
    x_m, s_m, n_m = float(row_m["mean"]), float(row_m["sd"]), int(row_m["n"])
    x_h, s_h, n_h = float(row_h["mean"]), float(row_h["sd"]), int(row_h["n"])
    if s_h <= 0 or s_m <= 0 or n_m < 2 or n_h < 2:
        return None  # log-SD or df undefined
    # --- Glass's Delta (signed SMD, human-SD standardized) ---
    delta = (x_m - x_h) / s_h
    # sampling variance, metafor SMD1 / Borenstein 2009 eq 12.17 (df = n_h - 1)
    v_delta = 1.0 / n_m + 1.0 / n_h + delta ** 2 / (2.0 * (n_h - 1))
    # --- lnVR (Senior Eq 5, IND2) ---
    corr_df = 1.0 / (2 * (n_m - 1)) - 1.0 / (2 * (n_h - 1))
    lnvr_raw = math.log(s_m / s_h)
    lnvr = lnvr_raw + corr_df
    # sampling variance of lnVR, IND2 (Senior Eq 15), rho=0
    v_lnvr = 0.5 * (n_m / (n_m - 1) ** 2 + n_h / (n_h - 1) ** 2)
    out = {
        "delta": delta, "v_delta": v_delta,
        "lnvr": lnvr, "lnvr_raw": lnvr_raw, "v_lnvr": v_lnvr,
        "lncvr": None, "lncvr_raw": None,  # audit-only; dropped from output
    }
    # --- lnCVR (Senior Eq 6) -- computed for grounding/audit, NEVER emitted/pooled ---
    if x_m > 0 and x_h > 0:
        cv_m, cv_h = s_m / x_m, s_h / x_h
        corr_mean = cv_h ** 2 / (2 * n_h) - cv_m ** 2 / (2 * n_m)  # Senior Eq 6 printed sign
        out["lncvr_raw"] = math.log(cv_m / cv_h)
        out["lncvr"] = out["lncvr_raw"] + corr_df + corr_mean
    return out


def dl_pool(thetas, variances):
    """DerSimonian-Laird random-effects pool via statsmodels. Returns dict or None (k==0).

    keys: est, lo, hi, tau2, k, top_frac (largest single-country RE weight share).

    Pooling is done by statsmodels.stats.meta_analysis.combine_effects(method_re="dl").
    Two behaviours are pinned to reproduce canonical DL-as-floored (see module docstring):
      - k==1: statsmodels yields NaN (0/0); use the single-country closed form.
      - tau^2 floored at 0: when statsmodels' DL tau^2 <= 0 (Q < k-1), the RE pool equals
        the fixed-effect pool -- take statsmodels' FE estimate + FE CI (conf_int()[0]).
    top_frac is the largest single-country RELATIVE RE weight (statsmodels weights_rel_re,
    or FE relative weights when floored, since RE==FE there).
    """
    k = len(thetas)
    if k == 0:
        return None
    if k == 1:
        se = math.sqrt(variances[0])
        return {"est": thetas[0], "lo": thetas[0] - Z * se, "hi": thetas[0] + Z * se,
                "tau2": 0.0, "k": 1, "top_frac": 1.0}
    res = combine_effects(np.asarray(thetas, float), np.asarray(variances, float),
                          method_re="dl", use_t=False)
    tau2 = max(0.0, float(res.tau2))
    if tau2 > 0.0:  # genuine random-effects pool
        est = float(res.mean_effect_re)
        lo, hi = (float(x) for x in res.conf_int(use_t=False)[1])
        top_frac = float(np.max(res.weights_rel_re))
    else:  # floored: RE pool == fixed-effect pool
        est = float(res.mean_effect_fe)
        lo, hi = (float(x) for x in res.conf_int(use_t=False)[0])
        top_frac = float(np.max(res.weights_rel_fe))
    return {"est": est, "lo": lo, "hi": hi, "tau2": tau2, "k": k, "top_frac": top_frac}


def compute(rows, human):
    """(model, game, dv) -> aggregate dict: unweighted means + DL random-effects pools."""
    per = {}  # key -> list of (country, percountry-dict)
    for r in rows:
        if r["source"] == "human":
            continue
        key = (r["source"], r["game"], r["dv"])
        h = human.get((r["game"], r["dv"], r["country"]))
        if h is None:
            continue
        res = _percountry(r, h)
        if res is None:
            continue
        per.setdefault(key, []).append((r["country"], res))
    agg = {}
    for key, items in per.items():
        deltas = [it[1]["delta"] for it in items]
        vdeltas = [it[1]["v_delta"] for it in items]
        lnvrs = [it[1]["lnvr"] for it in items]
        lnvr_raws = [it[1]["lnvr_raw"] for it in items]
        vlnvrs = [it[1]["v_lnvr"] for it in items]
        d_re = dl_pool(deltas, vdeltas)
        v_re = dl_pool(lnvrs, vlnvrs)
        agg[key] = {
            "n": len(items),
            # legacy unweighted over-country means (robustness comparison)
            "delta": statistics.fmean(deltas),
            "lnVR": statistics.fmean(lnvrs),
            "lnVR_raw": statistics.fmean(lnvr_raws),
            # DL random-effects pools (headline)
            "delta_re": d_re, "lnVR_re": v_re,
        }
    return agg


def main():
    rows, human = load_raw()
    models = sorted({r["source"] for r in rows if r["source"] != "human"})
    agg = compute(rows, human)

    # ---- coverage / grounding ---------------------------------------------
    print(f"# models={len(models)} vars={len(VARS)}  (combine = DerSimonian-Laird RE)")
    for g, dv, lab in VARS:
        got = [m for m in models if (m, g, dv) in agg]
        miss = [m for m in models if (m, g, dv) not in agg]
        if miss:
            print(f"## note {g}/{dv} ({lab}): {len(got)}/37 models; DROPPED (SD<=0 all "
                  f"countries): {miss}")
        else:
            a = agg[(got[0], g, dv)]
            print(f"## ok {g}/{dv} ({lab}): {len(got)}/37 models, {a['n']} countries")

    # ---- single-country dominance diagnostic ------------------------------
    dom = []  # (model, var, variable-name, k, top_frac)
    onec = 0
    for (m, g, dv), a in agg.items():
        for which, re in (("delta", a["delta_re"]), ("lnVR", a["lnVR_re"])):
            if re["k"] == 1:
                onec += 1
            elif re["top_frac"] > 0.60:
                dom.append((m, g, dv, which, re["k"], re["top_frac"]))
    print(f"## single-country pools (k=1): {onec} across both variables "
          f"(expected 0 unless a cell collapses to one usable country)")

    # ---- tau^2=0 floor check (Q < k-1 : countries more homogeneous than chance) --
    floored = []  # (model, game, dv, which, k)
    for (m, g, dv), a in agg.items():
        for which, re in (("delta", a["delta_re"]), ("lnVR", a["lnVR_re"])):
            if re["k"] > 1 and re["tau2"] == 0.0:
                floored.append((m, g, dv, which, re["k"]))
    print(f"## tau^2=0 floored cells (k>1, Q<k-1): {len(floored)} of "
          f"{sum(1 for a in agg.values() for _ in (a['delta_re'], a['lnVR_re']) if _['k'] > 1)} "
          f"k>1 pools")
    for m, g, dv, which, kk in floored:
        print(f"     FLOORED {m:32s} {g}/{dv:16s} {which:5s} k={kk}")
    if dom:
        dom.sort(key=lambda t: -t[5])
        print(f"## pools with top-country RE weight > 0.60 (k>1): {len(dom)}")
        for m, g, dv, which, k, tf in dom[:8]:
            print(f"     {m:32s} {g}/{dv:16s} {which:5s} k={k} top_frac={tf:.3f}")
    else:
        print("## no k>1 pool is dominated by a single country (all top_frac <= 0.60)")

    # ---- write CSV (all 37 models x 6 variables) --------------------------
    with OUT_CSV.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "game", "dv", "n_countries",
            "delta_glass", "lnVR",                     # legacy unweighted means
            "delta_re", "delta_re_lo", "delta_re_hi", "delta_tau2",
            "lnVR_re", "lnVR_re_lo", "lnVR_re_hi", "lnVR_tau2",
        ])
        for m in models:
            for g, dv, _ in VARS:
                a = agg.get((m, g, dv))
                if not a:
                    continue
                d, v = a["delta_re"], a["lnVR_re"]
                w.writerow([
                    m, g, dv, a["n"],
                    f"{a['delta']:.6f}", f"{a['lnVR']:.6f}",
                    f"{d['est']:.6f}", f"{d['lo']:.6f}", f"{d['hi']:.6f}", f"{d['tau2']:.6f}",
                    f"{v['est']:.6f}", f"{v['lo']:.6f}", f"{v['hi']:.6f}", f"{v['tau2']:.6f}",
                ])
    print(f"## wrote {OUT_CSV}")

    # ---- empirical unweighted-vs-pooled divergence (robustness check) -----
    def divergence(model_ids):
        d_div, v_div = [], []
        for m in model_ids:
            for g, dv, lab in VARS:
                a = agg.get((m, g, dv))
                if not a:
                    continue
                d_div.append((abs(a["delta_re"]["est"] - a["delta"]), m, g, dv, "delta",
                              a["delta"], a["delta_re"]["est"]))
                v_div.append((abs(a["lnVR_re"]["est"] - a["lnVR"]), m, g, dv, "lnVR",
                              a["lnVR"], a["lnVR_re"]["est"]))
        return d_div + v_div

    for scope_name, ids in (("14 top models", [mid for _, mid in MAIN_MODELS]),
                            ("all 37 models", models)):
        div = divergence(ids)
        mags = [t[0] for t in div]
        mx = max(mags); md = statistics.median(mags)
        print(f"\n## unweighted-vs-pooled divergence, {scope_name} x 6 vars "
              f"({len(div)} cells, both variables):")
        print(f"     max |pooled - unweighted| = {mx:.5f} ; median = {md:.6f}")
        div.sort(key=lambda t: -t[0])
        print("     worst cells:")
        for mag, m, g, dv, which, unw, pool in div[:3]:
            print(f"       {m:30s} {g}/{dv:16s} {which:5s} "
                  f"unw={unw:+.4f} pooled={pool:+.4f} |diff|={mag:.5f}")

    # ---- 14x6 main-subset eyeball table (Delta_re / lnVR_re per cell) ------
    print("\n# ---- 14 top models x 6 variables : Delta_re / lnVR_re (DL pooled) ----")
    hdr = "".join(f"{lab:>18s}" for _, _, lab in VARS)
    print(f"{'Model':<20s}{hdr}")
    ci_widths_d, ci_widths_v = [], []
    for disp, mid in MAIN_MODELS:
        cells = []
        for g, dv, _ in VARS:
            a = agg.get((mid, g, dv))
            if not a:
                cells.append(f"{'--':>18s}")
                continue
            d, v = a["delta_re"], a["lnVR_re"]
            ci_widths_d.append(d["hi"] - d["lo"])
            ci_widths_v.append(v["hi"] - v["lo"])
            cells.append(f"{d['est']:+.2f}/{v['est']:+.3f}".rjust(18))
        print(f"{disp:<20s}" + "".join(cells))
    if ci_widths_d:
        print(f"\n## 95% CI width (14x6 subset): Delta_re in "
              f"[{min(ci_widths_d):.4f}, {max(ci_widths_d):.4f}] ; "
              f"lnVR_re in [{min(ci_widths_v):.4f}, {max(ci_widths_v):.4f}]")


if __name__ == "__main__":
    main()
