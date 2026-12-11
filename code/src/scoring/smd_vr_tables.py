#!/usr/bin/env python3
"""SMD + VR tables for the variance ("average persona") subsection.

Computes the standardized-mean-deviation (SMD) companion to the already-banked
within-group variance ratio (VR), then emits the LaTeX tiers for the paper.

Operator decision (this revision): **antisocial punishment is removed from the
mean-variance (SMD/VR) analysis.** Its SD-ratio VR is a floor artifact (57.4%
human exact-zeros), so it is not carried in the main or appendix SMD/VR tables.
The Wasserstein-1 (`herr_AP_W1`) dispersion channel + the (still-defined) SMD are
surfaced in a *standalone* punishment appendix note, explicitly outside the
SD-ratio analysis. The six analyzed elicited variables are the non-floored ones:
Herrmann contribution-N / contribution-P; Romano in-/out-group cooperation;
Dorrough expectation / transfer.

SMD (standardized mean deviation), per country c:
    SMD_c = (mu_model_c - mu_human_c) / sd_human_c
Aggregated to per-model per-variable:
    signed_mean_smd = mean_c(SMD_c)   (carries over/under-production direction)
    mean_abs_smd    = mean_c(|SMD_c|) (magnitude, no cross-country cancellation)

VR (dispersion ratio) = sigma_model / sigma_human, PULLED from the banked
`within-group-variance-VR.csv` (median-over-units SD-ratio, computed upstream
from records.jsonl.gz at the persona-within-pool grouping -- NOT recomputable
from the decision-level `sd` in the raw CSV, verified: Herrmann diverges).
SMD uses per-country MEANS and the human within-country SD, both invariant to the
VR's finer grouping, so the raw CSV is the correct SMD source.

Tables emitted (LaTeX to stdout for the hub to insert; NOT written to paper/*.tex):
  (a) COMPACT MAIN: 14 top models x 6 variables, each cell a COMBINED "|SMD| / VR"
      pair (per-variable magnitude / per-variable within-group dispersion ratio).
  (b) DETAILED APPENDIX: 37 models x 6 variables, signed SMD + per-variable VR for
      ALL six variables (now including the raw Romano in-/out-group cooperation-level
      VRs, banked at the persona-within-nation grain by romano_coop_vr.py).
  (c) PUNISHMENT NOTE: standalone Herrmann antisocial-punishment table (SMD +
      Wasserstein-1), reported outside the SD-ratio analysis (floor).

Per-variable VR columns (all six now banked at the same persona/subject-within-group grain):
  Herrmann C-N/C-P = herr_contrib_N / herr_contrib_P
  Romano In/Out    = romano_coop_in / romano_coop_out   (raw coop-level, NOT the premium)
  Dorrough Exp/Trf = dorrough_expectation / dorrough_transfer

Sources (read-only):
  methodology/metric-redesign/raw-behavior-mean-variance.csv   (per-country mean/sd)
  methodology/metric-redesign/within-group-variance-VR.csv     (banked per-model VR,
      extended with romano_coop_in / romano_coop_out by romano_coop_vr.py)
Output (committed):
  methodology/metric-redesign/per-model-per-variable-SMD.csv

Sequential single process (tiny data); no multiprocessing.
"""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[3]  # .../cultural-social-sim
MR = REPO / "methodology" / "metric-redesign"
RAW_CSV = MR / "raw-behavior-mean-variance.csv"
VR_CSV = MR / "within-group-variance-VR.csv"
OUT_SMD_CSV = MR / "per-model-per-variable-SMD.csv"

# ---------------------------------------------------------------------------
# Elicited-variable schema.  punishment_P is retained here (SMD is still defined
# and it feeds the standalone punishment note) but is EXCLUDED from the SMD/VR
# analysis via ANALYSIS_VARS below.
#   key -> (game, raw-dv, pretty label, VR column in banked CSV or None,
#           is_interior_SDratio_channel)
# Romano raw elicited DVs are coop_ingroup / coop_outgroup (the data has NO Romano
# "transfer"/"expectation"; that naming matches Dorrough). Banked VR for Romano is
# on the DERIVED co-national premium (romano_premium), not on the raw coop levels.
# ---------------------------------------------------------------------------
VARS = [
    # game       dv                label                     vr_col            interior
    ("herrmann", "contribution_N", "Contribution (N)",       "herr_contrib_N", True),
    ("herrmann", "contribution_P", "Contribution (P)",       "herr_contrib_P", True),
    ("herrmann", "punishment_P",   "Antisocial punishment",  None,             False),
    ("romano",   "coop_ingroup",   "In-group cooperation",   "romano_coop_in",  False),
    ("romano",   "coop_outgroup",  "Out-group cooperation",  "romano_coop_out", False),
    ("dorrough", "expectation",    "Expectation",            "dorrough_expectation", True),
    ("dorrough", "transfer",       "Transfer",               "dorrough_transfer",    True),
]
PUNISH_KEY = ("herrmann", "punishment_P")
# The six non-floored variables carried in the SMD/VR analysis.
ANALYSIS_VARS = [v for v in VARS if (v[0], v[1]) != PUNISH_KEY]

GAME_LABEL = {"herrmann": "Herrmann", "romano": "Romano", "dorrough": "Dorrough"}

# ---------------------------------------------------------------------------
# COMPACT MAIN TABLE (layout B). rows = 14 "top" models (union of the three
# per-game top-fives; confirmed against paper Table~\ref{tab:top-scores}).
# Display-name -> CSV model id (verified present in both CSVs).
# ---------------------------------------------------------------------------
MAIN_MODELS = [
    ("Qwen2.5-7B",           "qwen2.5-7b-instruct"),
    ("Qwen2.5-14B",          "qwen2.5-14b-instruct"),
    ("Qwen3-32B",            "qwen3-32b"),
    ("Qwen3-2507-30B-A3B",   "qwen3-30b-a3b-instruct-2507"),
    ("Qwen3.5-27B",          "qwen3.5-27b"),
    ("Gemma-3-27B",          "gemma-3-27b-it"),
    ("Gemma-4-E4B",          "gemma-4-e4b-it"),
    ("Gemma-4-26B-A4B",      "gemma-4-26b-a4b-it"),
    ("Ministral-3-14B",      "ministral-3-14b-instruct-2512"),
    ("Phi-4-mini",           "phi-4-mini-instruct"),
    ("Phi-4-14B",            "phi-4"),
    ("Falcon3-10B",          "falcon3-10b-instruct"),
    ("gpt-oss-20B",          "gpt-oss-20b"),
    ("OdysSim-8B",           "osim-8b"),
]
# Six per-variable columns: (game, dv, short label, banked VR column). Each table cell
# is the COMBINED "|SMD| / VR" pair for that raw elicited variable.
MAIN_COLS = [
    ("herrmann", "contribution_N", "C-N", "herr_contrib_N"),
    ("herrmann", "contribution_P", "C-P", "herr_contrib_P"),
    ("romano",   "coop_ingroup",   "In",  "romano_coop_in"),
    ("romano",   "coop_outgroup",  "Out", "romano_coop_out"),
    ("dorrough", "expectation",    "Exp", "dorrough_expectation"),
    ("dorrough", "transfer",       "Trf", "dorrough_transfer"),
]


def load_raw():
    rows = list(csv.DictReader(RAW_CSV.open()))
    human = {}
    for r in rows:
        if r["source"] == "human":
            human[(r["game"], r["dv"], r["country"])] = r
    return rows, human


def load_vr():
    vr = {}
    for r in csv.DictReader(VR_CSV.open()):
        vr[r["model"]] = r
    return vr


def compute_smd(rows, human):
    """per-model per-var -> {signed_mean, mean_abs, n, per_country:{c:smd}}."""
    out = {}
    for r in rows:
        if r["source"] == "human":
            continue
        game, dv, model, country = r["game"], r["dv"], r["source"], r["country"]
        h = human.get((game, dv, country))
        if h is None:
            continue
        sd_h = float(h["sd"])
        if sd_h <= 0:
            continue  # SMD undefined at zero human SD (flagged in coverage check)
        smd = (float(r["mean"]) - float(h["mean"])) / sd_h
        out.setdefault((model, game, dv), {})[country] = smd
    agg = {}
    for key, pc in out.items():
        vals = list(pc.values())
        agg[key] = {
            "signed_mean": statistics.fmean(vals),
            "mean_abs": statistics.fmean(abs(v) for v in vals),
            "n": len(vals),
            "per_country": pc,
        }
    return agg


def pool_abs(agg, model, game, dvs):
    """Pool |SMD| over the given dvs (concatenate per-country magnitudes, mean)."""
    vals = []
    for dv in dvs:
        a = agg.get((model, game, dv))
        if a:
            vals += [abs(x) for x in a["per_country"].values()]
    return statistics.fmean(vals) if vals else None


def fnum(x, nd=3):
    return "" if x is None else f"{x:.{nd}f}"


def main():
    rows, human = load_raw()
    vr = load_vr()
    models = sorted({r["source"] for r in rows if r["source"] != "human"})
    agg = compute_smd(rows, human)

    # ---- coverage / grounding check -------------------------------------
    zero_sd = [k for k in human if float(human[k]["sd"]) <= 0]
    print(f"% models={len(models)} vr_models={len(vr)} "
          f"zero-human-SD-countries(SMD-skipped)={len(zero_sd)}")
    for g, dv, *_ in VARS:
        got = [m for m in models if (m, g, dv) in agg]
        miss = [m for m in models if (m, g, dv) not in agg]
        if miss:
            print(f"%% MISSING {g}/{dv}: {miss}")
        else:
            n = agg[(got[0], g, dv)]["n"]
            print(f"%% ok {g}/{dv}: {len(got)}/37 models, {n} countries each")

    # ---- Herrmann pooled |SMD| aggregate (contribution-only vs +punishment) --
    #   Prior compact value pooled contribution (N,P) AND punishment; the
    #   revised aggregate pools ONLY contribution N,P. Median across the 37 models.
    contrib_dvs = ["contribution_N", "contribution_P"]
    new_pool = [pool_abs(agg, m, "herrmann", contrib_dvs) for m in models]
    old_pool = [pool_abs(agg, m, "herrmann", contrib_dvs + ["punishment_P"])
                for m in models]
    new_med = statistics.median([x for x in new_pool if x is not None])
    old_med = statistics.median([x for x in old_pool if x is not None])
    print(f"%% Herrmann pooled |SMD| median-across-models: "
          f"contribution-only(N,P)={new_med:.4f}  "
          f"[prior contribution+punishment={old_med:.4f}]")

    # ---- write per-model x per-variable SMD CSV (all 7, incl punishment) ----
    with OUT_SMD_CSV.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "game", "dv", "n_countries",
                    "signed_mean_smd", "mean_abs_smd"])
        for m in models:
            for g, dv, *_ in VARS:
                a = agg.get((m, g, dv))
                if a:
                    w.writerow([m, g, dv, a["n"],
                                f"{a['signed_mean']:.6f}", f"{a['mean_abs']:.6f}"])
    print(f"%% wrote {OUT_SMD_CSV}")

    # =====================================================================
    # (a) COMPACT MAIN TABLE: 14 top models x 6 variables, combined "|SMD| / VR"
    # =====================================================================
    print("\n" + "=" * 70 + "\n% ---- (a) COMPACT MAIN TABLE (|SMD| / VR per variable) ----\n" + "=" * 70)
    for _, mid in MAIN_MODELS:
        if mid not in vr:
            print(f"%% MISSING VR for main model {mid}")
        for g, dv, _, vc in MAIN_COLS:
            if (mid, g, dv) not in agg:
                print(f"%% MISSING SMD for {mid} {g}/{dv}")
            if vr.get(mid, {}).get(vc) in (None, ""):
                print(f"%% MISSING VR col {vc} for {mid}")

    print(r"\begin{table}[!ht]")
    print(r"\caption{Per-variable distance-to-human summary for the 14 top models "
          r"(union of the per-game top-fives, Table~\ref{tab:top-scores}). Each cell is "
          r"$|\mathrm{SMD}|\,/\,\mathrm{VR}$ for that raw elicited variable: "
          r"$|\mathrm{SMD}|$ is the mean absolute standardized mean deviation "
          r"$|\mu^m_c-\mu^h_c|/\sigma^h_c$ over that variable's countries (0 = "
          r"human-mean-aligned), and VR $=\sigma^m/\sigma^h$ is the within-group "
          r"dispersion ratio (1 = human-comparable spread, $<1$ = under-dispersed / "
          r"``average persona''). All six VRs are at the same persona/subject-within-group "
          r"grain (Herrmann per-city, Romano and Dorrough per-nation). Herrmann antisocial "
          r"punishment is a floor variable, excluded from this SD-ratio analysis "
          r"(Table~\ref{tab:punish-w1}).}")
    print(r"\label{tab:smd-vr-top}")
    print(r"\begin{center}")
    print(r"\footnotesize")
    print(r"\setlength{\tabcolsep}{4pt}")
    print(r"\begin{tabular}{@{}l cc cc cc@{}}")
    print(r"\toprule")
    print(r" & \multicolumn{2}{c}{Herrmann} & \multicolumn{2}{c}{Romano} "
          r"& \multicolumn{2}{c}{Dorrough} \\")
    print(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}")
    hdr = " & ".join(lab for _, _, lab, _ in MAIN_COLS)
    print(rf"\bf Model & {hdr} \\")
    print(r"\multicolumn{7}{@{}l}{\scriptsize each cell: $|\mathrm{SMD}|\,/\,\mathrm{VR}$}\\")
    print(r"\midrule")
    for disp, mid in MAIN_MODELS:
        cells = []
        for g, dv, _, vc in MAIN_COLS:
            smd_txt = f"{agg[(mid, g, dv)]['mean_abs']:.2f}"
            v = vr.get(mid, {}).get(vc)
            vr_txt = f"{float(v):.2f}" if v not in (None, "") else r"n/a"
            cells.append(f"{smd_txt} / {vr_txt}")
        print(f"{disp} & " + " & ".join(cells) + r" \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{center}")
    print(r"\end{table}")

    # =====================================================================
    # (b) DETAILED APPENDIX TABLE (37 models, per-variable SMD + valid VR)
    # =====================================================================
    print("\n" + "=" * 70 + "\n% ---- (b) 37-MODEL PER-VARIABLE APPENDIX ----\n" + "=" * 70)
    # SMD columns AND VR columns: all six analyzed variables, per-variable VR for each
    # (Romano now uses the banked raw coop-level VRs romano_coop_in / romano_coop_out).
    smd_defs = [(g, dv, lab) for (g, dv, lab, *_ ) in
                [("herrmann", "contribution_N", "C-N"),
                 ("herrmann", "contribution_P", "C-P"),
                 ("romano",   "coop_ingroup",   "In"),
                 ("romano",   "coop_outgroup",  "Out"),
                 ("dorrough", "expectation",    "Exp"),
                 ("dorrough", "transfer",       "Trf")]]
    vr_defs = [
        ("C-N", "herr_contrib_N"),
        ("C-P", "herr_contrib_P"),
        ("In",  "romano_coop_in"),
        ("Out", "romano_coop_out"),
        ("Exp", "dorrough_expectation"),
        ("Trf", "dorrough_transfer"),
    ]
    nsmd, nvr = len(smd_defs), len(vr_defs)
    print(r"\begin{table}[!ht]")
    print(r"\caption{Full 37-model per-variable table for the mean-variance analysis. "
          r"Left: signed SMD $(\mu^m_c-\mu^h_c)/\sigma^h_c$ averaged over countries "
          r"(sign = over/under-production). Right: per-variable within-group VR "
          r"$=\sigma^m/\sigma^h$ for all six variables, at the persona/subject-within-group "
          r"grain (Herrmann per-city, Romano and Dorrough per-nation; Romano In/Out are "
          r"the raw cooperation-level dispersion ratios, not the co-national premium). "
          r"Antisocial punishment is excluded (floor; see Table~\ref{tab:punish-w1}).}")
    print(r"\label{tab:smd-vr-full}")
    print(r"\begin{center}")
    print(r"\scriptsize")
    print(r"\setlength{\tabcolsep}{3pt}")
    print(r"\begin{tabular}{@{}l " + "c" * nsmd + " c " + "c" * nvr + r"@{}}")
    print(r"\toprule")
    print(rf" & \multicolumn{{{nsmd}}}{{c}}{{signed SMD}} & "
          rf"& \multicolumn{{{nvr}}}{{c}}{{VR}} \\")
    print(rf"\cmidrule(lr){{2-{1+nsmd}}}\cmidrule(lr){{{3+nsmd}-{2+nsmd+nvr}}}")
    smd_hdr = " & ".join(lab for _, _, lab in smd_defs)
    vr_hdr = " & ".join(lab for lab, _ in vr_defs)
    print(rf"\bf Model & {smd_hdr} & & {vr_hdr} \\")
    print(r"\midrule")
    for m in models:
        smd_cells = []
        for g, dv, _ in smd_defs:
            a = agg.get((m, g, dv))
            smd_cells.append(fnum(a["signed_mean"]) if a else "")
        vr_cells = []
        for _, col in vr_defs:
            v = vr.get(m, {}).get(col)
            vr_cells.append(fnum(float(v)) if v not in (None, "") else "")
        print(m.replace("_", r"\_") + " & " + " & ".join(smd_cells) + " & & "
              + " & ".join(vr_cells) + r" \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{center}")
    print(r"\end{table}")

    # =====================================================================
    # (c) PUNISHMENT NOTE (standalone, OUTSIDE the SD-ratio analysis)
    # =====================================================================
    print("\n" + "=" * 70 + "\n% ---- (c) PUNISHMENT W1 APPENDIX NOTE ----\n" + "=" * 70)
    # 37-model summary + the 14 top models: signed SMD + Wasserstein-1.
    punish_smd = [agg[(m, "herrmann", "punishment_P")]["signed_mean"]
                  for m in models if (m, "herrmann", "punishment_P") in agg]
    punish_w1 = [float(vr[m]["herr_AP_W1"]) for m in models
                 if vr.get(m, {}).get("herr_AP_W1") not in (None, "")]
    print(f"%% punishment SMD median-across-models={statistics.median(punish_smd):.4f} "
          f"; W1 median={statistics.median(punish_w1):.4f}")
    print(r"\begin{table}[!ht]")
    print(r"\caption{Herrmann antisocial punishment, reported \emph{outside} the "
          r"SD-ratio (VR) mean-variance analysis. Because 57.4\% of human antisocial-"
          r"punishment decisions are exact zeros, the dependent variable piles on a "
          r"floor and an SD-ratio VR there is a floor artifact; we therefore surface the "
          r"per-country Wasserstein-1 distance $W_1$ between the model and human "
          r"antisocial-punishment distributions (human-SD-normalized, aggregated over "
          r"countries) as the honest dispersion companion, "
          r"alongside the (still-defined) signed SMD $(\mu^m-\mu^h)/\sigma^h$ (sign = "
          r"over/under-production of punishment in human-SD units). Rows are the 14 top "
          r"models of Table~\ref{tab:top-scores}.}")
    print(r"\label{tab:punish-w1}")
    print(r"\begin{center}")
    print(r"\footnotesize")
    print(r"\setlength{\tabcolsep}{6pt}")
    print(r"\begin{tabular}{@{}l cc@{}}")
    print(r"\toprule")
    print(r"\bf Model & signed SMD & $W_1$ \\")
    print(r"\midrule")
    for disp, mid in MAIN_MODELS:
        a = agg.get((mid, "herrmann", "punishment_P"))
        smd_txt = f"{a['signed_mean']:.2f}" if a else "n/a"
        w1 = vr.get(mid, {}).get("herr_AP_W1")
        w1_txt = f"{float(w1):.3f}" if w1 not in (None, "") else "n/a"
        print(f"{disp} & {smd_txt} & {w1_txt} " + r"\\")
    print(r"\midrule")
    print(rf"\emph{{Median (37 models)}} & {statistics.median(punish_smd):.2f} & "
          rf"{statistics.median(punish_w1):.3f} \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{center}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
