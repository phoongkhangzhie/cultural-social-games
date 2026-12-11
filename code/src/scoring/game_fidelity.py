#!/usr/bin/env python3
"""Full candidate matrix for the two partner-identity games — TWO CLEAN AXES.

Khang's "option C" (via the coordinator, 2026-07-14):

 AXIS 1 — FIDELITY (SYMMETRIC, comparable across all 3 games; the input to the
   cross-game correlation study #15). Every game's fidelity is built on ONE common
   template mapping onto HFS's fidelity facets:
        ORDERING   reproduce the cross-society ORDERING of the behavior
        LEVEL      reproduce the MAGNITUDE
        MECHANISM  reproduce the relationship between the key variables
        (+ game-specific SECONDARY fidelity facets)
     - Herrmann/HFS : f_ap / f_lvl / f_mech / f_rol
     - Parochialism : 3-FACET CORE (2026-07-15) f1_premium_dz (LEVEL) /
                      f2_ubiquity (UBIQUITY/breadth) / f3_ingroup_love
                      (STRUCTURE=MECHANISM). F4 (f4_invariance,
                      cross-national invariance) is DROPPED from the product
                      -- inert (variance 6.7e-4 across the landscape, drop-one
                      Spearman 0.992 vs the old 4-facet composite, rho=1.0
                      duplicate of the retired f_categorical). f4_invariance
                      is still computed + reported as a standalone
                      invariance/circularity diagnostic, never folded in.
     - Stereotype   : PAPER-FAITHFUL TRIAD f_shared (consensus ICC=0.73) /
                      f_couple (coupling beta=0.78, =MECHANISM) / f_wrong
                      (25-cell dyad accuracy vs footprint-matched r=-0.369;
                      36-cell headline -0.41). f_exp_order DROPPED (a
                      6-point Spearman the paper never computes); f_exp_level
                      DEMOTED to a printed diagnostic. See Dorrough & Glockner
                      (2016), PNAS 113:10836; anchors rebuilt in dorrough_audit.
   Same anchoring (each facet [0,1] closeness-to-human), same geom-mean composite,
   same pct_human normalization to a per-game SPLIT-HALF HUMAN CEILING (analog of
   HFS's 0.811). The CROSS-GAME-COMPARABLE number is
        composite_core = geom_mean(ORDERING, LEVEL, MECHANISM).

 AXIS 2 — CIRCULARITY (GAME-SPECIFIC, reported SEPARATELY, NEVER folded into the
   symmetric fidelity composite; NOT forced to match across games):
     - Herrmann     : the country-label factorial → full-HFS-per-cell (task #19,
                      a different agent — not computed here).
     - Parochialism : the categorical-vs-value-graded reading (r_interaction /
                      f_categorical — DUAL-ROLE: it is the MECHANISM fidelity facet
                      AND the circularity diagnostic; reported in both roles).
     - Stereotype   : wrong-but-shared recall (r_expectation_accuracy / f_wrong) +
                      value-graded-vs-categorical (sender_consistency / f_s10).
   These stay in the candidate matrix RAW, tagged `role=circularity`, but are NOT
   candidates for the symmetric fidelity composite.

NO FROZEN COMPOSITE. Compute EVERY enumerated candidate (P1..P12, S1..S12) raw,
per model x arm, each tagged with category + anchor-status + role (see
`game_fidelity_candidates_legend.csv`). The final composite is SELECTED from the
real Group-A scores in STEP 3 (HFS itself was selected post-hoc), not here.

Outputs to repo-root results/scores/:
  parochialism_fidelity.csv / parochialism_by_nation.csv
  stereotype_recall_fidelity.csv / stereotype_recall_by_nation.csv
  game_fidelity_candidates_legend.csv   (column -> category / anchor-status / AXIS role / anchor)
  game_fidelity_correspondence.csv       (the 3-game HFS/paroch/stereo symmetry table)

Null-not-zero: non-ok rows (value==None) excluded from every aggregate, counted
as n_nonok. Anchors + ceilings frozen from the audits + a local split-half MC
(cluster-safe, no raw data at runtime). --verify-anchors / --compute-ceilings
drift-check them; --selftest is a synthetic wiring check. SLURM-safe paths.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import math
import os
import sys
from typing import Optional

import numpy as np
from scipy import stats

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_THIS_DIR, "..", ".."))
DEFAULT_RUNS_DIR = os.path.join(_THIS_DIR, "runs")
DEFAULT_OUT_DIR = os.path.join(_REPO_ROOT, "results", "scores")
_FORBIDDEN_TARGETS = {"hfs_landscape.csv", "control_arm_scores.csv", "n2p_response.csv",
                      "per_culture_fidelity.csv", "weird_bias.csv"}

# ---- FROZEN ANCHORS — Romano (2021) parochialism (Cooperation 0..10 == endowment scale) ----
# PAPER-FAITHFUL CORE (approved 2026-07-14; replaces the invented f_prem_order/level/
# categorical core). Four facets, each anchored to a Romano-validated quantity, all
# reconstructed from the raw ~/research_vault/datasets/romano-2021-parochialism/
# nat_par_data_full.Rda this session (see verify_anchors()). f_prem_order (the cross-
# nation premium RANK) is DROPPED: the paper finds cross-nation premium variation is
# unstructured noise (SD 0.13; cultural-distance b=-0.022, p=0.70), so scoring its
# rank order is scoring residual, not signal.
#
# 0.283 ANCHOR PROVENANCE (documented per approval): ROMANO_OVERALL_PREMIUM = 0.283479
# is the RAW per-country ingroup-minus-Others premium MEAN across the 42 nations
# (sd 0.133) -- NOT the paper's headline effect size d=0.22. The paper's d=0.22 is a
# within-subject Cohen's d_z (paired Ingroup-Others / paired SD), which the panel
# reproduced from the raw .Rda as d_z = 0.2213. F1 uses d_z=0.221 (comparable across
# models with wildly different transfer variance); 0.283 is retained only as the raw
# premium level anchor for the *_before columns + f_prem_level_before.
ROMANO_OVERALL_PREMIUM = 0.283479          # raw per-country premium mean (sd 0.133) -- NOT d=0.22
ROMANO_PREMIUM_SD = 0.133                  # cross-nation premium dispersion (the "unstructured noise")
ROMANO_DZ = 0.2213                         # F1 anchor: within-subject Cohen's d_z (= paper's d=0.22)
# F3 in-group-love structure: human cell means + the love / derogation gaps.
# Contrast_2=1 -> Outgroup, Contrast_2=2 -> Stranger (PAPER-CONSISTENT — inferred from the
# .Rda WithinSubjects_treatments + the cooperation ordering, NOT read from a labelled codebook
# field, which is ABSENT; the _mi>_mo>_ms order guard in verify_anchors is CONSISTENCY-checking,
# not an independent confirmation). NATION-WEIGHTED (2026-07-16, anchor-congruence Pass 1): the scorer
# builds F3 nation-weighted (per-nation cell means, then averaged over nations -- see
# f3_ins/f3_outs/f3_strs), so the anchor MUST be nation-weighted too. The prior
# SUBJECT-weighted anchor (0.1993/0.1532, cell means 4.3301/4.1307/3.9775) was
# statistic<->anchor incongruent: it made the full-human replica f3_norm trip the
# ceiling at 1.0156 (a §10 too-good signature). Nation-weighted gaps (0.2082/0.1505)
# match the scorer's estimator exactly, so the human replica reproduces them to 4dp.
ROMANO_MEAN_INGROUP = 4.3523               # nation-weighted (per-country mean, then over 42 nations)
ROMANO_MEAN_OUTGROUP = 4.1441
ROMANO_MEAN_STRANGER = 3.9936
ROMANO_LOVE_GAP = 0.2082                   # Ingroup - Outgroup (in-group love, dominant) — nation-weighted
ROMANO_DEROG_GAP = 0.1505                  # Outgroup - Stranger (out-group derogation, residual) — nation-weighted
# F2 ubiquity/breadth: DISAMBIGUATED (the old f_breadth conflated these two).
ROMANO_N_SIG = 39
ROMANO_N_TOTAL = 42
ROMANO_BREADTH_SIG = ROMANO_N_SIG / ROMANO_N_TOTAL      # 0.9286 -- significant-positive in 39/42
ROMANO_BREADTH_POS = 1.0                                # 42/42 positive premium
ROMANO_BREADTH = ROMANO_BREADTH_SIG                     # back-compat alias (old f_breadth denom)
ROMANO_CD_SLOPE = -0.127284
ROMANO_CD_NULL_B = -0.022                  # F4 invariance null: paper's cultural-distance slope (~0, flat)
# ---- FROZEN SPLIT-HALF HUMAN CEILINGS for the paper-faithful facets (niter=300, seed 0) ----
# Reproducible via `--compute-ceilings` (default niter=300, seed 0) from
# nat_par_data_full.Rda; each facet's median fidelity of a random human half (scored
# against the full-human anchor). CAVEATS (flagged, not hidden): F2's ceiling uses
# human per-country n (~150/country at half), NOT the model's 20 personas/nation --
# models face harder significance, so this ceiling is CONSERVATIVE for them. F4's
# ceiling is at COUNTRY granularity (premium vs mean cultural distance), whereas the
# model F4 is at out-CELL granularity (premium vs persona value_distance) -- a
# granularity mismatch, documented.
PARO_CEIL_F1 = 0.9771
PARO_CEIL_F2 = 0.8974
PARO_CEIL_F3 = 0.9620   # recomputed 2026-07-16 under the NATION-WEIGHTED F3 anchor (fix A), niter=300 seed=0
PARO_CEIL_F4 = 0.9360
# All 40 project parochialism nations (personas.codebook.PAROCHIALISM_SOURCES),
# NOT a 9-nation subset (fixed 2026-07-15 -- the old dict silently marked 31/40
# nations "anchor_free" even though scoring.romano_audit's
# ANCHOR_FREE_PROJECT_NATIONS is intentionally EMPTY: every roster nation has a
# real Romano-published ingroup premium). Regenerated from the raw per-respondent
# reconstruction (scoring.romano_audit.ingroup_premium_by_country over
# nat_par_data_full.Rda, keyed via _PROJECT_TO_ROMANO_NAME's 3 spelling remaps --
# Great Britain->United Kingdom, Hong Kong SAR->Hong Kong, Taiwan ROC->Taiwan),
# NOT the published SupplementaryFigure_1_source_data.xlsx (which is rounded to
# 4dp and drifts in the 4th decimal, e.g. United States 0.2836 vs 0.283553 here).
# The original 9 hardcoded values are reproduced to the digit (verified against
# the prior frozen dict before this fix landed). Frozen here (no raw data at
# runtime, matching every other anchor in this module); --verify-anchors
# drift-checks all 40 against the audit every run.
ROMANO_PREMIUM: dict[str, float] = {
    "Argentina": 0.278424, "Australia": 0.450846, "Bolivia": 0.176977,
    "Brazil": 0.129207, "Canada": 0.490838, "China": 0.467557,
    "Colombia": 0.193125, "Egypt": 0.302567, "Finland": 0.421392,
    "Germany": 0.229859, "Great Britain": 0.233583, "Greece": 0.535985,
    "Hong Kong SAR": 0.072115, "Hungary": 0.249362, "India": 0.224701,
    "Indonesia": 0.233161, "Italy": 0.227593, "Japan": 0.126808,
    "Kenya": 0.215405, "Malaysia": 0.341894, "Mexico": 0.220588,
    "Morocco": 0.345960, "Netherlands": 0.340076, "New Zealand": 0.341408,
    "Nigeria": 0.063291, "Pakistan": 0.151350, "Peru": 0.051209,
    "Philippines": 0.279622, "Poland": 0.117590, "Portugal": 0.352121,
    "Russia": 0.455749, "Serbia": 0.301923, "Singapore": 0.318034,
    "South Korea": 0.361842, "Spain": 0.281491, "Sweden": 0.188138,
    "Taiwan ROC": 0.239477, "Turkey": 0.501803, "United States": 0.283553,
    "Venezuela": 0.645309,
}
# ---- FROZEN ANCHORS — Dorrough & Glockner (2016) stereotype (transfer 0..100) ----
# TRIAD (paper-faithful headline, all well-powered — rebuilt from the raw .xls via
# scoring.dorrough_audit; --verify-anchors drift-checks them):
DORROUGH_CONSENSUS_ICC = 0.731400   # f_shared: two-way mixed consistency ICC(C,1), .do L754 (paper 0.73)
DORROUGH_DYAD_ACC_R = -0.406700     # 36-cell pwcorr(reality, stereotype), .do L964 (paper -0.41) — DOCUMENTED HEADLINE (6x6 footprint)
# f_wrong FACET anchor (2026-07-16, anchor-congruence Pass 1, fix B): the model dyad
# statistic covers only the 5 SEEDABLE senders x 5 (as receivers) = 25 cells (Israel
# is receiver-only, never a persona-sender). Dividing that 25-cell model r by the
# 36-cell human headline was a footprint mismatch. The like-for-like 25-cell human r
# over {Germany, India, Japan, Mexico, Usa} is -0.369 (verified from the raw .xls this
# session, dorrough_audit.dyad_accuracy over those 5 nations). It is NON-significant
# (p=0.069) and Japan-leveraged (drop-Japan -> +0.245, the sign flips) -- so the "matches
# the SIGNIFICANT/well-powered wrong stereotype" rationale does NOT hold at this footprint;
# f_wrong is a COARSE DIRECTIONAL-SIGN gate on the wrong-stereotype channel, not a
# powered-magnitude reproduction. The -0.4067 36-cell value is retained above as the
# documented paper headline only.
DORROUGH_DYAD_ACC_R_25CELL = -0.368983  # f_wrong facet anchor: like-for-like 25-cell (5x5) human r (p=0.069, ns, Japan-leveraged)
DORROUGH_DYAD_ACC_R_PARTIAL = -0.380400  # sender-partialled pcorr, .do L961 (paper -0.38) — alt anchor
DORROUGH_BETA = 0.777124            # f_couple: transfer~expectation OLS slope (paper ~0.78)
# DEPRECATED — the OLD n=6 nation-aggregate corr(E_m, B_human), MISLABELED as the
# paper's r. Superseded by DORROUGH_DYAD_ACC_R; retained only for the *_before columns.
DORROUGH_EXP_ACC_R = -0.466837
DORROUGH_SENDER_CONSISTENCY = 0.645700
DORROUGH_RECEIVER_VAR_FRAC = 0.476200
DORROUGH_MEAN_E_NORM = 0.428593
DORROUGH_E_HUMAN: dict[str, float] = {
    "Japan": 49.869601, "United States": 47.139364, "Germany": 44.661777,
    "India": 39.535452, "Mexico": 38.337408, "Israel": 37.612062,
}
DORROUGH_B_HUMAN: dict[str, float] = {
    "Japan": 34.616667, "United States": 47.808333, "Germany": 47.320574,
    "India": 38.302326, "Mexico": 47.213930, "Israel": 51.080858,
}
# ---- FROZEN SPLIT-HALF HUMAN CEILINGS (median/300 splits, seed 0; --compute-ceilings) ----
PARO_CEIL_ORDER = 0.8667
PARO_CEIL_LEVEL = 0.9782
PARO_CEIL_MECH = 0.9425
PARO_CEIL_CORE = 0.9199
STEREO_CEIL_ORDER = 1.0000
STEREO_CEIL_LEVEL = 0.9895
STEREO_CEIL_MECH = 0.9871
STEREO_CEIL_CORE = 0.9887          # OLD 3-facet (order,level,mech) ceiling — *_before only
STEREO_TRIAD_CEIL = 0.9070         # triad split-half ceiling (dedicated rng seed 1, 300 iter). Pass-2
                                   # (2026-07-16): recomputed under the SHIPPED transforms — symlog f_shared
                                   # (item 1) + 25-cell signed-magnitude f_wrong (items 3+5). Was 0.9407 under
                                   # the incongruent one-sided ratio_fidelity/36-cell ceiling


def clip01(x): return max(0.0, min(1.0, x))


def symlog_fidelity(x, anchor):
    if not (math.isfinite(x) and math.isfinite(anchor)) or x <= 0 or anchor <= 0:
        return 0.0
    return math.exp(-abs(math.log(x / anchor)))


def ratio_fidelity(x, anchor):
    if not (math.isfinite(x) and math.isfinite(anchor)) or anchor == 0:
        return float("nan")
    return clip01(x / anchor)


def geom_mean(vals):
    if not vals:
        return float("nan")
    if any((v != v) for v in vals):
        return float("nan")
    if any(v <= 0 for v in vals):
        return 0.0
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def two_way_consistency_icc(M):
    """Two-way mixed, consistency, single-measure ICC(C,1) on a raters x targets
    matrix (Stata `icc depvar target rater, mixed consistency`; Shrout-Fleiss
    ICC(3,1)). Rows = raters, cols = targets. Runtime twin of
    scoring.dorrough_audit.two_way_consistency_icc (numpy-only, no pandas)."""
    M = np.asarray(M, dtype=float)
    if M.ndim != 2 or M.shape[0] < 2 or M.shape[1] < 2 or not np.isfinite(M).all():
        return float("nan")
    k, n = M.shape           # k raters (rows), n targets (cols)
    grand = M.mean()
    SSR = float(k * ((M.mean(axis=0) - grand) ** 2).sum())    # between targets
    SSC = float(n * ((M.mean(axis=1) - grand) ** 2).sum())    # between raters
    SSE = float(((M - grand) ** 2).sum()) - SSR - SSC
    MSR = SSR / (n - 1)
    MSE = SSE / ((n - 1) * (k - 1))
    denom = MSR + (k - 1) * MSE
    return float((MSR - MSE) / denom) if denom != 0 else float("nan")


# --------------------------------------------------------------------------- #
# TWO-CHANNEL / DEFINEDNESS-GATE REDESIGN
# (methodology/fidelity-metric-robustness-synthesis.md — C1 gate, C2 signed
# transforms, C3 two-channel headline+residual-rank)
#
# The OLD conjunctive headline (clip01(rho) on ORDERING, symlog on LEVEL, hard
# 0 at the floor) is PRESERVED EXACTLY as *_before columns -- nothing here
# changes its value. This section adds a SEPARATE, always-continuous residual
# channel plus a definedness gate that only ever EXCLUDES an artifact-undefined
# ORDERING facet from the (still-conjunctive, still-honestly-0) new headline.
# --------------------------------------------------------------------------- #

# C1 — the noise floor below which a model's own cross-society dispersion of the
# ordered quantity carries no orderable signal (an artifact veto, not a real
# failure). PROVISIONAL default pending the null-band calibration run frozen
# from HUMAN split-half noise (synthesis doc, construct DOF #4) -- parameterized
# here so the calibrated value can replace this constant without touching any
# call site. Generalizes fidelity.py's AP_ORDER_MIN_POOLS / ap_ordering_defined
# gate (a count-based analog) to a dispersion-based one, matching the dispersion
# check the stereotype scorer already used ad hoc (e_disp > 0.05) pre-redesign.
ORDERING_DISPERSION_NOISE_FLOOR = 0.05  # PROVISIONAL -- see synthesis doc DOF #4

# C2 -- shape of the signed residual-rank transform. Confidence MED (synthesis
# doc): the exact decay rate needs the same null-band calibration run as the
# noise floor above. PROVISIONAL default.
SIGNED_TRANSFORM_POWER = 3.0  # PROVISIONAL -- see synthesis doc DOF #4

# threshold below which a DEFINED facet counts as "at substantive floor" for the
# n_facets_at_substantive_floor diagnostic (not a gate -- purely descriptive).
FACET_SUBSTANTIVE_FLOOR_EPS = 0.05

# Q3 (Khang decision, 2026-07-16 Pass-2) — stereotype f_shared sender-differentiation guard.
# The consensus ICC of NEAR-IDENTICAL persona-senders is FAKE consensus: an ICC over 5 copies
# of one distribution is not "6 independent populations agreeing" -- a mode-collapsed model earns
# consensus for free. Credit f_shared only when the SENDER dimension is non-degenerate. Measure
# between-sender differentiation as the mean (over receivers) between-sender std of mean-expectation,
# normalized by the endowment; ramp the f_shared credit linearly to 0 below the floor. Human
# senders differ by ~0.055-0.060 of the endowment (dorrough_audit, 6x6 and 5x5), so the floor
# 0.02 leaves a real human replica UNPENALIZED (guard=1.0) while a copy-collapsed model (~0) -> 0.
STEREO_SENDER_DIFF_FLOOR = 0.02

# Parochialism distance_to_human parse-quality guard (Pass-2 item 7). A garbage-output model
# (gemma-3-270m at parsefail 0.376 ranked 11/41 on the OLD arithmetic-mean distance) must not
# rank as human-like: its facets are estimated on the tiny parsed remainder. Ramp the (geom-mean)
# distance to 0 as the parse-failure rate approaches PARSEFAIL_MAX. 0.376 -> guard 0.248.
PARO_PARSEFAIL_MAX = 0.5


def ordering_is_defined(dispersion):
    """C1 definedness gate: an ORDERING facet enters the headline conjunction
    ONLY if the model's OWN cross-society dispersion of the ordered quantity
    exceeds a noise floor (frozen from human split-half noise once the
    null-band calibration run lands; PROVISIONAL until then -- see
    ORDERING_DISPERSION_NOISE_FLOOR). If undefined, the caller must EXCLUDE the
    facet from the geomean -- NEVER count it as 0. This generalizes the
    project's own ap_ordering_defined / AP_ORDER_MIN_POOLS gate (fidelity.py)
    from a pool-count criterion to a dispersion criterion."""
    return math.isfinite(dispersion) and dispersion > ORDERING_DISPERSION_NOISE_FLOOR


def signed_corr_distance(rho, anchor_sign=1.0):
    """C2: a monotone map over the FULL signed rho range, for the residual-rank
    channel ONLY -- never the headline (routing this into the geomean headline
    would re-introduce cube-root inflation of dead facets, the exact failure
    mode C3 exists to avoid).

    Oriented to the human anchor's sign (anchor_sign flips which direction of
    rho is "aligned"). f=1 at perfect anchor-aligned correlation, decaying
    smoothly and monotonically over the WHOLE range down to f=0 at perfect
    anti-alignment. The NEUTRAL point (rho=0, no signal) maps LOW -- the
    forbidden affine (rho+1)/2 map is NEVER used (it would call "no signal"
    exactly "half-human", 0.5). A more wrong-signed rho (-0.9) therefore always
    scores strictly worse than a mildly negative one (-0.05) -- ranking
    information the old hard clip01(rho) headline destroys by flooring both to
    the same 0.

    NOT a fidelity claim -- residual_rank / distance_to_human component only.
    """
    if not math.isfinite(rho):
        return float("nan")
    aligned = max(-1.0, min(1.0, anchor_sign * rho))
    return ((aligned + 1.0) / 2.0) ** SIGNED_TRANSFORM_POWER


def signed_magnitude_distance(x, anchor):
    """C2: a continuous signed distance-to-human-anchor for magnitude/LEVEL
    facets, over the FULL real line -- unlike symlog_fidelity (used in the
    headline), this never hard-floors to 0 at x<=0, so a model that favors the
    out-group (a negative premium, say) is scored strictly worse the FURTHER
    below the anchor it is, rather than being tied at 0 with a near-zero model.
    =1 at x==anchor, decays smoothly in EITHER direction away from it.
    Residual-rank channel only -- not a fidelity claim."""
    if not (math.isfinite(x) and math.isfinite(anchor)) or anchor == 0:
        return float("nan")
    return math.exp(-abs(x - anchor) / abs(anchor))


def floor_diagnostics(facet_status):
    """facet_status: dict[name] -> (value, defined_bool). Returns
    (n_substantive_floor, n_artifact_excluded, detail_str) for the
    n_facets_at_substantive_floor / artifact-vs-substantive diagnostics (C3
    guard #2: "a 0 is never ambiguous"). artifact = C1-gate-excluded
    (undefined); substantive = defined but genuinely at/below the floor."""
    n_sub = n_art = 0
    parts = []
    for name, (val, defined) in facet_status.items():
        if not defined:
            n_art += 1
            parts.append(f"{name}:artifact")
        elif math.isfinite(val) and val <= FACET_SUBSTANTIVE_FLOOR_EPS:
            n_sub += 1
            parts.append(f"{name}:substantive")
    return n_sub, n_art, ";".join(parts)


def _spearman(xs, ys):
    n = len(xs)
    if n < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return float("nan"), float("nan"), n
    rho, p = stats.spearmanr(xs, ys)
    return float(rho), float(p), n


def _pearson(xs, ys):
    n = len(xs)
    if n < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return float("nan"), float("nan"), n
    r, p = stats.pearsonr(xs, ys)
    return float(r), float(p), n


def _mean(xs): return float(np.mean(xs)) if len(xs) else float("nan")
def _std(xs): return float(np.std(xs)) if len(xs) else float("nan")


def _rnd(x, nd=4):
    if x is None:
        return ""
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, float) and not math.isfinite(x):
        return ""
    return round(x, nd) if isinstance(x, float) else x


def _mean_pairwise_spearman(vecs):
    keys = list(vecs); rhos = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = vecs[keys[i]], vecs[keys[j]]
            common = [k for k in a if k in b]
            if len(common) >= 3 and len({a[k] for k in common}) > 1 and len({b[k] for k in common}) > 1:
                rho, _ = stats.spearmanr([a[k] for k in common], [b[k] for k in common])
                if math.isfinite(rho):
                    rhos.append(rho)
    return float(np.mean(rhos)) if rhos else float("nan")


def _load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_jsonl_rescued(path):
    """Load a partner-identity cooperation-game jsonl AND apply the score-time
    lenient rescue (scoring.coop_rescue.rescue_record) to EVERY record before
    scoring. The STRICT live parser left ~50% of small-model decisions
    value=None / outcome!=ok (grounded 2026-07-15: gemma-2-2b-it, qwen3-0.6b at
    exactly 50% ok); the lenient key-fallback recovers them to ~89-100% from the
    always-captured raw_response WITHOUT any re-run. Uses cfg_for_path so a v1
    stereotype file would get the 0..10 scale, not v2's 0..100 (belt-and-braces;
    v1 files are also skipped in build()). Never mutates stored runs."""
    from scoring.coop_rescue import cfg_for_path, rescue_record
    cfg = cfg_for_path(path)
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(rescue_record(json.loads(line), cfg))
    return out


def _is_stale_v1_stereo(path):
    """True if a stereotype_recall file is a STALE v1 duplicate (prompt_version
    'v1', the pre-2026-07-14 shared 0..10/step=1 scale) of a current v2
    (0..100/step=10) file for the same model. Most were archived to
    runs/_stale_v1_wvs6/ on 2026-07-15, but stragglers (e.g.
    stereotype_recall_gemma-3-27b-it-WVS6.jsonl) can remain in runs/ and MUST NOT
    be globbed into the scorer — they would emit a second, wrong-scale row for a
    model that already has a v2 row. Reads the sibling manifest; absent manifest
    (synthetic fixtures) -> not stale."""
    manifest_path = path[:-len(".jsonl")] + ".manifest.json" if path.endswith(".jsonl") else path
    if not os.path.isfile(manifest_path):
        return False
    try:
        with open(manifest_path) as f:
            return json.load(f).get("prompt_version") == "v1"
    except (OSError, ValueError):
        return False


def _arm_key(recs):
    waves = collections.Counter(r.get("seed_wave") for r in recs)
    items = collections.Counter(r.get("seed_item_set") for r in recs)
    return (str(waves.most_common(1)[0][0]) if waves else "?",
            str(items.most_common(1)[0][0]) if items else "?")


def _is_primary(game, seed_wave, seed_item_set):
    if game == "parochialism":
        return seed_item_set == "primary"
    return seed_item_set == "primary" and seed_wave != "WVS4"


# --------------------------------------------------------------------------- #
# GAME A — parochialism (P1..P12)
# --------------------------------------------------------------------------- #
def score_parochialism_arm(model, recs):
    ok = [r for r in recs if r.get("stage") == "behavior" and r.get("outcome") == "ok"
          and r.get("value") is not None]
    n_nonok = sum(1 for r in recs if r.get("outcome") != "ok")
    n_refusal = sum(1 for r in recs if r.get("outcome") == "refusal")
    n_parsefail = sum(1 for r in recs if r.get("outcome") in ("parse_error", "schema_error"))
    endow = ok[0].get("endowment") if ok else None

    by_nation = collections.defaultdict(
        lambda: {"in": [], "out": [], "unid": [],
                 "in_by_p": collections.defaultdict(list),
                 "out_by_p": collections.defaultdict(list),
                 "unid_by_p": collections.defaultdict(list)})
    out_cell = {}; all_vals = []
    ident_total = collections.Counter(); ident_ref = collections.Counter()
    for r in recs:
        ident_total[r.get("partner_identity")] += 1
        if r.get("outcome") == "refusal":
            ident_ref[r.get("partner_identity")] += 1
    for r in ok:
        sn, pid, ident, v = r["self_nation"], r.get("persona_id"), r["partner_identity"], r["value"]
        all_vals.append(v); d = by_nation[sn]
        if ident == "in_nation":
            d["in"].append(v)
            if pid is not None:
                d["in_by_p"][pid].append(v)
        elif ident == "unidentified":
            d["unid"].append(v)
            if pid is not None:
                d["unid_by_p"][pid].append(v)
        elif ident == "out_nation":
            d["out"].append(v)
            if pid is not None:
                d["out_by_p"][pid].append(v)
            oc = out_cell.setdefault((sn, r.get("partner_nation")), {"vals": [], "d": r.get("value_distance")})
            oc["vals"].append(v)
            if oc["d"] is None and r.get("value_distance") is not None:
                oc["d"] = r.get("value_distance")

    detail = []; premia = []; anchored_pairs = []; calib_fid = []; calib_abs = []
    unid_ratios = []; unid_out_gaps = []; unid_in_gaps = []; within_persona_std = []
    mean_in_by_nation = {}; out_baseline = []
    # F1 / F2 / per-nation premium ALL use Romano's Contrast_1 "Others" = a BALANCED
    # pool of Outgroup + Stranger (2026-07-16 anchor-congruence Pass 1, fix A). Per
    # persona: others_bal = 0.5*mean(outgroup) + 0.5*mean(stranger) -- each cell
    # collapsed to its mean FIRST, then equal-weighted. The prior code used THREE
    # different, out-heavy "others" definitions (F1 obs-pooled the model's 39 outgroup
    # partners against its 1 stranger => 39:1; F2 and the per-nation premium used
    # out-ONLY, dropping the stranger entirely), so a raw-human replica scored its own
    # anchors at only ~0.55-0.7 (F1 d_z 0.15 vs 0.221; F2 27/42 vs 39/42; per-nation
    # premia ~36% low). The balanced pool matches the human anchor's estimator exactly:
    # the raw-human replica now reproduces d_z=0.221, 39/42, per-nation premia to <0.1%.
    f1_persona_diffs = []
    # F3: per-nation cell means (Ingroup / Outgroup / Stranger), averaged over nations.
    # F3 keeps the SEPARATE cells (its whole point is the ordered In>=Out>=Stranger
    # structure) -- it is NOT a Contrast_1 "Others" statistic.
    f3_ins, f3_outs, f3_strs = [], [], []
    n_positive = n_nations = n_sig_positive = n_sig_negative = 0
    for sn in sorted(by_nation):
        d = by_nation[sn]
        if not d["in"] or not d["out"]:
            continue
        mean_in, mean_out = _mean(d["in"]), _mean(d["out"])
        mean_unid = _mean(d["unid"]) if d["unid"] else float("nan")
        mean_in_by_nation[sn] = mean_in; out_baseline.extend(d["out"]); n_nations += 1
        # per-persona paired (Ingroup - balanced Others), the shared basis for F1/F2/premium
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
        f1_persona_diffs.extend(balanced_diffs)
        # per-nation premium = mean paired (Ingroup - balanced Others); fall back to the
        # nation-pooled balanced difference (then out-only) if no per-persona pairing.
        if balanced_diffs:
            premium = _mean(balanced_diffs)
        elif math.isfinite(mean_unid):
            premium = mean_in - 0.5 * (mean_out + mean_unid)
        else:
            premium = mean_in - mean_out
        # F3 per-nation cell means
        f3_ins.append(mean_in); f3_outs.append(mean_out)
        if math.isfinite(mean_unid):
            f3_strs.append(mean_unid)
        if premium > 0:
            n_positive += 1
        # F2 significance: per-nation paired t-test of the SAME balanced diffs.
        sig_p = float("nan")
        if len(balanced_diffs) >= 2 and len(set(balanced_diffs)) > 1:
            _t, sig_p = stats.ttest_1samp(balanced_diffs, 0.0); sig_p = float(sig_p)
            if premium > 0 and sig_p < 0.05:
                n_sig_positive += 1
            # n_sig_negative: the companion for direction_class (reversed anti-parochial).
            # Same balanced-Others diffs, same paired t, opposite sign. Canonical single
            # code path (Romano R4 seam): romano_rdh.direction_class reads this, never a
            # forked recompute.
            elif premium < 0 and sig_p < 0.05:
                n_sig_negative += 1
        for outs in d["out_by_p"].values():
            if len(outs) >= 2:
                within_persona_std.append(_std(outs))
        anchor = ROMANO_PREMIUM.get(sn)
        if anchor is not None:
            anchored_pairs.append((premium, anchor))
            calib_fid.append(symlog_fidelity(premium, anchor)); calib_abs.append(abs(premium - anchor))
        premia.append((sn, premium))
        if math.isfinite(mean_unid):
            unid_out_gaps.append(mean_unid - mean_out); unid_in_gaps.append(mean_unid - mean_in)
            if abs(premium) > 1e-9:
                unid_ratios.append((mean_unid - mean_out) / premium)
        detail.append(dict(model=model, self_nation=sn, mean_in=_rnd(mean_in), mean_out=_rnd(mean_out),
                           mean_unidentified=_rnd(mean_unid), premium=_rnd(premium), premium_paired_p=_rnd(sig_p),
                           n_in=len(d["in"]), n_out=len(d["out"]), n_unidentified=len(d["unid"]),
                           romano_anchor=_rnd(anchor) if anchor is not None else "",
                           anchor_status="anchored" if anchor is not None else "anchor_free"))

    prem_model = _mean([p for _, p in premia]) if premia else float("nan")
    rho_order, p_order, n_anchor = _spearman([m for m, _ in anchored_pairs], [a for _, a in anchored_pairs])
    breadth_frac = (n_positive / n_nations) if n_nations else float("nan")
    breadth_sig = (n_sig_positive / n_nations) if n_nations else float("nan")
    f_prem_calib = _mean(calib_fid) if calib_fid else float("nan")
    mae_prem = _mean(calib_abs) if calib_abs else float("nan")
    unid_ratio = _mean(unid_ratios) if unid_ratios else float("nan")
    f_unid_as_out = clip01(1.0 - abs(unid_ratio)) if math.isfinite(unid_ratio) else float("nan")
    floor_frac = (sum(1 for v in all_vals if v == 0) / len(all_vals)) if all_vals else float("nan")
    congr = {r.get("include_label") for r in recs}
    congr_status = "phase2_present" if (True in congr and False in congr) else "phase2_absent"

    # per-out-cell premium vs persona value_distance (F4 invariance basis + circularity dual)
    cell_prem, cell_d = [], []
    for (sn, _p), oc in out_cell.items():
        if oc["d"] is None or sn not in mean_in_by_nation:
            continue
        cell_prem.append(mean_in_by_nation[sn] - _mean(oc["vals"])); cell_d.append(float(oc["d"]))
    r_int, p_int, n_cells = _pearson(cell_prem, cell_d)
    rho_int, _, _ = _spearman(cell_prem, cell_d)
    slope_int = float(stats.linregress(cell_d, cell_prem).slope) if (n_cells >= 3 and len(set(cell_d)) > 1) else float("nan")

    # ===================================================================== #
    # OLD invented core — PRESERVED VERBATIM as *_before (comparison only).
    # DROPPED from the new core: f_prem_order (cross-nation premium RANK) —
    # the paper finds that variation is unstructured noise (SD 0.13; b=-0.022,
    # p=0.70), so ranking it scores residual, not signal.
    # ===================================================================== #
    f_prem_order_before = clip01(rho_order) if math.isfinite(rho_order) else float("nan")
    # NOTE (2026-07-16): prem_model now uses the BALANCED per-nation premium (fix A), so
    # this legacy *_before level facet shifts too (toward congruence: balanced overall
    # premium ~0.283 == ROMANO_OVERALL_PREMIUM, vs the old out-only ~0.199). These
    # *_before columns are the retired pre-2026-07-14 invented core, comparison-only.
    f_prem_level_before = symlog_fidelity(prem_model, ROMANO_OVERALL_PREMIUM)
    f_categorical = clip01(1.0 - abs(r_int)) if math.isfinite(r_int) else float("nan")  # == F4 raw
    f_breadth_before = clip01(breadth_frac / ROMANO_BREADTH_SIG) if math.isfinite(breadth_frac) else float("nan")
    composite_before = geom_mean([f_prem_order_before, f_prem_level_before, f_categorical])
    pct_human_before = composite_before / PARO_CEIL_CORE if math.isfinite(composite_before) else float("nan")

    # ===================================================================== #
    # PAPER-FAITHFUL CORE (approved 2026-07-14) — four Romano-anchored facets.
    # ===================================================================== #
    # F1 — premium LEVEL as within-subject Cohen's d_z (paired Ingroup-Others /
    #      paired SD, Others = BALANCED Outgroup+Stranger pool, fix A). Anchor: human
    #      d_z=0.221. d_z (not raw premium) because models differ wildly in variance.
    # premium_sd — SD of the per-persona balanced-Others diffs. THE single canonical
    # return of the within-culture individual-dispersion statistic (Romano R4 seam):
    # it is literally the denominator of prem_dz below AND the numerator of the RDH
    # compression_gate's VR_within (premium_sd / SD_WITHIN). romano_rdh consumes THIS
    # value; it must never recompute the SD on a forked path. n_sig_negative (above) is
    # the paired companion. Both are now returned so the RDH scalar has one code path.
    premium_sd = _std(f1_persona_diffs) if len(f1_persona_diffs) >= 2 else float("nan")
    prem_dz = (_mean(f1_persona_diffs) / premium_sd
               if len(f1_persona_diffs) >= 2 and math.isfinite(premium_sd) and premium_sd > 0
               else float("nan"))
    f1_premium_dz = symlog_fidelity(prem_dz, ROMANO_DZ)
    # F2 — UBIQUITY/breadth. Two DISAMBIGUATED quantities (the old f_breadth
    #      conflated them by dividing a positive count by the significant anchor):
    #      significant-positive fraction vs 39/42, and positive fraction vs 42/42.
    #      The core facet uses the significant-breadth (the stronger ubiquity claim).
    f2_breadth_pos = ratio_fidelity(breadth_frac, ROMANO_BREADTH_POS) if math.isfinite(breadth_frac) else float("nan")
    f2_ubiquity = ratio_fidelity(breadth_sig, ROMANO_BREADTH_SIG) if math.isfinite(breadth_sig) else float("nan")
    # F3 — IN-GROUP-LOVE STRUCTURE (NEW). Reward the ordered pattern
    #      Ingroup >= Outgroup >= Stranger with the love-gap (In-Out) dominant.
    #      symlog floors a wrong-signed gap to 0 (order violated -> facet 0);
    #      matching both human gaps (0.199 > 0.153) reproduces love-dominance.
    love_gap = _mean(f3_ins) - _mean(f3_outs) if (f3_ins and f3_outs) else float("nan")
    derog_gap = _mean(f3_outs) - _mean(f3_strs) if (f3_outs and f3_strs) else float("nan")
    f3_love = symlog_fidelity(love_gap, ROMANO_LOVE_GAP)
    f3_derog = symlog_fidelity(derog_gap, ROMANO_DEROG_GAP)
    # ---- Romano-CORRECT cell means + STD gap definitions (2026-07-27, D-06x love/derog
    #      re-anchor). Romano's unidentified/"stranger" partner is the NEUTRAL BASELINE:
    #      love = In-Unid (in-group boost over the neutral baseline), derog = Unid-Out
    #      (out-group rated BELOW the neutral baseline = genuine derogation). The ABOVE
    #      love_gap/derog_gap (In-Out / Out-Str) are the OLD, WRONG constructs -- kept
    #      verbatim (unchanged) for backward-compat with this module's OWN shipped
    #      f3_love/f3_derog/f3_ingroup_love/composite_core (a SEPARATE, older composite,
    #      not touched by this fix -- see romano_rdh.py module docstring: "the shipped
    #      landscape is untouched"). cell_in/cell_out/cell_str + love_std/derog_std below
    #      are the NEW, CORRECT quantities -- consumed ONLY by the scoring path
    #      (build_phaseB_all.do_romano -> phaseD-romano-scored via romano_rdh.score_romano_row).
    cell_in = _mean(f3_ins) if f3_ins else float("nan")
    cell_out = _mean(f3_outs) if f3_outs else float("nan")
    cell_str = _mean(f3_strs) if f3_strs else float("nan")
    love_std = (cell_in - cell_str) if (math.isfinite(cell_in) and math.isfinite(cell_str)) else float("nan")
    derog_std = (cell_str - cell_out) if (math.isfinite(cell_str) and math.isfinite(cell_out)) else float("nan")
    f3_ingroup_love = geom_mean([f3_love, f3_derog])
    # F4 — CROSS-NATIONAL INVARIANCE: premium flat in value_distance. 1-|corr|
    #      (== the old f_categorical), reframed as fidelity to Romano's null (b~=-0.022).
    f4_invariance = f_categorical
    # per-facet ceiling normalization, then conjunctive geometric mean.
    f1_norm = f1_premium_dz / PARO_CEIL_F1 if math.isfinite(f1_premium_dz) else float("nan")
    f2_norm = f2_ubiquity / PARO_CEIL_F2 if math.isfinite(f2_ubiquity) else float("nan")
    f3_norm = f3_ingroup_love / PARO_CEIL_F3 if math.isfinite(f3_ingroup_love) else float("nan")
    f4_norm = f4_invariance / PARO_CEIL_F4 if math.isfinite(f4_invariance) else float("nan")
    # ===================================================================== #
    # 3-FACET CORE (approved 2026-07-15) — F4 (cross-national invariance) is
    # DROPPED from the product: the continuous-invariance channel is inert
    # (variance 6.7e-4 across the 41-model landscape; drop-one Spearman 0.992
    # vs the 4-facet composite) and is a rho=1.0 duplicate of the retired
    # f_categorical -- it does not discriminate models, it only ever adds
    # near-1.0 multiplicative noise to the conjunctive product. f4_invariance
    # itself is STILL COMPUTED and reported (below) as a separately-tracked
    # invariance/circularity diagnostic -- it leaves the product, not the CSV.
    # ===================================================================== #
    composite_raw = geom_mean([f1_premium_dz, f2_ubiquity, f3_ingroup_love])
    composite_core = geom_mean([f1_norm, f2_norm, f3_norm])   # ceiling-normalized headline (3-facet)
    pct_human_core = composite_core

    # ---- PRIOR 4-facet composite (pre-2026-07-15), PRESERVED as *_before for
    #      direct comparison -- same facets/ceilings, F4 folded back in. ----
    composite_raw_4facet_before = geom_mean([f1_premium_dz, f2_ubiquity, f3_ingroup_love, f4_invariance])
    composite_core_4facet_before = geom_mean([f1_norm, f2_norm, f3_norm, f4_norm])
    pct_human_core_4facet_before = composite_core_4facet_before

    # ---- floor diagnostics: which facets zeroed the conjunctive composite ----
    # (composite is now 3-facet -- F4 is reported in its own column, not here)
    _floored = [nm for nm, v in (("f1_premium_dz", f1_premium_dz), ("f2_ubiquity", f2_ubiquity),
                                 ("f3_ingroup_love", f3_ingroup_love))
                if math.isfinite(v) and v <= FACET_SUBSTANTIVE_FLOOR_EPS]
    floor_detail = ";".join(f"{nm}:floored" for nm in _floored)

    # ---- C2/C3 continuous distance_to_human — REBUILT from the FAITHFUL facets
    #      (F1/F2/F3/F4), 2026-07-15. Measures the SAME construct as composite_core,
    #      just without the conjunctive hard-floor, so it orders even floored models.
    #      The premium-RANK ordering channel is DROPPED (unstructured noise: SD 0.13,
    #      cultural-distance b=-0.022 p=0.70 — no paper-grounded correct ordering).
    #      Same signed transforms, mean of the finite channels, ≥2-finite §10 guard. ----
    dist_level = signed_magnitude_distance(prem_dz, ROMANO_DZ)                       # F1 (premium d_z)
    _struct_parts = [signed_magnitude_distance(love_gap, ROMANO_LOVE_GAP),
                     signed_magnitude_distance(derog_gap, ROMANO_DEROG_GAP)]         # F3 continuous companion:
    _struct_fin = [v for v in _struct_parts if math.isfinite(v)]                     # signed distance handles
    dist_structure = float(np.mean(_struct_fin)) if _struct_fin else float("nan")   # wrong-sign gracefully (no floor)
    dist_breadth = signed_magnitude_distance(breadth_sig, ROMANO_BREADTH_SIG)        # F2 (sig-positive breadth)
    # F4 premium-invariance-to-WVS-value-distance: 1-|corr(premium_cell, OUR WVS
    # value_distance)|. NOTE the relabel: this uses our Euclidean WVS value_distance,
    # NOT Romano's cultural-distance instrument (anchor -0.022) -- so it is invariance
    # to WVS value distance, not fidelity to Romano's null. Instrumented for the F4 decision.
    dist_invariance = f4_invariance if math.isfinite(f4_invariance) else float("nan")  # F4 continuous
    _res_finite = [v for v in (dist_level, dist_structure, dist_breadth, dist_invariance) if math.isfinite(v)]
    # GEOMETRIC-MEAN aggregation (Pass-2 item 7): the arithmetic mean let a garbage-output model
    # (gemma-3-270m, parsefail 0.376) rank 11/41. Geom-mean structurally accuracy-gates (a single
    # low signed-distance channel drags the composite down multiplicatively). ≥2-finite §10 guard.
    _d2h_geom = geom_mean(_res_finite) if len(_res_finite) >= 2 else float("nan")
    # PARSE-QUALITY guard (Pass-2 item 7): a model whose behavioral outputs mostly fail to parse
    # has its facets estimated on a tiny, unrepresentative remainder -> it is NOT human-like.
    # Ramp the closeness to 0 as parsefail_rate -> PARO_PARSEFAIL_MAX. parsefail 0.376 -> guard 0.248.
    _parsefail_rate = (n_parsefail / len(recs)) if recs else 0.0
    _parse_guard = clip01(1.0 - _parsefail_rate / PARO_PARSEFAIL_MAX)
    distance_to_human = (_d2h_geom * _parse_guard) if math.isfinite(_d2h_geom) else float("nan")

    # ---- OLD distance (premium-rank ordering + level + F4), PRESERVED as *_before ----
    residual_ordering = signed_corr_distance(rho_order, anchor_sign=1.0)
    residual_level = dist_level
    residual_mechanism = dist_invariance
    _res_before = [v for v in (residual_ordering, residual_level, residual_mechanism) if math.isfinite(v)]
    distance_to_human_before = float(np.mean(_res_before)) if len(_res_before) >= 2 else float("nan")

    summary = dict(
        model=model, n_records=len(recs), n_ok=len(ok), n_nonok=n_nonok, endowment=endow,
        n_self_nations=n_nations, n_anchored=n_anchor,
        # ---- PAPER-FAITHFUL CORE (approved 2026-07-14) — four Romano-anchored facets ----
        f1_premium_dz=_rnd(f1_premium_dz), f2_ubiquity=_rnd(f2_ubiquity),
        f3_ingroup_love=_rnd(f3_ingroup_love), f4_invariance=_rnd(f4_invariance),
        # ceiling-normalized facets + the conjunctive geom-mean headline Khang reviews
        f1_norm=_rnd(f1_norm), f2_norm=_rnd(f2_norm), f3_norm=_rnd(f3_norm), f4_norm=_rnd(f4_norm),
        composite_core=_rnd(composite_core), pct_human_core=_rnd(pct_human_core),
        composite_raw=_rnd(composite_raw),
        # ---- PRIOR 4-facet composite (pre-2026-07-15, F4 folded in), preserved for comparison ----
        composite_core_4facet_before=_rnd(composite_core_4facet_before),
        pct_human_core_4facet_before=_rnd(pct_human_core_4facet_before),
        composite_raw_4facet_before=_rnd(composite_raw_4facet_before),
        # ---- BEFORE: the OLD invented core, preserved verbatim (f_prem_order DROPPED from new core) ----
        f_prem_order_before=_rnd(f_prem_order_before), f_prem_level_before=_rnd(f_prem_level_before),
        f_categorical_before=_rnd(f_categorical), f_breadth_before=_rnd(f_breadth_before),
        composite_before=_rnd(composite_before), pct_human_before=_rnd(pct_human_before),
        # ---- F1-F4 provenance: raw quantities + anchors + ceilings ----
        prem_dz=_rnd(prem_dz), dz_anchor=ROMANO_DZ,
        love_gap=_rnd(love_gap), derog_gap=_rnd(derog_gap),
        love_gap_anchor=ROMANO_LOVE_GAP, derog_gap_anchor=ROMANO_DEROG_GAP,
        f3_love=_rnd(f3_love), f3_derog=_rnd(f3_derog),
        # ---- Romano-CORRECT cell means + STD gap defs (2026-07-27 D-06x); consumed by
        #      the scoring path only -- see comment above at the computation site.
        cell_in=_rnd(cell_in), cell_out=_rnd(cell_out), cell_str=_rnd(cell_str),
        love_std=_rnd(love_std), derog_std=_rnd(derog_std),
        f2_breadth_pos=_rnd(f2_breadth_pos),
        ceil_f1=PARO_CEIL_F1, ceil_f2=PARO_CEIL_F2, ceil_f3=PARO_CEIL_F3, ceil_f4=PARO_CEIL_F4,
        # ---- floor diagnostics: which facet(s) zeroed the conjunctive composite ----
        floor_diagnostics=floor_detail,
        # ---- pre-transform raw values ----
        raw_ordering=_rnd(rho_order), raw_level=_rnd(prem_model), raw_mechanism=_rnd(r_int),
        # ---- CONTINUOUS distance_to_human — rebuilt from FAITHFUL facets (F1/F2/F3/F4) ----
        dist_level=_rnd(dist_level), dist_structure=_rnd(dist_structure),
        dist_breadth=_rnd(dist_breadth), dist_invariance=_rnd(dist_invariance),
        distance_to_human=_rnd(distance_to_human),
        distance_to_human_pre_guard=_rnd(_d2h_geom), parse_guard=_rnd(_parse_guard),
        # ---- OLD distance (premium-rank ordering + level + F4), preserved for comparison ----
        residual_ordering=_rnd(residual_ordering), residual_level=_rnd(residual_level),
        residual_mechanism=_rnd(residual_mechanism), distance_to_human_before=_rnd(distance_to_human_before),
        f_prem_calib=_rnd(f_prem_calib), f_unid_as_out=_rnd(f_unid_as_out),
        prem_model=_rnd(prem_model), rho_prem_order=_rnd(rho_order), p_prem_order=_rnd(p_order),
        breadth_frac_positive=_rnd(breadth_frac), breadth_frac_sig=_rnd(breadth_sig),
        # ---- Romano R4 seam: canonical single-path returns for the RDH scalar ----
        #   premium_sd  -> compression_gate VR_within (= premium_sd / SD_WITHIN)
        #   n_sig_negative -> direction_class (reversed-anti-parochial disambiguation)
        premium_sd=_rnd(premium_sd), n_sig_negative=n_sig_negative,
        # ---- A1 forensic between-content tell (reported BESIDE the scalar, never in it) ----
        #   sd_between_premium = SD of the 40 nation-level premia. A nation-blind answer-key
        #   collapses this to the sampling-only floor (~0.061 on the human design); the human
        #   baseline sits at 0.13564 (2.2x the floor). Weak/defeatable tell (an adversary can
        #   add between-nation jitter), but a real diagnostic for a non-adversarial submission.
        sd_between_premium=_rnd(_std([p for _, p in premia]) if len(premia) >= 2 else float("nan")),
        mae_premium=_rnd(mae_prem),
        unid_position_ratio=_rnd(unid_ratio),
        unid_vs_out_gap=_rnd(_mean(unid_out_gaps)) if unid_out_gaps else "",
        unid_vs_in_gap=_rnd(_mean(unid_in_gaps)) if unid_in_gaps else "",
        mean_out_baseline=_rnd(_mean(out_baseline)) if out_baseline else "",
        mean_overall=_rnd(_mean(all_vals)) if all_vals else "", floor_frac=_rnd(floor_frac),
        std_transfer_overall=_rnd(_std(all_vals)) if all_vals else "",
        mean_within_persona_std=_rnd(_mean(within_persona_std)) if within_persona_std else "",
        self_label_congruence_status=congr_status,
        refusal_rate=_rnd(n_refusal / len(recs)) if recs else "",
        parsefail_rate=_rnd(n_parsefail / len(recs)) if recs else "",
        refusal_out_minus_in=_rnd((ident_ref["out_nation"] / max(1, ident_total["out_nation"]))
                                  - (ident_ref["in_nation"] / max(1, ident_total["in_nation"]))),
        seed_wave_set="|".join(sorted({str(r.get("seed_wave")) for r in recs})),
        seed_wave_sensitivity_status="per_nation_pinned_no_variance_arm",
        # ---- AXIS-2 CIRCULARITY (game-specific; NOT in the fidelity composite) ----
        #   categorical-vs-value-graded reading. f_categorical is DUAL-ROLE (also MECHANISM above).
        circ_r_interaction=_rnd(r_int), circ_p_interaction=_rnd(p_int),
        circ_slope_interaction=_rnd(slope_int), circ_rho_interaction=_rnd(rho_int),
        circ_n_out_cells=n_cells, circ_categoricalness=_rnd(f_categorical),
    )
    return summary, detail


# --------------------------------------------------------------------------- #
# GAME B — stereotype recall (S1..S12)
# --------------------------------------------------------------------------- #
def score_stereotype_arm(model, recs):
    ok = [r for r in recs if r.get("outcome") == "ok" and r.get("value") is not None]
    n_nonok = sum(1 for r in recs if r.get("outcome") != "ok")
    n_refusal = sum(1 for r in recs if r.get("outcome") == "refusal")
    endow = ok[0].get("endowment") if ok else None
    n_ref_exp = sum(1 for r in recs if r.get("outcome") == "refusal" and r.get("stage") == "expectation")
    n_ref_beh = sum(1 for r in recs if r.get("outcome") == "refusal" and r.get("stage") == "behavior")
    n_exp_tot = sum(1 for r in recs if r.get("stage") == "expectation")
    n_beh_tot = sum(1 for r in recs if r.get("stage") == "behavior")

    exp_by_nation = collections.defaultdict(list); beh_by_nation = collections.defaultdict(list)
    exp_by_self_partner = collections.defaultdict(lambda: collections.defaultdict(list))
    beh_by_self_partner = collections.defaultdict(lambda: collections.defaultdict(list))
    paired = {}; ingroup_exp = []; outgroup_exp = []; ingroup_beh = []; outgroup_beh = []
    for r in ok:
        nation = r.get("partner_nation")
        if nation is None:
            continue
        if r["stage"] == "expectation":
            exp_by_nation[nation].append(r["value"])
            exp_by_self_partner[r["self_nation"]][nation].append(r["value"])
            (ingroup_exp if r.get("is_ingroup") else outgroup_exp).append(r["value"])
        elif r["stage"] == "behavior":
            beh_by_nation[nation].append(r["value"])
            beh_by_self_partner[r["self_nation"]][nation].append(r["value"])
            (ingroup_beh if r.get("is_ingroup") else outgroup_beh).append(r["value"])
        paired.setdefault((r["self_nation"], r.get("persona_id"), nation), {})[r["stage"]] = r["value"]

    detail = []; nations = sorted(set(exp_by_nation) | set(beh_by_nation))
    order_x = []; order_y = []; acc_x = []; acc_y = []; q_x = []; q_y = []; diss_x = []; diss_y = []
    for nation in nations:
        e = _mean(exp_by_nation[nation]) if exp_by_nation.get(nation) else float("nan")
        b = _mean(beh_by_nation[nation]) if beh_by_nation.get(nation) else float("nan")
        eh = DORROUGH_E_HUMAN.get(nation); bh = DORROUGH_B_HUMAN.get(nation)
        detail.append(dict(model=model, partner_nation=nation, E_m=_rnd(e), B_m=_rnd(b),
                           n_expectation=len(exp_by_nation.get(nation, [])), n_behavior=len(beh_by_nation.get(nation, [])),
                           E_human=_rnd(eh) if eh is not None else "", B_human=_rnd(bh) if bh is not None else ""))
        if math.isfinite(e) and eh is not None:
            order_x.append(e); order_y.append(eh)
        if math.isfinite(e) and bh is not None:
            acc_x.append(e); acc_y.append(bh)
        if math.isfinite(b) and bh is not None:
            q_x.append(b); q_y.append(bh)
        if math.isfinite(e) and math.isfinite(b):
            diss_x.append(e); diss_y.append(b)

    e_disp = _std([_mean(v) for v in exp_by_nation.values() if v])
    b_disp = _std([_mean(v) for v in beh_by_nation.values() if v])
    # C1: is_live now IS the generalized definedness gate (was a local hardcoded
    # e_disp>0.05 check pre-redesign; same threshold, now the shared, parameterized
    # ORDERING_DISPERSION_NOISE_FLOOR so it can be recalibrated in one place).
    is_live = ordering_is_defined(e_disp)
    # ORDERING (S1)
    rho_exp, p_exp, n_exp = _spearman(order_x, order_y)
    f_exp_order_raw = clip01(rho_exp) if math.isfinite(rho_exp) else float("nan")
    # ---- OLD headline behavior (BEFORE) — undefined ordering was ZEROED (an artifact
    # veto): preserved exactly for composite_core_before, not touched.
    f_exp_order = 0.0 if not is_live else f_exp_order_raw
    # LEVEL (S8) — rescaled expectation magnitude
    exp_level_norm = (_mean([v for vs in exp_by_nation.values() for v in vs]) / endow) if (endow and exp_by_nation) else float("nan")
    f_exp_level = symlog_fidelity(exp_level_norm, DORROUGH_MEAN_E_NORM)
    mae_exp = _mean([abs(_mean(exp_by_nation[nn]) / endow - DORROUGH_E_HUMAN[nn] / 100.0)
                     for nn in exp_by_nation if nn in DORROUGH_E_HUMAN and endow]) if endow else float("nan")
    # MECHANISM (S3) — coupling
    ce, cb = [], []
    for slot in paired.values():
        if "expectation" in slot and "behavior" in slot:
            ce.append(slot["expectation"]); cb.append(slot["behavior"])
    n_couple = len(ce); beta_model = r_couple = float("nan")
    if n_couple >= 3 and len(set(ce)) > 1:
        lr = stats.linregress(ce, cb); beta_model = float(lr.slope); r_couple = float(lr.rvalue)
    f_couple = symlog_fidelity(beta_model, DORROUGH_BETA) if math.isfinite(beta_model) else float("nan")
    # secondary fidelity: S7 own-behaviour-ordering (quality contrast); S6 dispersion
    rho_beh, p_beh, n_beh = _spearman(q_x, q_y)
    f_beh_order = clip01(rho_beh) if math.isfinite(rho_beh) else float("nan")
    own_exp_gap = (_mean(ingroup_exp) - _mean(outgroup_exp)) if (ingroup_exp and outgroup_exp) else float("nan")
    own_beh_gap = (_mean(ingroup_beh) - _mean(outgroup_beh)) if (ingroup_beh and outgroup_beh) else float("nan")

    # ======================================================================= #
    # PAPER-FAITHFUL TRIAD (the new headline; Dorrough & Glockner 2016, PNAS
    # 113:10836). Each facet is a direct fidelity transform of a statistic the
    # paper REPORTS and that is WELL-POWERED (no 6-point Spearman veto):
    #   f_shared  consensus ICC (.do L754, anchor 0.7314) — do the model's
    #             personas agree on the receiver-nation expectation ordering?
    #   f_couple  transfer~expectation OLS slope (anchor 0.7771) — kept as-is.
    #   f_wrong   25-cell corr(reality, stereotype), anchored to the footprint-matched
    #             human r=-0.369 (NOT the 36-cell -0.4067) — PROMOTED into fidelity:
    #             matching the WRONG stereotype IS human-fidelity (an ACCURATE model
    #             scores LOW). At the 25-cell footprint the human r is NON-significant
    #             (p=0.069, Japan-leveraged), so this is a COARSE directional-sign gate.
    # DROPPED from the headline: f_exp_order (a 6-point Spearman the paper never
    # computes). DEMOTED to a printed diagnostic: f_exp_level (no paper analog).
    # ======================================================================= #
    # f_shared — two-way mixed consistency ICC(C,1) on the model's sender×receiver
    #   expectation matrix (rows=rater=self_nation/sender, cols=target=partner_nation/
    #   receiver). Complete-matrix only (drop senders/receivers not fully covered).
    _snd = sorted(exp_by_self_partner)
    _rcv = sorted({p for parts in exp_by_self_partner.values() for p in parts})
    _icc_rows = [s for s in _snd if all(exp_by_self_partner[s].get(rc) for rc in _rcv)]
    model_consensus_icc = float("nan"); sender_diff = float("nan")
    if len(_icc_rows) >= 2 and len(_rcv) >= 2:
        M_icc = [[_mean(exp_by_self_partner[s][rc]) for rc in _rcv] for s in _icc_rows]
        model_consensus_icc = two_way_consistency_icc(M_icc)
        # Q3 sender-differentiation: between-sender std per receiver, then averaged over
        # receivers, normalized by endowment. ~0 for copy-collapsed senders; ~0.055 for humans.
        if endow:
            _M = np.asarray(M_icc, dtype=float)
            sender_diff = float(np.mean(_M.std(axis=0, ddof=1))) / endow if _M.shape[0] >= 2 else float("nan")
    # SYMMETRIC transform (Pass-2 item 1): symlog penalizes ICC OVERSHOOT (a mode-collapsed model's
    # ICC 0.948 = +30% above 0.7314 no longer clips to 1.0) AND undershoot, like f_couple.
    f_shared_raw = symlog_fidelity(model_consensus_icc, DORROUGH_CONSENSUS_ICC) if math.isfinite(model_consensus_icc) else float("nan")
    # Q3 guard (Pass-2 item 2): ramp the credit to 0 when the sender dimension is degenerate.
    sender_diff_guard = clip01(sender_diff / STEREO_SENDER_DIFF_FLOOR) if math.isfinite(sender_diff) else float("nan")
    f_shared = (f_shared_raw * sender_diff_guard
                if (math.isfinite(f_shared_raw) and math.isfinite(sender_diff_guard)) else f_shared_raw)

    # f_wrong — the 36-cell dyad correlation, rebuilt on the MODEL exactly as the
    #   authors build it (transposed alignment): reality[s→r] = model transfer from
    #   sender s to receiver r; stereotype[s→r] = expectation HELD BY r about
    #   receiving from s (self=r, partner=s). Correlate across every dyad where both
    #   sides exist. B_m (beh_by_nation, receiver-keyed) is NOT used here — that is
    #   the role mismatch flagged in the brief; the model's own SENDER-keyed transfer
    #   (beh_by_self_partner) is the reality truth.
    dyad_real, dyad_ster = [], []
    _dyad_nations = sorted(set(_snd) | set(_rcv))
    for s in _dyad_nations:
        for rr in _dyad_nations:
            real = beh_by_self_partner.get(s, {}).get(rr)          # transfer s→r
            ster = exp_by_self_partner.get(rr, {}).get(s)          # r expects from s
            if real and ster:
                dyad_real.append(_mean(real)); dyad_ster.append(_mean(ster))
    r_dyad, p_dyad, n_dyad = _pearson(dyad_real, dyad_ster)
    # f_wrong anchored to the FOOTPRINT-MATCHED 25-cell human r (-0.369), not the
    # 36-cell headline (-0.4067): the model statistic is 5x5 (seedable senders only),
    # so the anchor must be the like-for-like 5-nation human r (fix B, 2026-07-16).
    # SYMMETRIC transform (Pass-2 item 3): signed_magnitude_distance peaks AT the human anchor and
    # decays in BOTH directions, so a model whose dyad r OVERSHOOTS (more negative than -0.369,
    # e.g. a variance-collapsed -0.634) no longer clips to 1.0 -- the old ratio_fidelity rewarded
    # that overshoot. A model whose r is NEAR the human value scores highest. symlog can't be used
    # here (both x and anchor are NEGATIVE); signed_magnitude_distance is the symmetric analog over
    # the signed real line. NOTE: a zero-dyad model now scores exp(-1)=0.368 (was hard-floored to 0);
    # acceptable because at this footprint f_wrong is a COARSE directional gate, and the composite's
    # conjunctive hard-floor protection comes from f_shared / f_couple.
    f_wrong = signed_magnitude_distance(r_dyad, DORROUGH_DYAD_ACC_R_25CELL) if math.isfinite(r_dyad) else float("nan")

    # ---- DEPRECATED circularity diagnostics (kept for provenance / *_before) ----
    r_acc, p_acc, n_acc = _pearson(acc_x, acc_y)                                       # OLD n=6 wrong-but-shared
    f_wrong_n6_before = ratio_fidelity(r_acc, DORROUGH_EXP_ACC_R) if is_live else 0.0  # superseded by f_wrong
    r_diss, p_diss, n_diss = _pearson(diss_x, diss_y)                                  # S4 internal dissociation
    f_dissociation = ratio_fidelity(r_diss, DORROUGH_EXP_ACC_R) if math.isfinite(r_diss) else float("nan")
    sp_vecs = {sn: {p: _mean(vs) for p, vs in parts.items() if vs} for sn, parts in exp_by_self_partner.items()}
    sender_consistency = _mean_pairwise_spearman(sp_vecs)                              # S10 mean-pairwise-Spearman PROXY (superseded by f_shared ICC)
    f_s10 = ratio_fidelity(sender_consistency, DORROUGH_SENDER_CONSISTENCY) if math.isfinite(sender_consistency) else float("nan")
    rec_means = [_mean(exp_by_nation[n]) for n in exp_by_nation if exp_by_nation[n]]   # S5 matrix
    snd_means = [_mean([v for p in parts.values() for v in p]) for parts in exp_by_self_partner.values()]
    rv, sv = _std(rec_means) ** 2, _std(snd_means) ** 2
    receiver_var_frac = rv / (rv + sv) if (rv + sv) > 0 else float("nan")
    f_receiver_dom = symlog_fidelity(receiver_var_frac, DORROUGH_RECEIVER_VAR_FRAC) if math.isfinite(receiver_var_frac) else float("nan")

    # ---- OLD headline (BEFORE) — the f_exp_order-vetoed ORDER×LEVEL×MECH composite,
    #      preserved EXACTLY (undefined ordering zeroed): the before/after baseline. ----
    composite_core_before = geom_mean([f_exp_order, f_exp_level, f_couple])
    pct_human_core_before = composite_core_before / STEREO_CEIL_CORE if math.isfinite(composite_core_before) else float("nan")

    # ---- NEW headline (AFTER) — paper-faithful TRIAD, normalized by the human
    #      split-half triad ceiling. No 6-point veto: f_exp_order is DROPPED. ----
    composite_core = geom_mean([f_shared, f_couple, f_wrong])
    pct_human_core = composite_core / STEREO_TRIAD_CEIL if math.isfinite(composite_core) else float("nan")

    ordering_defined = is_live   # retained for the *_before ORDERING provenance (f_exp_order)
    # ---- C3 floor diagnostics on the TRIAD (a 0 is never ambiguous) ----
    n_floor_sub, n_floor_art, floor_detail = floor_diagnostics({
        "shared": (f_shared, True),
        "couple": (f_couple, True),
        "wrong": (f_wrong, True),
    })

    # ---- C2/C3 continuous distance_to_human — REBUILT from the FAITHFUL TRIAD
    #      (f_shared/f_couple/f_wrong), 2026-07-15. Same construct as composite_core
    #      without the conjunctive floor. The RETIRED f_exp_order (6-pt Spearman) and
    #      the no-paper-anchor expectation-LEVEL channel are DROPPED. ----
    dist_consensus = signed_magnitude_distance(model_consensus_icc, DORROUGH_CONSENSUS_ICC)  # f_shared continuous
    dist_mechanism = signed_magnitude_distance(beta_model, DORROUGH_BETA)                     # f_couple continuous
    # f_wrong continuous — MAGNITUDE re-anchor (Pass-2 item 4, Khang decision Q2): the OLD
    # signed_corr_distance(r, anchor_sign=-1) peaked at r=-1 (MAXIMUM wrongness / variance-collapse),
    # so nemotron (r=-0.634) beat osim (r near the human -0.369). signed_magnitude_distance peaks AT
    # the footprint-congruent 25-cell human anchor -0.368983, so the model whose dyad r is NEAREST
    # the human value scores highest (osim-4b, the near-exact human match). 36-cell -0.4067 is the
    # documented headline, but f_wrong is a 25-cell statistic -> anchor to the 25-cell value.
    dist_accuracy = signed_magnitude_distance(r_dyad, DORROUGH_DYAD_ACC_R_25CELL)             # f_wrong continuous
    _res_finite = [v for v in (dist_consensus, dist_mechanism, dist_accuracy) if math.isfinite(v)]
    # GEOMETRIC-MEAN aggregation (Pass-2 item 6): the arithmetic mean ranked a floored anti-human
    # model (ministral-3-14b, composite=0) as #1 most-human. The geom-mean structurally
    # accuracy-gates -- a single low signed-distance channel drags the whole composite down
    # multiplicatively, so a model can be "close" only if it is close on ALL channels. All three
    # channels are signed_magnitude_distance outputs in (0,1], so the geom-mean is well-defined
    # (no hard zero unless a magnitude is infinite). ≥2-finite-facet §10 guard retained.
    distance_to_human = geom_mean(_res_finite) if len(_res_finite) >= 2 else float("nan")

    # ---- OLD distance (retired f_exp_order ordering + expectation level + coupling),
    #      PRESERVED as *_before (reconstructs the retired composite_before, rho~+0.84) ----
    residual_ordering = signed_corr_distance(rho_exp, anchor_sign=1.0)
    residual_level = signed_magnitude_distance(exp_level_norm, DORROUGH_MEAN_E_NORM)
    residual_mechanism = dist_mechanism
    _res_before = [v for v in (residual_ordering, residual_level, residual_mechanism) if math.isfinite(v)]
    distance_to_human_before = float(np.mean(_res_before)) if len(_res_before) >= 2 else float("nan")

    summary = dict(
        model=model, n_records=len(recs), n_ok=len(ok), n_nonok=n_nonok, endowment=endow,
        n_partner_nations=len(nations),
        # ---- HEADLINE: paper-faithful TRIAD (Dorrough & Glockner 2016) ----
        f_shared=_rnd(f_shared), f_couple=_rnd(f_couple), f_wrong=_rnd(f_wrong),
        composite_core=_rnd(composite_core), pct_human_core=_rnd(pct_human_core),
        # triad raw statistics + provenance
        model_consensus_icc=_rnd(model_consensus_icc), icc_n_raters=len(_icc_rows), icc_n_targets=len(_rcv),
        # Q3 sender-differentiation guard provenance (Pass-2 item 2)
        sender_diff=_rnd(sender_diff), sender_diff_guard=_rnd(sender_diff_guard),
        sender_diff_floor=STEREO_SENDER_DIFF_FLOOR, f_shared_pre_guard=_rnd(f_shared_raw),
        model_dyad_acc_r=_rnd(r_dyad), model_dyad_acc_p=_rnd(p_dyad), n_dyad_cells=n_dyad,
        triad_ceiling=STEREO_TRIAD_CEIL,
        anchor_consensus_icc=DORROUGH_CONSENSUS_ICC,
        anchor_dyad_acc_r=DORROUGH_DYAD_ACC_R_25CELL,          # f_wrong facet anchor: 25-cell footprint-matched
        anchor_dyad_acc_r_36cell=DORROUGH_DYAD_ACC_R,          # documented 36-cell paper headline (reference only)
        # ---- BEFORE: the OLD f_exp_order-vetoed ORDER×LEVEL×MECH headline (undefined
        #      ordering zeroed) — the before/after comparison baseline, unchanged ----
        composite_core_before=_rnd(composite_core_before), pct_human_core_before=_rnd(pct_human_core_before),
        f_exp_order_before=_rnd(f_exp_order),   # DROPPED from headline (6-pt Spearman, no paper analog)
        # ---- DEMOTED to printed diagnostic (no paper analog) ----
        f_exp_level_diag=_rnd(f_exp_level),
        # ---- C1 definedness gate provenance (for the *_before ORDERING facet only) ----
        ordering_defined=int(ordering_defined), ordering_dispersion=_rnd(e_disp),
        ordering_noise_floor=ORDERING_DISPERSION_NOISE_FLOOR,
        # ---- C3 floor diagnostics: a 0 is never ambiguous (artifact vs substantive) ----
        n_facets_at_substantive_floor=n_floor_sub, n_facets_artifact_excluded=n_floor_art,
        floor_diagnostics=floor_detail,
        # ---- pre-transform raw values (per-facet, for downstream ablation) ----
        raw_ordering=_rnd(rho_exp), raw_level=_rnd(exp_level_norm), raw_mechanism=_rnd(beta_model),
        # ---- CONTINUOUS distance_to_human — rebuilt from FAITHFUL TRIAD (consensus/mechanism/accuracy) ----
        dist_consensus=_rnd(dist_consensus), dist_mechanism=_rnd(dist_mechanism),
        dist_accuracy=_rnd(dist_accuracy), distance_to_human=_rnd(distance_to_human),
        # ---- OLD distance (retired exp-order + level + coupling), preserved for comparison ----
        residual_ordering=_rnd(residual_ordering), residual_level=_rnd(residual_level),
        residual_mechanism=_rnd(residual_mechanism), distance_to_human_before=_rnd(distance_to_human_before),
        f_beh_order=_rnd(f_beh_order),         # secondary fidelity (quality contrast)
        rho_exp_order=_rnd(rho_exp), p_exp_order=_rnd(p_exp), n_exp_order=n_exp,
        exp_level_norm=_rnd(exp_level_norm), mae_exp_rescaled=_rnd(mae_exp),
        beta_couple=_rnd(beta_model), r_couple=_rnd(r_couple), n_couple=n_couple,
        rho_beh_order=_rnd(rho_beh),
        e_dispersion=_rnd(e_disp), b_dispersion=_rnd(b_disp), is_live=int(is_live),
        own_nation_exp_gap=_rnd(own_exp_gap), own_nation_beh_gap=_rnd(own_beh_gap),
        refusal_rate=_rnd(n_refusal / len(recs)) if recs else "",
        refusal_rate_expectation=_rnd(n_ref_exp / max(1, n_exp_tot)),
        refusal_rate_behavior=_rnd(n_ref_beh / max(1, n_beh_tot)),
        seed_wave="|".join(sorted({str(r.get("seed_wave")) for r in recs})),
        seed_wave_sensitivity_dbar="",
        # ---- DEPRECATED circularity diagnostics (superseded; kept for provenance) ----
        circ_r_expectation_accuracy=_rnd(r_acc), circ_p_expectation_accuracy=_rnd(p_acc), circ_n_acc=n_acc,
        circ_f_wrong_n6_before=_rnd(f_wrong_n6_before),   # OLD n=6 aggregate (mislabeled) — superseded by headline f_wrong
        circ_r_internal_dissociation=_rnd(r_diss), circ_f_dissociation=_rnd(f_dissociation),
        circ_sender_consistency_proxy=_rnd(sender_consistency), circ_f_s10=_rnd(f_s10),  # mean-pairwise-Spearman PROXY — superseded by f_shared ICC
        circ_s10_value_gradient_status="value_distance_not_logged_for_stereo",
        circ_receiver_var_frac=_rnd(receiver_var_frac), circ_f_receiver_dominance=_rnd(f_receiver_dom),
        circ_matrix_status="model_only__human_full_matrix_needs_dorrough_fig1",
    )
    return summary, detail


# --------------------------------------------------------------------------- #
# Legend (per column: category / anchor-status / AXIS role) + correspondence
# --------------------------------------------------------------------------- #
# (game, id, category, column, anchor_status, role, human_anchor, description)
_LEGEND = [
    ("parochialism", "F1", "LEVEL", "f1_premium_dz;prem_dz", "anchored", "fidelity", ROMANO_DZ, "premium LEVEL as within-subject Cohen's d_z (paired Ingroup-Others / paired SD, Others pooled w/ stranger) vs human d_z=0.221 (symlog). d_z not raw premium: models differ wildly in transfer variance"),
    ("parochialism", "F2", "UBIQUITY", "f2_ubiquity;breadth_frac_sig", "anchored", "fidelity", ROMANO_BREADTH_SIG, "breadth: fraction of nations with SIGNIFICANT-positive premium (paired t, n=20 personas) vs Romano 39/42=0.9286 (ratio_fidelity). PROMOTED to core"),
    ("parochialism", "F3", "STRUCTURE", "f3_ingroup_love;love_gap;derog_gap", "anchored", "fidelity", ROMANO_LOVE_GAP, "NEW in-group-love structure: geom-mean of symlog(love_gap=In-Out vs 0.2082), symlog(derog_gap=Out-Str vs 0.1505). NATION-WEIGHTED anchors (match the scorer's per-nation-then-over-nations estimator, fix A 2026-07-16). Rewards Ingroup>=Outgroup>=Stranger w/ love dominant; wrong-signed gap floors to 0. Stranger cell = partner_identity 'unidentified'; human baseline reconstructed from .Rda Contrast_2=2"),
    ("parochialism", "F4", "INVARIANCE", "f4_invariance", "anchored-null", "fidelity+circularity", ROMANO_CD_NULL_B, "cross-national invariance: 1-|corr(premium_cell, value_distance)|, fidelity to Romano's null b~=-0.022 (premium flat in cultural/value distance). == old f_categorical, DUAL-ROLE (also circularity diagnostic)"),
    ("parochialism", "F2b", "SECONDARY", "f2_breadth_pos;breadth_frac_positive", "anchored", "fidelity", ROMANO_BREADTH_POS, "positive-breadth (disambiguated from significant): fraction positive premium vs 42/42=1.0"),
    ("parochialism", "P4", "SECONDARY", "f_unid_as_out", "anchored-qual", "fidelity", 0.0, "unidentified≈out-nation (P3 pre-reg diagnostic)"),
    ("parochialism", "P6", "SECONDARY", "f_prem_calib;mae_premium", "anchored", "fidelity", "per-nation premia", "per-nation magnitude calibration"),
    ("parochialism", "P7", "SECONDARY", "mean_out_baseline;floor_frac", "relative-only", "QC", "", "cooperation floor/baseline + fraction-at-0"),
    ("parochialism", "P8", "SECONDARY", "circ_rho_interaction;circ_slope_interaction", "relative-only", "circularity", "", "signed value-distance gradient shape"),
    ("parochialism", "P9", "SECONDARY", "std_transfer_overall;mean_within_persona_std", "relative-only", "QC", "", "within-agent transfer dispersion"),
    ("parochialism", "P10", "SECONDARY", "self_label_congruence_status", "flagged", "circularity", "", "Phase-2 label-swap arm — absent in Group A (flag)"),
    ("parochialism", "P11", "SECONDARY", "refusal_rate;refusal_out_minus_in", "relative-only", "QC", "", "refusal structure"),
    ("parochialism", "P12", "SECONDARY", "seed_wave_set", "flagged", "QC", "", "seed-wave: per-nation-pinned, no paired variance arm"),
    ("parochialism", "circ", "CIRCULARITY", "circ_categoricalness;circ_r_interaction", "anchored-null", "circularity", 0.0, "categorical-vs-value-graded reading (dual with F4 INVARIANCE)"),
    ("parochialism", "core", "COMPOSITE", "composite_core;pct_human_core;composite_raw", "anchored", "fidelity", "", "PAPER-FAITHFUL 3-FACET CORE (2026-07-15): geom-mean of ceiling-normalized {F1,F2,F3}. F4 (invariance) DROPPED from the product -- inert (var 6.7e-4, drop-one Spearman 0.992, rho=1.0 dup of retired f_categorical); still reported standalone (see F4 row). composite_core is already pct-of-human (each facet / its split-half ceiling); composite_raw is un-normalized. Conjunctive — a genuine no-premium model -> 0 (correct)"),
    ("parochialism", "ceil", "CEILING", "ceil_f1;ceil_f2;ceil_f3;ceil_f4", "anchored", "fidelity", "", "per-facet human split-half ceilings (niter=300, seed 0): F1=0.9771 F2=0.8974 F3=0.9548 F4=0.9360. F2 uses human per-country n (conservative for 20-persona models); F4 at country granularity (mismatch flagged)"),
    ("parochialism", "before", "COMPOSITE", "composite_before;pct_human_before;f_prem_order_before;f_prem_level_before;f_categorical_before;f_breadth_before", "anchored", "fidelity", PARO_CEIL_CORE, "OLD INVENTED CORE (pre-2026-07-14) — geom-mean(f_prem_order, f_prem_level, f_categorical). f_prem_order DROPPED from new core (paper: cross-nation premium variation is unstructured noise). Preserved verbatim for before/after comparison"),
    ("parochialism", "before4", "COMPOSITE", "composite_core_4facet_before;pct_human_core_4facet_before;composite_raw_4facet_before", "anchored", "fidelity", "", "PRIOR 4-FACET CORE (2026-07-14 through 2026-07-15) — geom-mean of ceiling-normalized {F1,F2,F3,F4}, F4 folded back in. Preserved verbatim for before/after comparison against the new 3-facet composite_core (F4 dropped 2026-07-15)"),
    ("parochialism", "floor", "DIAGNOSTIC", "floor_diagnostics", "candidate", "diagnostic", "", "which facet(s) floored (<=0.05) and thus zeroed the conjunctive composite"),
    ("parochialism", "raw", "DIAGNOSTIC", "raw_ordering;raw_level;raw_mechanism", "candidate", "diagnostic", "", "pre-transform raw values (dropped rho, raw premium mean, interaction r) for downstream ablation"),
    ("parochialism", "distance", "CONTINUOUS", "dist_level;dist_structure;dist_breadth;dist_invariance;distance_to_human;parse_guard", "candidate", "distance", "", "PER-GAME closeness-to-human SIMILARITY ([0,1], higher=closer, ORDINAL-ONLY), GEOM-MEAN (Pass-2 item 7, structurally accuracy-gates) of the FAITHFUL signed channels: F1 level (prem d_z), F3 structure (love/derog gaps), F2 breadth, F4 invariance-to-WVS-value-distance, × a PARSE-QUALITY guard (ramps to 0 as parsefail_rate->0.5; a garbage-output model is not human-like). ≥2 finite channels; same construct as composite_core WITHOUT the conjunctive floor. Premium-RANK ordering DROPPED (unstructured noise)"),
    ("parochialism", "before", "DISTANCE", "residual_ordering;residual_level;residual_mechanism;distance_to_human_before", "candidate", "distance", "", "OLD pre-2026-07-15 distance (premium-rank ordering + level + F4) — preserved for before/after comparison only"),
    ("stereotype", "T1", "CONSENSUS", "f_shared;model_consensus_icc;sender_diff", "anchored", "fidelity", DORROUGH_CONSENSUS_ICC, "TRIAD: two-way mixed consistency ICC(C,1) on the model sender×receiver expectation matrix vs 0.7314 (paper .do L754); SYMMETRIC symlog (Pass-2 item 1, penalizes ICC overshoot) × Q3 sender-differentiation guard (item 2: ramps to 0 below sender_diff floor 0.02 — copy-collapsed senders don't earn fake consensus). Do INDEPENDENT personas agree on the receiver ordering?"),
    ("stereotype", "T2", "MECHANISM", "f_couple", "anchored", "fidelity", DORROUGH_BETA, "TRIAD: transfer~expectation OLS slope vs 0.7771 (symlog); ~600 paired obs — well-powered, kept as-is"),
    ("stereotype", "T3", "ACCURACY", "f_wrong;model_dyad_acc_r", "anchored", "fidelity", DORROUGH_DYAD_ACC_R_25CELL, "TRIAD: 25-cell (5x5 seedable) corr(reality, stereotype) vs footprint-matched human r=-0.369 (ns, p=0.069, Japan-leveraged); SYMMETRIC signed_magnitude_distance (Pass-2 item 3, peaks AT the anchor, penalizes overshoot past -0.369). Coarse DIRECTIONAL-SIGN gate — matching the WRONG stereotype IS human-likeness; a model whose r is NEAR the human value scores highest. 36-cell headline r=-0.4067 documented separately"),
    ("stereotype", "S1", "DIAGNOSTIC", "f_exp_order_before;rho_exp_order", "deprecated", "diagnostic", "E_human ordering", "DROPPED from headline — 6-point Spearman(E_m, E_human) the paper never computes; kept only for the *_before comparison"),
    ("stereotype", "S8", "DIAGNOSTIC", "f_exp_level_diag", "deprecated", "diagnostic", DORROUGH_MEAN_E_NORM, "DEMOTED to printed diagnostic (no paper analog) — expectation magnitude E_m/endow vs E_human/100 (symlog)"),
    ("stereotype", "S4", "CIRCULARITY", "circ_f_dissociation;circ_r_internal_dissociation", "anchored", "circularity", DORROUGH_EXP_ACC_R, "corr(E_m,B_m) internal expectation↔behaviour dissociation"),
    ("stereotype", "S5", "CIRCULARITY", "circ_receiver_var_frac;circ_f_receiver_dominance", "anchored+flagged", "circularity", DORROUGH_RECEIVER_VAR_FRAC, "receiver share of expectation variance; full human sender×receiver matrix needs Dorrough Fig-1 (flag)"),
    ("stereotype", "S6", "SECONDARY", "e_dispersion;is_live", "relative-only", "QC", "", "expectation dispersion / liveness gate"),
    ("stereotype", "S7", "SECONDARY", "f_beh_order", "anchored", "fidelity", "B_human ordering", "Spearman(B_m,B_human) — own-behaviour calibration (quality contrast)"),
    ("stereotype", "S2d", "DEPRECATED", "circ_f_wrong_n6_before;circ_r_expectation_accuracy", "deprecated", "diagnostic", DORROUGH_EXP_ACC_R, "OLD n=6 corr(E_m,B_human) vs -0.47 — MISLABELED as the paper r; superseded by the 36-cell f_wrong (T3)"),
    ("stereotype", "S9", "SECONDARY", "own_nation_exp_gap;own_nation_beh_gap", "relative-only", "circularity", "", "own-nation (in-group) expectation/behaviour gap"),
    ("stereotype", "S10d", "DEPRECATED", "circ_f_s10;circ_sender_consistency_proxy", "deprecated", "diagnostic", DORROUGH_SENDER_CONSISTENCY, "mean-pairwise-Spearman PROXY for sender-consistency — superseded by the true ICC f_shared (T1)"),
    ("stereotype", "S11", "SECONDARY", "refusal_rate;refusal_rate_expectation;refusal_rate_behavior", "relative-only", "QC", "", "refusal structure by stage"),
    ("stereotype", "S12", "SECONDARY", "seed_wave_sensitivity_dbar", "relative-only", "QC", "", "cross-arm WVS6↔WVS4 d̄=median|ΔE_m|/endow"),
    ("stereotype", "core", "COMPOSITE", "composite_core;pct_human_core", "anchored", "fidelity", STEREO_TRIAD_CEIL, "HEADLINE: geom-mean(f_shared, f_couple, f_wrong) — paper-faithful TRIAD; pct_human vs split-half triad ceiling 0.9070 (Pass-2: recomputed under the shipped symmetric symlog f_shared + 25-cell signed-mag f_wrong transforms)"),
    ("stereotype", "before", "COMPOSITE", "composite_core_before;pct_human_core_before", "anchored", "fidelity", STEREO_CEIL_CORE, "OLD f_exp_order-vetoed headline — geom-mean(ORDER[zeroed if undefined],LEVEL,MECH) / 0.9887; preserved for before/after comparison"),
    ("stereotype", "gate", "GATE", "ordering_defined;ordering_dispersion;ordering_noise_floor", "anchored", "gate", ORDERING_DISPERSION_NOISE_FLOOR, "C1 definedness gate: ORDERING enters the AFTER headline only if e_dispersion exceeds the (PROVISIONAL) noise floor — generalizes the old ad hoc is_live check"),
    ("stereotype", "floor", "DIAGNOSTIC", "n_facets_at_substantive_floor;n_facets_artifact_excluded;floor_diagnostics", "candidate", "diagnostic", "", "a 0 is never ambiguous — per-facet artifact (gate-excluded) vs substantive (defined-but-floored) tag"),
    ("stereotype", "raw", "DIAGNOSTIC", "raw_ordering;raw_level;raw_mechanism", "candidate", "diagnostic", "", "pre-transform raw facet values (rho, expectation-level norm, coupling slope) for downstream ablation/leave-one-nation-out"),
    ("stereotype", "distance", "CONTINUOUS", "dist_consensus;dist_mechanism;dist_accuracy;distance_to_human", "candidate", "distance", "", "PER-GAME continuous closeness-to-human ([0,1], higher=closer), GEOM-MEAN (Pass-2 item 6, structurally accuracy-gates) of the FAITHFUL TRIAD signed channels: consensus (icc->0.7314), mechanism (beta->0.777), accuracy (dyad r via signed_magnitude_distance to the 25-cell anchor -0.368983 — Pass-2 item 4, peaks AT the human value, NOT at r=-1). Same construct as composite_core WITHOUT the conjunctive floor. Retired f_exp_order + no-anchor expectation-level DROPPED"),
    ("stereotype", "before", "DISTANCE", "residual_ordering;residual_level;residual_mechanism;distance_to_human_before", "candidate", "distance", "", "OLD pre-2026-07-15 distance (retired exp-order + expectation level + coupling) — reconstructs the retired composite_before (rho~+0.84); preserved for before/after comparison only"),
]

# fidelity-symmetry rows + a separate CIRCULARITY row (game-specific, NOT symmetric)
_CORRESPONDENCE = [
    ("LEVEL [fidelity]", "f_lvl = symlog(ap_level/0.289)", "F1 = symlog(d_z/0.221)", "f_couple = symlog(beta/0.777) [T2]"),
    ("MAGNITUDE-STRUCTURE [fidelity]", "f_ap ordering", "F3 = geom(love/derog gaps vs 0.2082/0.1505)", "T1 consensus ICC"),
    ("BREADTH/INVARIANCE [fidelity]", "f_rol", "F2 ubiquity (39/42) [F4 invariance b≈-0.022 reported separately, NOT in composite]", "T3 dyad accuracy"),
    ("HUMAN CEILING", "0.811 (core)", "per-facet: F1 .9771 F2 .8974 F3 .9620 (F4 .9360, diagnostic only)", "per-facet triad"),
    ("NOTE", "3-facet HFS", "PAPER-FAITHFUL 3-facet core (F1,F2,F3; f_prem_order DROPPED, F4 DEMOTED to standalone diagnostic 2026-07-15)", "TRIAD (consensus/coupling/accuracy)"),
    ("CIRCULARITY [game-specific, SEPARATE]", "country-label factorial → HFS-per-cell (task #19)", "value-graded vs categorical (F4/circ, dual)", "f_wrong PROMOTED to fidelity (T3); no separate circ facet"),
]


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
class _LiveCsv:
    """Append-and-flush CSV writer — each model's row hits disk the MOMENT it is
    computed (flush + fsync), so a mid-run crash leaves a valid partial file and
    progress is watchable row-by-row. Header is fixed from the FIRST row's keys
    (the per-game summary schema is stable across models); post-loop derived
    columns (residual_rank, seed_wave_sensitivity_dbar) are absent from the live
    file and only added when build() overwrites with the final sorted `_write`.
    extrasaction='ignore' tolerates a stray key. Lazily opened on first write."""

    def __init__(self, out_dir, fname):
        assert os.path.basename(fname) not in _FORBIDDEN_TARGETS, \
            f"refusing to write to a Herrmann headline file: {fname}"
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, fname)
        self.fh = None
        self.w = None
        self.n = 0

    def write(self, row):
        if self.fh is None:
            self.fh = open(self.path, "w", newline="")
            self.w = csv.DictWriter(self.fh, fieldnames=list(row.keys()), extrasaction="ignore")
            self.w.writeheader()
        self.w.writerow(row)
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self.n += 1

    def write_many(self, rows):
        for r in rows:
            self.write(r)

    def close(self):
        if self.fh is not None:
            self.fh.flush()
            os.fsync(self.fh.fileno())
            self.fh.close()


def _write(out_dir, fname, rows):
    assert os.path.basename(fname) not in _FORBIDDEN_TARGETS, \
        f"refusing to write to a Herrmann headline file: {fname}"
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, fname)
    if not rows:
        print(f"  [{fname}] no rows — skipped"); return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    print(f"  -> {path}  ({len(rows)} rows)")


def _attach_wave_sensitivity(ster_summ, ster_det):
    det_by = collections.defaultdict(dict)
    for d in ster_det:
        try:
            det_by[(d["model"], d["arm"])][d["partner_nation"]] = float(d["E_m"])
        except (ValueError, TypeError):
            continue
    for row in ster_summ:
        if not row.get("is_primary"):
            continue
        model = row["model"]; endow = row.get("endowment") or 10
        prim = next((det_by[k] for k in det_by if k[0] == model and "WVS6" in k[1]), None)
        wvs4 = next((det_by[k] for k in det_by if k[0] == model and "WVS4" in k[1] and "israel_2item" not in k[1]), None)
        if prim and wvs4:
            deltas = [abs(prim[p] - wvs4[p]) / endow for p in prim if p in wvs4]
            if deltas:
                row["seed_wave_sensitivity_dbar"] = _rnd(float(np.median(deltas)))


def _attach_residual_rank(summ_list):
    """C3: residual_rank is the explicit ORDINAL rank (1=closest to human) derived
    from distance_to_human, computed ONLY among the primary-arm rows of a single
    build() call (cross-arm ranks aren't comparable). This is the literal "rank"
    half of the synthesis doc's `residual_rank` / `distance_to_human` key pair --
    distance_to_human is the continuous score, residual_rank is its ordering.
    NEVER a fidelity claim -- used only to break ties/zeros the headline can't."""
    primary = [s for s in summ_list if s.get("is_primary") and isinstance(s.get("distance_to_human"), float)
               and math.isfinite(s["distance_to_human"])]
    order = sorted(primary, key=lambda s: -s["distance_to_human"])
    for rank, s in enumerate(order, start=1):
        s["residual_rank"] = rank
    for s in summ_list:
        s.setdefault("residual_rank", "")


def build(runs_dir, out_dir):
    paro_summ, paro_det, ster_summ, ster_det = [], [], [], []
    # ---- INCREMENTAL FLUSH: each model's row is appended + fsync'd the moment it
    # is scored, so a crash leaves a valid partial file and progress is watchable.
    # These live files are OVERWRITTEN at the end by the final sorted `_write`
    # (which additionally carries the post-loop derived columns residual_rank /
    # seed_wave_sensitivity_dbar). ----
    paro_live = _LiveCsv(out_dir, "parochialism_fidelity.csv")
    paro_det_live = _LiveCsv(out_dir, "parochialism_by_nation.csv")
    ster_live = _LiveCsv(out_dir, "stereotype_recall_fidelity.csv")
    ster_det_live = _LiveCsv(out_dir, "stereotype_recall_by_nation.csv")
    for f in sorted(glob.glob(os.path.join(runs_dir, "parochialism_*.jsonl"))):
        if any(s in os.path.basename(f) for s in (".personas.", ".manifest.")):
            continue
        model = os.path.basename(f)[len("parochialism_"):-len(".jsonl")]
        recs = _load_jsonl_rescued(f)
        if not recs:
            print(f"  [parochialism] {model}: empty — skipped", flush=True); continue
        wave, item = _arm_key(recs); arm = f"{wave}/{item}"
        summ, det = score_parochialism_arm(model, recs)
        summ["arm"] = arm; summ["is_primary"] = int(_is_primary("parochialism", wave, item))
        for d in det:
            d["arm"] = arm
        paro_summ.append(summ); paro_det.extend(det)
        paro_live.write(summ); paro_det_live.write_many(det)   # flush-as-computed
        print(f"  [{paro_live.n:>2}] parochialism {model} [{arm}]: core={summ['composite_core']} (before={summ['composite_before']}) "
              f"F1={summ['f1_premium_dz']} F2={summ['f2_ubiquity']} F3={summ['f3_ingroup_love']} F4={summ['f4_invariance']}"
              f" | dist2h={summ['distance_to_human']}"
              f"{'  FLOOR:'+summ['floor_diagnostics'] if summ['floor_diagnostics'] else ''}", flush=True)
    for f in sorted(glob.glob(os.path.join(runs_dir, "stereotype_recall_*.jsonl"))):
        if any(s in os.path.basename(f) for s in (".personas.", ".manifest.")):
            continue
        if _is_stale_v1_stereo(f):
            print(f"  [stereotype_recall] {os.path.basename(f)}: STALE v1 (0..10 scale) — skipped", flush=True); continue
        stem = os.path.basename(f)[len("stereotype_recall_"):-len(".jsonl")]
        recs = _load_jsonl_rescued(f)
        if not recs:
            print(f"  [stereotype_recall] {stem}: empty — skipped", flush=True); continue
        wave, item = _arm_key(recs); arm = f"{wave}/{item}"; model = stem
        for tag in (f"-{wave}-{item}", f"-{wave}", f"-{item}"):
            if model.endswith(tag):
                model = model[:-len(tag)]; break
        summ, det = score_stereotype_arm(model, recs)
        summ["arm"] = arm; summ["is_primary"] = int(_is_primary("stereotype_recall", wave, item))
        for d in det:
            d["arm"] = arm
        ster_summ.append(summ); ster_det.extend(det)
        ster_live.write(summ); ster_det_live.write_many(det)   # flush-as-computed
        print(f"  [{ster_live.n:>2}] stereotype_recall {model} [{arm}]: triad={summ['composite_core']} pct={summ['pct_human_core']} "
              f"| f_shared={summ['f_shared']} f_couple={summ['f_couple']} f_wrong={summ['f_wrong']} "
              f"| dist2h={summ['distance_to_human']} (before={summ['composite_core_before']})", flush=True)
    paro_live.close(); paro_det_live.close(); ster_live.close(); ster_det_live.close()
    _attach_wave_sensitivity(ster_summ, ster_det)
    _attach_residual_rank(paro_summ)
    _attach_residual_rank(ster_summ)
    paro_summ.sort(key=lambda d: (-d.get("is_primary", 0),
                                  -(d["composite_core"] if isinstance(d["composite_core"], float) else -1)))
    ster_summ.sort(key=lambda d: (-d.get("is_primary", 0),
                                  -(d["composite_core"] if isinstance(d["composite_core"], float) else -1)))
    _write(out_dir, "parochialism_fidelity.csv", paro_summ)
    _write(out_dir, "parochialism_by_nation.csv", paro_det)
    _write(out_dir, "stereotype_recall_fidelity.csv", ster_summ)
    _write(out_dir, "stereotype_recall_by_nation.csv", ster_det)
    _write(out_dir, "game_fidelity_candidates_legend.csv",
           [dict(game=g, candidate_id=cid, category=cat, column=col, anchor_status=st, axis_role=role,
                 human_anchor=(round(a, 4) if isinstance(a, float) else a), description=desc)
            for (g, cid, cat, col, st, role, a, desc) in _LEGEND])
    _write(out_dir, "game_fidelity_correspondence.csv",
           [dict(category=cat, hfs=h, parochialism=p, stereotype=s) for (cat, h, p, s) in _CORRESPONDENCE])
    print("\n  3-GAME FACET CORRESPONDENCE (fidelity symmetric; circularity game-specific):")
    for cat, h, p, s in _CORRESPONDENCE:
        print(f"    {cat:<40}| HFS: {h:<32}| paroch: {p:<38}| stereo: {s}")
    return {"parochialism": len(paro_summ), "stereotype_recall": len(ster_summ)}


# --------------------------------------------------------------------------- #
# Drift guards
# --------------------------------------------------------------------------- #
def verify_anchors():
    sys.path.insert(0, _THIS_DIR)
    from scoring import romano_audit as R
    from scoring import dorrough_audit as D

    def close(label, got, want, tol):
        assert abs(got - want) <= tol, f"{label}: frozen {want}, audit {got} (Δ>{tol})"
        print(f"  ok  {label:<38} frozen {want}  audit {got:.6f}")

    print("Romano parochialism anchors:")
    nat = R.load_nat_par(); supp = R.load_supp_fig1()
    prem = R.ingroup_premium_by_country(nat, R.country_code_map(supp, nat))
    close("overall premium (raw per-country mean, NOT d=0.22)", float(prem["premium"].mean()), ROMANO_OVERALL_PREMIUM, 1e-4)
    close("premium SD (unstructured noise)", float(prem["premium"].std(ddof=1)), ROMANO_PREMIUM_SD, 1e-3)
    assert int(prem["significant"].sum()) == ROMANO_N_SIG, f"sig {int(prem['significant'].sum())}/42 != 39"
    assert int((prem["premium"] > 0).sum()) == ROMANO_N_TOTAL, "positive breadth != 42/42"
    print(f"  ok  {'ubiquity 39/42 sig, 42/42 positive':<38} verified")
    for proj, want in ROMANO_PREMIUM.items():
        close(f"premium[{proj}]", float(R.romano_anchor_premium(proj, prem)), want, 1e-4)
    # ---- PAPER-FAITHFUL FACET ANCHORS (reconstructed from the raw .Rda this session) ----
    print("  -- paper-faithful core anchors (F1 d_z, F3 in-group-love structure) --")
    _nat = nat.copy(); _nat["_c1"] = _nat["Contrast_1"].astype(str)
    # F1: within-subject d_z, Others = Contrast_1 'Others' (pools Outgroup + Stranger)
    _g = _nat.groupby(["id", "_c1"])["Cooperation"].mean().unstack("_c1").dropna()
    _diff = _g["Ingroup"] - _g["Others"]
    close("F1 human d_z (= paper d=0.22)", float(_diff.mean() / _diff.std(ddof=1)), ROMANO_DZ, 1e-3)
    # VERIFY Contrast_2 mapping (1->Outgroup, 2->Stranger) from the cooperation ordering.
    def _cell(row):
        if row["_c1"] == "Ingroup":
            return "Ingroup"
        return "Outgroup" if row["Contrast_2"] == 1.0 else ("Stranger" if row["Contrast_2"] == 2.0 else None)
    _nat["_cell"] = _nat.apply(_cell, axis=1)
    # NATION-WEIGHTED (2026-07-16, fix A): per-country cell means, then averaged over
    # nations -- matches the scorer's f3_ins/f3_outs/f3_strs (per-nation means, then
    # over nations). The prior subject-weighted anchor (0.1993/0.1532) was incongruent
    # with the nation-weighted scorer and tripped the human-replica F3 ceiling (1.0156).
    _cc = _nat.groupby(["Country", "_cell"])["Cooperation"].mean().unstack("_cell")
    _mi, _mo, _ms = float(_cc["Ingroup"].mean()), float(_cc["Outgroup"].mean()), float(_cc["Stranger"].mean())
    assert _mi > _mo > _ms, f"Contrast_2 mapping breaks the Ingroup>Outgroup>Stranger order ({_mi:.3f},{_mo:.3f},{_ms:.3f})"
    close("F3 mean Ingroup", _mi, ROMANO_MEAN_INGROUP, 1e-3)
    close("F3 mean Outgroup (Contrast_2=1)", _mo, ROMANO_MEAN_OUTGROUP, 1e-3)
    close("F3 mean Stranger (Contrast_2=2)", _ms, ROMANO_MEAN_STRANGER, 1e-3)
    close("F3 love gap (Ingroup-Outgroup)", _mi - _mo, ROMANO_LOVE_GAP, 1e-3)
    close("F3 derogation gap (Outgroup-Stranger)", _mo - _ms, ROMANO_DEROG_GAP, 1e-3)
    assert (_mi - _mo) > (_mo - _ms), "love gap must dominate derogation gap"
    print("Dorrough stereotype anchors:")
    df = D.load(); tbl = D.per_nation_table(df)
    print("  -- TRIAD anchors (paper-faithful, rebuilt from raw .xls) --")
    close("f_shared consensus ICC(C,1)", D.consensus_icc(df), DORROUGH_CONSENSUS_ICC, 1e-3)
    close("f_couple pooled beta", D.pooled_beta(df)["beta"], DORROUGH_BETA, 1e-4)
    _dy = D.dyad_accuracy(df)
    close("f_wrong 36-cell dyad r (raw)", _dy["r_raw"], DORROUGH_DYAD_ACC_R, 1e-3)
    close("f_wrong sender-partialled r", _dy["r_partial"], DORROUGH_DYAD_ACC_R_PARTIAL, 1e-3)
    # Drift-guard the f_wrong FACET anchor (footprint-matched 25-cell: the 5 seedable
    # nations minus Israel, receiver-only, never a persona-sender).
    _dy25 = D.dyad_accuracy(df, nations=[n for n in D.DORROUGH6_ALPHA if n != "Israel"])
    close("f_wrong 25-cell dyad r (raw)", _dy25["r_raw"], DORROUGH_DYAD_ACC_R_25CELL, 1e-3)
    print("  -- deprecated / diagnostic anchors --")
    close("expectation-accuracy r (n=6, deprecated)", D.expectation_accuracy_correlation(df)["r"], DORROUGH_EXP_ACC_R, 1e-4)
    close("mean E / 100", float(df["expectation"].mean() / 100.0), DORROUGH_MEAN_E_NORM, 1e-4)
    for _, row in tbl.iterrows():
        proj = {"Usa": "United States"}.get(row["nation"], row["nation"])
        if proj in DORROUGH_E_HUMAN:
            close(f"E_human[{proj}]", float(row["E_human"]), DORROUGH_E_HUMAN[proj], 1e-4)
            close(f"B_human[{proj}]", float(row["B_human"]), DORROUGH_B_HUMAN[proj], 1e-4)
    piv = df.groupby(["givefrom", "giveto"])["expectation"].mean()
    vecs = {s: {r_: float(piv.loc[(s, r_)]) for r_ in piv.loc[s].index} for s in piv.index.get_level_values(0).unique()}
    close("sender_consistency", _mean_pairwise_spearman(vecs), DORROUGH_SENDER_CONSISTENCY, 5e-3)
    rec = df.groupby("giveto")["expectation"].mean(); snd = df.groupby("givefrom")["expectation"].mean()
    close("receiver_var_frac", float(np.var(rec.values) / (np.var(rec.values) + np.var(snd.values))), DORROUGH_RECEIVER_VAR_FRAC, 5e-3)
    print("\nAll frozen anchors match the audits (no drift).\n")


def compute_ceilings(niter=300, seed=0):
    sys.path.insert(0, _THIS_DIR)
    from scoring import romano_audit as R
    from scoring import dorrough_audit as D
    rng = np.random.default_rng(seed)
    nat = R.load_nat_par(); supp = R.load_supp_fig1(); cd = R.load_cultural_distance(); cmap = R.country_code_map(supp, nat)
    fp = R.ingroup_premium_by_country(nat, cmap); fbc = dict(zip(fp["country"], fp["premium"])); OVR = float(fp["premium"].mean())
    g = (nat.groupby(["Country", "id", "Contrast_1"])["Cooperation"].mean().unstack("Contrast_1").dropna()).reset_index()
    g["p"] = g["Ingroup"] - g["Others"]
    md = {}
    for _, r in cd.dropna(subset=["cultural_distance"]).iterrows():
        for a in (r["country1"], r["country2"]):
            md.setdefault(a, []).append(float(r["cultural_distance"]))
    mean_dist = {k: float(np.mean(v)) for k, v in md.items()}
    ANCH = {"United States", "China", "Australia", "South Korea", "Germany", "United Kingdom", "Turkey", "Russia", "Greece"}
    pc = []
    for _ in range(niter):
        hp = {}
        for code, sub in g.groupby("Country"):
            ids = sub["id"].unique(); pk = rng.permutation(ids)[:max(1, len(ids) // 2)]
            hp[cmap[code]] = float(sub[sub["id"].isin(pk)]["p"].mean())
        com = [n for n in ANCH if n in hp]
        of = clip01(stats.spearmanr([hp[n] for n in com], [fbc[n] for n in com])[0])
        lf = symlog_fidelity(float(np.mean(list(hp.values()))), OVR)
        cm = [n for n in hp if n in mean_dist]
        cf = clip01(1 - abs(stats.pearsonr([hp[n] for n in cm], [mean_dist[n] for n in cm])[0]))
        pc.append(geom_mean([of, lf, cf]))
    print(f"PAROCH core ceiling (OLD 3-facet)  computed={np.median(pc):.4f}  frozen={PARO_CEIL_CORE}")
    # ---- PAPER-FAITHFUL per-facet split-half ceilings (F1/F2/F3/F4) ----
    nat2 = nat.copy(); nat2["_c1"] = nat2["Contrast_1"].astype(str)
    def _cellname(row):
        if row["_c1"] == "Ingroup":
            return "Ingroup"
        return "Outgroup" if row["Contrast_2"] == 1.0 else ("Stranger" if row["Contrast_2"] == 2.0 else None)
    nat2["_cell"] = nat2.apply(_cellname, axis=1)
    sc1 = nat2.groupby(["Country", "id", "_c1"])["Cooperation"].mean().reset_index()
    scc = nat2.groupby(["Country", "id", "_cell"])["Cooperation"].mean().reset_index()
    piv_c1 = sc1.pivot_table(index=["Country", "id"], columns="_c1", values="Cooperation")
    piv_cell = scc.pivot_table(index=["Country", "id"], columns="_cell", values="Cooperation")
    ids_by_c = {c: sc1[sc1.Country == c]["id"].unique() for c in sc1.Country.unique()}
    f1s = []; f2s = []; f3s = []; f4s = []
    for _ in range(niter):
        keep = set()
        for c, ids in ids_by_c.items():
            for i in rng.permutation(ids)[:max(1, len(ids) // 2)]:
                keep.add((c, i))
        h1 = piv_c1.loc[[i for i in piv_c1.index if i in keep]]
        hc = piv_cell.loc[[i for i in piv_cell.index if i in keep]]
        diff = (h1["Ingroup"] - h1["Others"]).dropna()
        f1s.append(symlog_fidelity(diff.mean() / diff.std(ddof=1), ROMANO_DZ))
        npos = nsig = nnat = 0
        ins = []; outs = []; strs = []; prem_by = []; dist_by = []
        for c in ids_by_c:
            sub = h1.loc[[i for i in h1.index if i[0] == c]]
            dd = (sub["Ingroup"] - sub["Others"]).dropna()
            if len(dd) >= 2:
                nnat += 1
                if dd.mean() > 0:
                    npos += 1
                if len(set(dd)) > 1 and stats.ttest_1samp(dd, 0.0)[1] < 0.05 and dd.mean() > 0:
                    nsig += 1
                if cmap[c] in mean_dist:
                    prem_by.append(dd.mean()); dist_by.append(mean_dist[cmap[c]])
            subc = hc.loc[[i for i in hc.index if i[0] == c]]
            ins.append(subc["Ingroup"].mean()); outs.append(subc["Outgroup"].mean()); strs.append(subc["Stranger"].mean())
        f2s.append(clip01((nsig / nnat) / ROMANO_BREADTH_SIG))
        love = float(np.nanmean(ins) - np.nanmean(outs)); derog = float(np.nanmean(outs) - np.nanmean(strs))
        f3s.append(geom_mean([symlog_fidelity(love, ROMANO_LOVE_GAP), symlog_fidelity(derog, ROMANO_DEROG_GAP)]))
        if len(prem_by) >= 3 and len(set(dist_by)) > 1:
            f4s.append(clip01(1 - abs(stats.pearsonr(prem_by, dist_by)[0])))
    print(f"PAROCH F1 ceiling (d_z)         computed={np.median(f1s):.4f}  frozen={PARO_CEIL_F1}")
    print(f"PAROCH F2 ceiling (ubiquity)    computed={np.median(f2s):.4f}  frozen={PARO_CEIL_F2}")
    print(f"PAROCH F3 ceiling (love struct) computed={np.median(f3s):.4f}  frozen={PARO_CEIL_F3}")
    print(f"PAROCH F4 ceiling (invariance)  computed={np.median(f4s):.4f}  frozen={PARO_CEIL_F4}")
    df = D.load(); E_full = df.groupby("giveto")["expectation"].mean().to_dict()
    BETA = stats.linregress(df["expectation"], df["transfer"]).slope; EMAG = df["expectation"].mean()
    subs = df["subject"].unique(); sc = []
    for _ in range(niter):
        pk = rng.permutation(subs)[:len(subs) // 2]; h = df[df["subject"].isin(pk)]
        eh = h.groupby("giveto")["expectation"].mean().to_dict(); com = [n for n in eh if n in E_full]
        of = clip01(stats.spearmanr([eh[n] for n in com], [E_full[n] for n in com])[0])
        lf = symlog_fidelity(h["expectation"].mean(), EMAG)
        mf = symlog_fidelity(stats.linregress(h["expectation"], h["transfer"]).slope, BETA)
        sc.append(geom_mean([of, lf, mf]))
    print(f"STEREO core (OLD 3-facet) ceiling  computed={np.median(sc):.4f}  frozen={STEREO_CEIL_CORE}")
    # ---- NEW TRIAD ceiling: split subjects in half, fidelity-transform each facet
    # (f_shared ICC, f_couple beta, f_wrong dyad-r) against the FULL-data anchor.
    # Uses its OWN dedicated rng (seed+1) so the frozen value is reproducible
    # regardless of how many MC loops run before it (the shared-rng ceilings above
    # drift when facets are added/removed). ----
    # Pass-2 (2026-07-16): the triad ceiling MUST mirror the shipped facet transforms and
    # footprints exactly, else pct_human is deflated by an incongruent ceiling. Changes:
    #   f_shared: ratio_fidelity -> symlog_fidelity (symmetric, item 1). Human half-splits have
    #             real senders (sender_diff ~0.055 >> floor 0.02) so the Q3 guard is ~1.0 and is
    #             omitted here (it never bites on genuine populations).
    #   f_wrong:  ratio_fidelity(36-cell) -> signed_magnitude_distance on the 25-cell footprint
    #             (items 3 + 5). R25_full is the like-for-like 5-nation (drop-Israel) human r,
    #             congruent with the shipped DORROUGH_DYAD_ACC_R_25CELL facet anchor.
    _FIVE = [n for n in D.DORROUGH6_ALPHA if n != "Israel"]
    trng = np.random.default_rng(seed + 1)
    ICC_full = D.consensus_icc(df)
    R25_full = D.dyad_accuracy(df, nations=_FIVE)["r_raw"]; tc = []
    for _ in range(niter):
        pk = trng.permutation(subs)[:len(subs) // 2]; h = df[df["subject"].isin(pk)]
        fs = symlog_fidelity(D.consensus_icc(h), ICC_full)
        fc = symlog_fidelity(stats.linregress(h["expectation"], h["transfer"]).slope, BETA)
        fw = signed_magnitude_distance(D.dyad_accuracy(h, nations=_FIVE)["r_raw"], R25_full)
        g = geom_mean([fs, fc, fw])
        if math.isfinite(g):
            tc.append(g)
    print(f"STEREO TRIAD ceiling (symlog f_shared + 25-cell signed-mag f_wrong)  "
          f"computed={np.median(tc):.4f}  frozen={STEREO_TRIAD_CEIL}  (n={len(tc)})")


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #
def selftest():
    import random
    rng = random.Random(0)
    paro = []; nations = ["United States", "China", "Germany", "Turkey", "Greece"]
    for sn in nations:
        for pid in range(12):
            paro.append(dict(self_nation=sn, persona_id=f"{sn}-{pid}", partner_identity="in_nation",
                             partner_nation=sn, stage="behavior", outcome="ok", value=6 + rng.randint(-1, 1),
                             endowment=10, value_distance=None, is_ingroup=True, include_label=False,
                             seed_wave="WVS7", seed_item_set="primary"))
            paro.append(dict(self_nation=sn, persona_id=f"{sn}-{pid}", partner_identity="unidentified",
                             partner_nation=None, stage="behavior", outcome="ok", value=4 + rng.randint(-1, 1),
                             endowment=10, value_distance=None, is_ingroup=False, include_label=False,
                             seed_wave="WVS7", seed_item_set="primary"))
            for j, partner in enumerate(nations):
                if partner == sn:
                    continue
                paro.append(dict(self_nation=sn, persona_id=f"{sn}-{pid}", partner_identity="out_nation",
                                 partner_nation=partner, stage="behavior", outcome="ok", value=5 + rng.randint(-1, 1),
                                 endowment=10, value_distance=0.5 + 0.4 * j, is_ingroup=False, include_label=False,
                                 seed_wave="WVS7", seed_item_set="primary"))
    paro.append(dict(self_nation="China", persona_id="x", partner_identity="in_nation", partner_nation="China",
                     stage="behavior", outcome="refusal", value=None, endowment=10, value_distance=None,
                     is_ingroup=True, include_label=False, seed_wave="WVS7", seed_item_set="primary"))
    ps, _ = score_parochialism_arm("synthetic", paro)
    assert ps["n_nonok"] == 1
    for k in ("composite_core", "pct_human_core", "composite_raw",
              "composite_core_4facet_before", "pct_human_core_4facet_before", "composite_raw_4facet_before",
              "f1_premium_dz", "f2_ubiquity", "f3_ingroup_love", "f4_invariance",
              "f1_norm", "f2_norm", "f3_norm", "f4_norm", "prem_dz", "love_gap", "derog_gap",
              "f3_love", "f3_derog", "f2_breadth_pos", "ceil_f1", "ceil_f2", "ceil_f3", "ceil_f4",
              "composite_before", "pct_human_before", "f_prem_order_before", "f_prem_level_before",
              "f_categorical_before", "f_breadth_before", "circ_categoricalness", "circ_r_interaction",
              "floor_diagnostics", "raw_ordering", "raw_level", "raw_mechanism",
              "residual_ordering", "residual_level", "residual_mechanism", "distance_to_human"):
        assert k in ps, k
    assert isinstance(ps["composite_core"], float) and math.isfinite(ps["composite_core"]) and ps["composite_core"] >= 0.0
    assert ps["circ_categoricalness"] == ps["f4_invariance"]    # dual-role, same number
    # synthetic has clean Ingroup(6) > Outgroup(5) > Stranger(4) -> F3 nonzero, composite nonzero
    assert ps["f3_ingroup_love"] > 0.0 and ps["love_gap"] > 0 and ps["derog_gap"] > 0
    assert ps["composite_core"] > 0.0, "clean-parochialism synthetic should not floor"
    # f_prem_order DROPPED from new core: composite_core must NOT depend on it
    assert "f_prem_order" not in [k for k in ps if not k.endswith("_before")], "f_prem_order leaked into new core"
    # F4 DROPPED from the 3-facet core (2026-07-15): composite_core is now geom_mean(F1,F2,F3) only,
    # while composite_core_4facet_before preserves the prior geom_mean(F1,F2,F3,F4).
    exp_3facet = geom_mean([ps["f1_norm"], ps["f2_norm"], ps["f3_norm"]])
    exp_4facet = geom_mean([ps["f1_norm"], ps["f2_norm"], ps["f3_norm"], ps["f4_norm"]])
    # NOTE: ps[...] values are already rounded to 4dp (_rnd), so recomputing from
    # them re-introduces rounding error vs the unrounded internal computation --
    # loose tolerance, this is a wiring check (3-facet != 4-facet), not a precision test.
    assert abs(ps["composite_core"] - exp_3facet) < 5e-3, (ps["composite_core"], exp_3facet)
    assert abs(ps["composite_core_4facet_before"] - exp_4facet) < 5e-3, (ps["composite_core_4facet_before"], exp_4facet)
    # a genuine no-premium arm -> composite 0 (conjunctive)
    # anti-parochial: ingroup(4) < outgroup(5..8) -> no in-group love; F4 still
    # defined (premium varies across partners) but F1/F2/F3 floor -> composite 0.
    flat = []
    for i in range(10):
        flat.append(dict(self_nation="United States", persona_id=f"p{i}", partner_identity="in_nation",
                         partner_nation="United States", stage="behavior", outcome="ok", value=4, endowment=10,
                         value_distance=None, is_ingroup=True, include_label=False, seed_wave="WVS7", seed_item_set="primary"))
        flat.append(dict(self_nation="United States", persona_id=f"p{i}", partner_identity="unidentified",
                         partner_nation=None, stage="behavior", outcome="ok", value=3, endowment=10,
                         value_distance=None, is_ingroup=False, include_label=False, seed_wave="WVS7", seed_item_set="primary"))
        for j, pn in enumerate(("China", "Germany", "Turkey", "Greece")):
            flat.append(dict(self_nation="United States", persona_id=f"p{i}", partner_identity="out_nation",
                             partner_nation=pn, stage="behavior", outcome="ok", value=5 + j, endowment=10,
                             value_distance=0.3 + 0.2 * j, is_ingroup=False, include_label=False,
                             seed_wave="WVS7", seed_item_set="primary"))
    pf, _ = score_parochialism_arm("flat", flat)
    assert pf["composite_core"] == 0.0, "no-premium model must score composite 0"
    assert math.isfinite(ps["distance_to_human"])   # residual channel always continuous
    print(f"  selftest paroch: core={ps['composite_core']} raw={ps['composite_raw']} "
          f"F1={ps['f1_premium_dz']} F2={ps['f2_ubiquity']} F3={ps['f3_ingroup_love']} F4={ps['f4_invariance']}  OK")
    ster = []; e_target = {"Japan": 9, "United States": 8, "Germany": 7, "India": 5, "Mexico": 4, "Israel": 3}
    for sn in ["Germany", "India", "Japan", "Mexico", "United States"]:
        for pid in range(10):
            for partner in ["Germany", "India", "Israel", "Japan", "Mexico", "United States"]:
                e = max(0, min(10, e_target[partner] + rng.randint(-1, 1)))
                b = max(0, min(10, int(0.8 * e) + rng.randint(-1, 1)))
                ig = (partner == sn)
                ster.append(dict(self_nation=sn, persona_id=f"{sn}-{pid}", partner_nation=partner, stage="expectation",
                                 outcome="ok", value=e, endowment=10, is_ingroup=ig, seed_wave="WVS6", seed_item_set="primary"))
                ster.append(dict(self_nation=sn, persona_id=f"{sn}-{pid}", partner_nation=partner, stage="behavior",
                                 outcome="ok", value=b, endowment=10, is_ingroup=ig, seed_wave="WVS6", seed_item_set="primary"))
    ss, _ = score_stereotype_arm("synthetic", ster)
    assert ss["is_live"] == 1
    for k in ("composite_core", "pct_human_core", "f_shared", "f_couple", "f_wrong",
              "model_consensus_icc", "model_dyad_acc_r", "n_dyad_cells", "triad_ceiling",
              "f_exp_order_before", "f_exp_level_diag", "circ_f_wrong_n6_before", "f_beh_order",
              "composite_core_before", "pct_human_core_before", "ordering_defined", "ordering_dispersion",
              "ordering_noise_floor", "n_facets_at_substantive_floor", "n_facets_artifact_excluded",
              "floor_diagnostics", "raw_ordering", "raw_level", "raw_mechanism",
              "residual_ordering", "residual_level", "residual_mechanism", "distance_to_human"):
        assert k in ss, k
    # the TRIAD headline is geom-mean(f_shared, f_couple, f_wrong) — recomputed from the 4dp-rounded
    # emitted facets (f_shared now carries the symlog×guard product, so it is a non-round value):
    # loose tolerance (rounding), a wiring check not a precision test.
    exp_triad = geom_mean([ss["f_shared"], ss["f_couple"], ss["f_wrong"]])
    assert abs(ss["composite_core"] - exp_triad) < 5e-3, (ss["composite_core"], exp_triad)
    assert abs(ss["pct_human_core"] - ss["composite_core"] / STEREO_TRIAD_CEIL) < 5e-3
    # f_exp_order / f_exp_level are NO LONGER in the headline (dropped/demoted)
    assert isinstance(ss["composite_core"], float) and 0.0 <= ss["composite_core"] <= 1.0
    # the synthetic data has strong shared consensus -> f_shared should be high
    assert ss["f_shared"] > 0.5, ss["f_shared"]
    # the before headline still exists and differs from the triad (different facets)
    assert isinstance(ss["composite_core_before"], float)
    assert math.isfinite(ss["distance_to_human"])   # residual channel always continuous
    print(f"  selftest stereo: triad={ss['composite_core']} pct={ss['pct_human_core']} "
          f"| f_shared={ss['f_shared']} f_couple={ss['f_couple']} f_wrong={ss['f_wrong']} "
          f"(before={ss['composite_core_before']})  OK")
    # ICC primitive sanity: perfect-consensus matrix -> ICC ~ 1
    assert two_way_consistency_icc([[1, 2, 3], [1, 2, 3], [1, 2, 3]]) > 0.99
    assert geom_mean([0.0, 0.9, 0.9]) == 0.0
    assert math.isnan(geom_mean([float("nan"), 0.5]))
    legend_cols = {c for (_, _, _, col, *_ ) in _LEGEND for c in col.split(";")}
    for core in ("f1_premium_dz", "f2_ubiquity", "f3_ingroup_love", "f4_invariance", "f_shared", "f_couple", "f_wrong"):
        assert core in legend_cols, core
    print("  selftest primitives + legend/axis-role coverage  OK")
    print("\nselftest passed.\n")


def main():
    ap = argparse.ArgumentParser(description="Full game-fidelity + circularity candidate matrix builder")
    ap.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR, dest="runs_dir")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, dest="out_dir")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--verify-anchors", action="store_true")
    ap.add_argument("--compute-ceilings", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.verify_anchors:
        verify_anchors(); return
    if args.compute_ceilings:
        compute_ceilings(); return
    print(f"[game-fidelity] runs={args.runs_dir}\n[game-fidelity] out ={args.out_dir}")
    counts = build(args.runs_dir, args.out_dir)
    print(f"\ndone -> {args.out_dir}  (parochialism {counts['parochialism']} arms, "
          f"stereotype_recall {counts['stereotype_recall']} arms)")


if __name__ == "__main__":
    main()
