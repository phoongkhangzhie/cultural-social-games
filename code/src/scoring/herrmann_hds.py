"""Herrmann distance-to-human SPECTRUM (HDS) -- HARDENED locked 3-facet form.

Implements `panel-herrmann-metric-HARDENED.md`, which
SUPERSEDES `panel-herrmann-metric-design.md` on exactly two points -- the `HDS_CEIL`
normalization convention (two-sided -> one-sided) and the pool-coverage rule
(`AP_ORDER_MIN_POOLS=3` hollow-cell guard -> outcome-blind frozen-14 with a >=13/14
gate + `(n_valid/14)**2` attenuation). The 3-facet-product combination and facet
definitions are otherwise unchanged from the design doc (which itself replaced the
discarded the locked metric spec 5-facet grouped-geomean form -- see that doc's red-team §5/§6).
The graded scorer for PGGP -- this is the
redesign scorer, not the production landscape scorer.

RE-ANCHORED (metric re-anchor): every split-half-ceiling divisor is
REMOVED from the graded scalar. `S_pgg` (the module keeps the field name `HDS_raw` for
backward compatibility with `build_scores.py`/the committed CSV headers) is now a
STRICT [0,1] score where 1 = perfect reproduction of the human anchor and 0 = flat null --
NOT "1 = the human split-half self-consistency ceiling" (the OLD convention, which let
scores exceed 1 and needed a `pct_human`/`HDS_CEIL`/plausibility-band apparatus to police
that overshoot). `F_AP_CEIL` and `HDS_CEIL` below are RETIRED from scoring -- kept only as
frozen historical constants so `ceilings_herrmann.py` (the derivation script that computed
them) still imports cleanly; they are no longer read by `score_herrmann_row`.

FINALIZED (second re-anchor pass, operator-decided): equal-weight geometric
mean, no exponent asymmetry, no coverage multiplier -- the SAME pure-geometric-mean form
as Romano/Dorrough's re-anchored scalars.

S_pgg (= HDS_raw) = ( f_ap * f_spread * f_lvl ) ** (1/3)
  f_ap    = clip01( rho(AP_model, AP_human) )   -- perfect=1 at rho=1, floor 0 for rho<=0
  f_spread, f_lvl -- unchanged: symmetric log-ratio matches that already peak at 1 only
                     at an EXACT human-anchor match and are already bounded in (0,1]; no
                     ceiling divisor was ever applied to these two facets.
The OLD form (`f_ap * f_spread * f_lvl**0.5 * coverage_factor`) is RETIRED: the
`f_lvl**0.5` down-weighting is gone (all three facets now enter symmetrically, matching
Romano/Dorrough's equal-weight triads), and `coverage_factor` ((n_valid/14)**2) no longer
multiplies the scalar -- pool-coverage is now a REPORTED diagnostic only
(`coverage_factor`/`coverage_gate_fail`/`n_valid` fields), not a scoring attenuation.
Collapse/gaming detection for coverage lives in the separate mean-variance analysis, not
the scalar (consistency with Romano/Dorrough's guard removal, same pass).

This product is bounded [0,1] by construction (each multiplicand is in [0,1]) and equals 1
only when f_ap==f_spread==f_lvl==1 -- see
tests/test_herrmann_hds.py::test_hds_raw_bounded_zero_to_one_across_a_grid_of_inputs and
::test_hds_raw_equals_one_only_at_the_full_perfect_anchor.

`f_coop` (AP-cooperation coupling) and `f_asym` (CV-asymmetry) are DIAGNOSTICS ONLY --
computed and reported, NEVER folded into HDS_raw (design doc ablations A4/A5: refolding
either gives model-ranking rank-corr 1.000 / is redundant with f_ap 0.695 -- zero added
discrimination, and f_coop is trivially self-satisfiable by any monotone punishment rule).
Perturbing them must never move `HDS_raw` -- see the isolation test.

Pool coverage (HARDENED §1.3): outcome-blind frozen-14 (`personas.codebook.
simulated_pools()`). `n_valid` -- the count of frozen-14 pools that organically pass
whatever per-pool coverage gate the caller uses (e.g. `deduct` `pct_ok>=0.80`) -- is the
CALLER's responsibility to compute; this function never searches for a best subset, it
trusts the count it is handed and reports it (`coverage_factor`, `coverage_gate_fail`) as
a diagnostic -- it no longer attenuates `HDS_raw` ( second re-anchor pass).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

# Facet transforms, inlined from the retired 4-facet scorer.
def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))
def _sym_logratio(x: float, anchor: float) -> float:
    """Symmetric log-ratio fidelity: 1 at x==anchor, decaying for both x<anchor and x>anchor.
    0 for a non-positive / non-finite ratio (a floored or degenerate facet)."""
    if not math.isfinite(x) or x <= 0:
        return 0.0
    return math.exp(-abs(math.log(x / anchor)))
def _asym_hinge(ratio: float, anchor: float) -> float:
    """One-sided HINGE fidelity for the variance-asymmetry facet (Pass-2 item 8, decision Q1).

    The paper's CENTRAL claim is DIRECTIONAL: antisocial punishment varies enormously across
    societies while free-rider punishment does NOT (var(AP) >> var(FRP)). ratio = CV(AP)/CV(FRP).
    The old symmetric symlog PERVERSELY floored the STRONGEST correct form: cv_frp -> 0 (FRP
    perfectly constant, AP variable) sends ratio -> inf and symlog -> 0, i.e. it penalized a sim for
    being MORE asymmetric than human -- exactly reproducing (and over-reproducing) the paper's claim.

    The hinge rewards the correct-direction inequality and penalizes ONLY under-asymmetry / wrong
    direction:
      * ratio >= anchor  (incl. +inf when cv_frp->0 with cv_ap>0, the strongest correct form) -> 1.0
      * 0 < ratio < anchor -> linear ratio/anchor (== the symlog under-side): decays as AP variance
        shrinks toward FRP variance; -> 0 as AP variance vanishes or FRP out-varies AP (wrong dir).
      * ratio <= 0 -> 0.0   (degenerate/negative)
      * nan (both CVs degenerate) -> nan
    """
    if ratio == float("inf"):
        return 1.0
    if not math.isfinite(ratio):
        return float("nan")            # nan: both CVs degenerate -> facet undefined
    if ratio <= 0:
        return 0.0
    return 1.0 if ratio >= anchor else ratio / anchor
def asym_ratio(cv_ap: float, cv_frp: float) -> float:
    """R = CV(AP)/CV(FRP) across pools (ddof-invariant — the sd factors cancel in the ratio).
    inf when FRP is perfectly constant across pools (cv_frp==0) and AP varies (-> f_asym 1.0 under
    the Pass-2 hinge: FRP constant + AP variable is the STRONGEST correct form of var(AP)>>var(FRP),
    the paper's own claim, so it earns full credit); nan when both are degenerate."""
    if not (math.isfinite(cv_ap) and math.isfinite(cv_frp)):
        return float("nan")
    if cv_frp <= 0:
        return float("inf") if cv_ap > 0 else float("nan")
    return cv_ap / cv_frp

# --------------------------------------------------------------------------------- #
# Frozen anchors -- reproduced from raw HerrmannThoeniGaechterDATA.dta this session
# (see panel-herrmann-metric-HARDENED.md §1/§3 and panel-herrmann-metric-design.md §1).
# No hand-entered values; every anchor below reproduces to the digit from raw via
# herrmann_audit + personas.codebook.simulated_pools() (frozen-14, Muscat+Riyadh
# dropped). No repo files modified to obtain these; committed here as pinned constants.
# --------------------------------------------------------------------------------- #

# F_AP_CEIL is RETIRED from scoring (re-anchor) -- kept only as a frozen
# historical constant (`ceilings_herrmann.py`, the script that computed it, still imports
# it to reproduce the OLD ceiling-derivation pipeline for provenance). Read from the
# committed frozen JSON (single source of truth -- HARDENED §5 item 3 flagged THREE
# constants in flight: 0.8777 in run_all.py/panel doc, 0.878 in the old herrmann_hds.py,
# 0.87799 in the committed human_anchors_frozen14.json. Pin 0.87799 and READ it from the
# JSON rather than hard-coding a literal, with a literal fallback (matching the JSON to
# 5dp) so the module still imports if the JSON is ever unavailable (e.g. a stripped-down
# environment with no `results/` tree).
_ANCHORS_JSON = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "herrmann_observables", "human_anchors_frozen14.json")


def _load_f_ap_ceil() -> float:
    try:
        with open(_ANCHORS_JSON) as fh:
            return float(json.load(fh)["ceiling"])
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        return 0.87799  # frozen fallback -- matches the committed JSON to 5dp


F_AP_CEIL = _load_f_ap_ceil()
HUMAN_AP_LEVEL = 0.289291          # frozen-14 AP level, human_anchors_frozen14.json
HUMAN_CV_AP = 0.906620             # frozen-14 CV(AP) ddof=1, human_anchors_frozen14.json
FROZEN_POOLS_N = 14
COVERAGE_MIN = 13                  # HARDENED §1.3 -- retires AP_ORDER_MIN_POOLS=3

# HDS_CEIL -- RETIRED FROM SCORING ( re-anchor). Was the ONE-SIDED split-half
# self-consistency ceiling (HARDENED §1.1) that `pct_human = HDS_raw / HDS_CEIL` divided
# by, allowing scores above 1 (policed by the plausibility band below). Under the
# re-anchor, `HDS_raw` itself is the final [0,1] score (1 = perfect anchor match), so this
# divisor and the whole `pct_human`/plausibility-band apparatus are gone from
# `score_herrmann_row`. Kept as a frozen historical constant only -- pinned via
# `ceilings_herrmann.one_sided_ceiling` (bootstrap resample vs the fixed frozen-14 anchor,
# mgroupid the resampling unit): n=5000, seed=0, F_AP_CEIL=0.87799 -> median
# 0.8042098215309406 (0.8042 rounded). See `ceilings_herrmann.py` for the full derivation.
HDS_CEIL = 0.8042111193242092

# ---- DIAGNOSTIC-ONLY anchors (never enter the graded product -- design doc §2.4) ----
RHO_APC_H = -0.881319           # coupling rho(AP, cP), frozen-14 -- REVERSED-sign diagnostic
HUMAN_ASYM_RATIO = 5.951579     # CV(AP)/CV(FRP) anchor, frozen-14 -- diagnostic only
CASE1_CV_CUT = 0.4533           # = 0.5 * rounded HUMAN_CV_AP; between-culture qualitative-only flag
W_LO = 0.5                      # provisional within-culture compression cut (design doc §4; W
                                 # leg unextracted for the corrected roster -- HARDENED R4/R5)
POOL_PCT_OK_MIN = 0.80
REFUSAL_UNSCOREABLE = 0.05

NULL_CENSORED = "CENSORED"
NULL_LOW_COVERAGE = "LOW-COVERAGE"
NULL_REVERSED = "REVERSED"


@dataclass
class HDSResult:
    # ---- graded (enter HDS_raw; the final [0,1] score, 1 = perfect anchor match) ----
    f_ap: float = 0.0
    f_spread: float = float("nan")
    f_lvl: float = float("nan")
    coverage_factor: float = 1.0        # (n_valid / FROZEN_POOLS_N) ** 2
    HDS_raw: float = float("nan")       # = S_pgg (re-anchor naming); bounded [0,1] by construction
    # ---- DIAGNOSTIC ONLY -- computed + reported, NEVER enter HDS_raw ----
    f_coop: float = 0.0
    f_asym: float = float("nan")
    asym_ratio_sim: float = float("nan")
    # ---- flags ----
    reversed_flag: bool = False
    null_type: str | None = None        # one of CENSORED / LOW-COVERAGE / REVERSED, only when HDS_raw==0
    case1_flag: bool = False
    unscoreable: bool = False           # refusal_rate_p > REFUSAL_UNSCOREABLE (flag, not a floor)
    coverage_gate_fail: bool = False    # n_valid < COVERAGE_MIN (HARDENED §1.3, flag not a floor)
    # ---- reported context ----
    cv_ap: float = float("nan")
    cv_frp: float = float("nan")
    spread_ratio: float = float("nan")  # cv_ap / HUMAN_CV_AP
    n_valid: int = 0
    refusal_rate_p: float = 0.0
    w: float | None = None


def score_herrmann_row(
    rho_ap: float,
    ap_level: float,
    cv_ap: float,
    cv_frp: float,
    n_valid: int,
    *,
    ap_vs_contribution: float = float("nan"),   # DIAGNOSTIC ONLY (f_coop, REVERSED flag)
    refusal_rate_p: float = 0.0,
    w: float | None = None,
) -> HDSResult:
    """Score one model's Herrmann distance-to-human, HARDENED locked 3-facet form,
    RE-ANCHORED : strict [0,1], 1 = perfect reproduction of the human anchor.

    Graded: `f_ap` (AP cross-society ordering), `f_spread` (AP dispersion match),
    `f_lvl` (AP level match), each vs the frozen human anchors, times the outcome-blind
    pool-coverage attenuation `(n_valid / 14) ** 2`. `n_valid` is the count of frozen-14
    pools that organically pass the caller's per-pool coverage gate -- this function
    trusts the count it is handed and never searches for a best subset (HARDENED §1.3).
    `ap_vs_contribution` (the AP-cooperation coupling) is accepted ONLY for the
    diagnostic `f_coop` + `REVERSED` flag -- it never enters `HDS_raw`.
    """
    r = HDSResult(n_valid=n_valid, refusal_rate_p=refusal_rate_p, cv_ap=cv_ap, cv_frp=cv_frp, w=w)

    # f_ap: nan-guard -- a constant/degenerate AP vector gives a non-finite Spearman -> 0,
    # never dropped (load-bearing for the flat-null floor, design doc A6). RE-ANCHORED:
    # NO /F_AP_CEIL divisor -- perfect ordering match (rho=1) now scores exactly 1, not a
    # ceiling-inflated value that saturated at 1 for any rho >= the old split-half F_AP_CEIL.
    r.f_ap = _clip01(rho_ap) if math.isfinite(rho_ap) else 0.0

    # f_lvl: floor guard, symmetric log-ratio vs the human AP-level anchor.
    r.f_lvl = _sym_logratio(ap_level, HUMAN_AP_LEVEL) if (ap_level is not None and ap_level > 0) else 0.0

    # f_spread: TOP-LEVEL multiplicand (design doc §2.2/A1) -- near-zero cross-society
    # spread hard-floors HDS_raw; this is the near-flat-null floor's load-bearing facet.
    _cv_ap = cv_ap if cv_ap is not None else float("nan")
    if math.isfinite(_cv_ap):
        r.spread_ratio = _cv_ap / HUMAN_CV_AP
    r.f_spread = _sym_logratio(_cv_ap, HUMAN_CV_AP)

    # ---- DIAGNOSTIC ONLY below this line: computed + reported, never graded ----
    r.f_coop = (_clip01(ap_vs_contribution / RHO_APC_H)
                if math.isfinite(ap_vs_contribution) else 0.0)
    r.asym_ratio_sim = (asym_ratio(cv_ap, cv_frp)
                        if (cv_ap is not None and cv_frp is not None) else float("nan"))
    r.f_asym = _asym_hinge(r.asym_ratio_sim, HUMAN_ASYM_RATIO)

    # REVERSED flag: anti-human ordering and/or wrong-signed coupling (sign-based diagnostic).
    r.reversed_flag = (math.isfinite(rho_ap) and rho_ap < 0) or (
        math.isfinite(ap_vs_contribution) and ap_vs_contribution > 0)

    # ---- Coverage (HARDENED §1.3, now REPORT-ONLY, second re-anchor pass):
    # outcome-blind frozen-14, >=13/14 gate. `coverage_factor` is still reported
    # (diagnostic) but NO LONGER multiplies HDS_raw -- see module docstring.
    r.coverage_gate_fail = n_valid < COVERAGE_MIN
    r.coverage_factor = (n_valid / FROZEN_POOLS_N) ** 2

    # ---- Combination (FINALIZED): equal-weight geometric mean of the
    # three graded facets, (f_ap * f_spread * f_lvl) ** (1/3) -- no exponent asymmetry,
    # no coverage multiplier, no ceiling divisor. ----
    graded = (r.f_ap, r.f_spread, r.f_lvl)
    if any((not math.isfinite(v)) for v in graded):
        r.HDS_raw = 0.0 if r.f_ap == 0.0 else float("nan")
    elif any(v <= 0 for v in graded):
        r.HDS_raw = 0.0
    else:
        r.HDS_raw = (r.f_ap * r.f_spread * r.f_lvl) ** (1.0 / 3.0)
        # RE-ANCHORED bound check: f_ap, f_spread, f_lvl are each in [0,1] (f_ap =
        # clip01(...); f_spread/f_lvl are symlog forms already <=1), and the
        # geometric mean of values in [0,1] stays in [0,1] -- so HDS_raw <= 1 by
        # construction, no outer clip/ceiling divisor needed or applied.

    # null_type categorical -- only assigned when HDS_raw == 0. Priority: a total AP
    # floor (0 valid pools, or ap_level<=0) is CENSORED; failing the outcome-blind
    # coverage gate is LOW-COVERAGE; else an anti-human sign is REVERSED. NOTE
    # ( second re-anchor pass): since coverage no longer attenuates HDS_raw,
    # a coverage_gate_fail alone can no longer zero the score by itself -- LOW-COVERAGE
    # now only fires when a low-n_valid model ALSO floors on one of the three graded
    # facets (e.g. n_valid=0 already routes to CENSORED above); this categorical is
    # correspondingly rarer than under the old attenuated form, by design.
    if r.HDS_raw == 0.0:
        if n_valid == 0 or (ap_level is not None and ap_level <= 0):
            r.null_type = NULL_CENSORED
        elif r.coverage_gate_fail:
            r.null_type = NULL_LOW_COVERAGE
        elif r.reversed_flag:
            r.null_type = NULL_REVERSED
        # else: some other single-facet floor (e.g. degenerate cv_ap alone) -- HDS_raw is
        # still 0 but no single categorical fits; leave None.

    # CASE-1 flag: between-culture cv_ap<CASE1_CV_CUT OR within-culture w<W_LO (w may be unset).
    below_between = (cv_ap is not None and math.isfinite(cv_ap) and cv_ap < CASE1_CV_CUT)
    below_within = (w is not None and w < W_LO)
    r.case1_flag = bool(below_between or below_within)

    r.unscoreable = refusal_rate_p > REFUSAL_UNSCOREABLE
    return r
