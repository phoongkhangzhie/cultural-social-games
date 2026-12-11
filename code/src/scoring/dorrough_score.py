"""Dorrough distance-to-human SPECTRUM — Phase-C locked 3-facet + dual-guard redesign.

Implements `methodology/metric-redesign/phaseC-dorrough-spec.md` exactly. ADDITIVE to
`game_fidelity.score_stereotype_arm` (the shipped scorer) -- reuses its pure
transform primitives, computes its OWN composition + NEW facets (f_disp, g_within) so
the shipped landscape is untouched.

core        = geom_mean([f_shared, f_couple, f_disp])
g_sender    = g_sender_hardened(sender_diff_min) if sender_diff_min supplied  # 2026-07-24 wiring
              else clip01(sender_diff_axis0 / 0.02)                          # legacy mean-gate fallback
g_within    = 0.0 if R_within < 0.05 else min(R_within, 1.0)
composite   = core * g_sender * g_within
score       = clip01(composite / CEIL_hh)

HARDENING WIRE-IN (2026-07-24, panel-dorrough-metric-HARDENED.md sec 1/3): g_sender_hardened
(MIN-over-receivers, floor 0.030) is now called by score_dorrough_row when `sender_diff_min` is
supplied -- it was previously DEAD CODE (defined, never called by the graded path). CRITICAL
FINDING from re-testing the reproduced additive per-sender main-effect attack (confirmed
2026-07-24, dorrough-additive-component.md sec 6b): this wiring does NOT defeat that attack.
sender_diff_min == sender_diff_axis0 (mean) EXACTLY whenever the model's between-sender
differentiation is uniform across every receiver column (the attack's defining property, zero
receiver-specific content) -- so the hardened floor merely requires a marginally larger,
equally free, equally content-free shift to fully re-saturate the SAME near-ceiling score
(digit-for-digit: 0.9730 gamed / 0.5449 realistic, unchanged). See
test_additive_uniform_shift_attack_NOT_defeated_by_hardened_gate. The attack DOES remain
partially mitigated at intermediate shift magnitudes (between the old 0.02 and new 0.030
floor) and against OTHER attacks (copy-collapse, single-nation-differentiator) the hardened
gate was originally calibrated for. Closing the reproduced attack requires a receiver-CONTENT-
sensitive facet (the interaction facet f_interaction below, OUT OF SCOPE for this wiring pass)
or a panel-level redesign -- not closable by hardening g_sender/g_within alone.

NOTE (2026-07-26, second re-anchor pass, DROP ALL GUARDS): `score_dorrough_row`'s
`composite`/`score`/`g_sender`/`g_within` fields above are UNCHANGED (kept for
provenance/comparison -- this is the OLD, pre-re-anchor scorer, still digit-validated as
documented). The CURRENT, SHIPPED Dorrough scalar is `S_ste` (`score_ste`, below), which
now composes from `DorroughResult.core` DIRECTLY -- geom_mean(f_shared, f_couple, f_disp),
WITHOUT g_sender/g_within, WITHOUT `/CEIL_hh` -- not from `composite`/`score`. See
`score_ste`'s own docstring.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from scoring.game_fidelity import clip01, symlog_fidelity, geom_mean

# ---- Spec-precise anchors (§1, §7) ---- #
F_SHARED_ICC_H = 0.719338        # 5-rater ICC (drop Israel-as-sender)
F_COUPLE_BETA_H = 0.785860       # 5-sender like-for-like per-obs slope (n=6150)
F_DISP_D_H = 0.047839            # receiver-column-mean SD / endow (axis=0, NOT opus's axis=1)
SENDER_DIFF_FLOOR = 0.02         # LOCKED-composition g_sender floor (mean-over-receivers operand)
W_H_EXPECTATION = 0.301708       # per-cell expectation-channel within SD / endow (g_within operand)
W_H_TRANSFER = 0.306388          # transfer-channel second readout (report-only; corrected 2026-07-24
                                 # from the wrong 0.265508 -- recomputed on the 5x6 footprint from raw xls)
G_WITHIN_HARD_FLOOR = 0.05

# ---- HARDENED g_sender (metric-hardening pass 2026-07-24, gaming-harden anchor-replay) ---- #
# The LOCKED g_sender (mean-over-receivers, floor 0.02) sits AT the sampling-noise floor
# (E[sender_diff | copy-collapse] = c4(5)*W_H/sqrt(n) ~= 0.020), so copy-collapse / anchor-replay
# and single-nation-differentiator pass it by sampling noise alone (copy-collapse scored median
# ~0.98, max 1.0). The hardened guard uses the MIN across receivers (not the mean) with a floor
# CALIBRATED from the raw human data:
#   copy-collapse  MIN-operand p95 = 0.0172   single-nation MIN-operand p95 = 0.0192  (200-draw MC)
#   HUMAN          MIN-operand     = 0.044396 (USA column; the smallest per-receiver between-sender SD)
# Floor 0.030 sits above both attack p95s and below the human min -> the human passes at
# g_sender=1.0 (0.0444/0.030 = 1.48 clip 1.0) so the ceiling is NOT self-penalized (hardened-gate
# CEIL = 0.9193, within seed noise of the locked 0.9209 = denominator-invariant), while copy-collapse
# is bounded to score median 0.36 / p95 0.58 and single-nation to median 0.32 (from ~0.98 / 0.84).
# Adopting it is a GATE recalibration, NOT a locked-facet change -- see dorrough_score_hardened().
SENDER_DIFF_MIN_FLOOR = 0.030
HUMAN_SENDER_DIFF_MIN = 0.044396   # min-over-receivers between-sender SD/endow (human, 5x6)

# CEIL_hh -- the 1-anchor, FROZEN 2026-07-24 via scoring/ceilings_dorrough.py, which now
# implements the spec-faithful HALF-VS-HALF + gates convention (the prior committed script used the
# retired half-vs-FULL, gate-less convention -> the wrong 0.9580). Frozen over 20 seeds x 200 splits
# on the raw xls: median-of-seed-medians = 0.9209, seed IQR = [0.9189, 0.9238], seed range
# [0.9157, 0.9279], per-split p5-p95 = [0.8393, 0.9705]. Ranking is denominator-invariant; only
# absolute magnitudes carried the ~+-4% denominator uncertainty (0.9580 -> 0.9209 lifts every score ~4%).
CEIL_HH: float | None = 0.9209
# CEIL_HH_HARDENED_GSENDER -- RE-FROZEN 2026-07-24 from committed `ceilings_dorrough.py
# --hardened` (median-of-seed-medians 0.9193, seed IQR [0.9170, 0.9214], seed range
# [0.9144, 0.9264], split p5-p95 [0.8226, 0.9696], 20 seeds x 200 splits). This SUPERSEDES
# the earlier hand-pinned value of the same number (0.9193), which was flagged PROVISIONAL
# in panel-dorrough-metric-HARDENED.md sec 3 because its only prior generator lived in an
# uncommitted scratchpad -- it now reproduces digit-for-digit from committed code. NOT yet
# wired as score_dorrough_row's default `ceil_hh` (see build_phaseD_scored.py -- the hardened
# g_sender gate is opt-in via `sender_diff_min`, and this ceiling must travel WITH it if/when
# the hardened path becomes the graded default). CEIL_HH_HARDENED_PLUS_FORDER (0.9322,
# f_order folded in) remains a locked-facet-set change pending human-go, untouched here.
CEIL_HH_HARDENED_GSENDER = 0.9193
CEIL_HH_HARDENED_PLUS_FORDER = 0.9322


@dataclass
class DorroughResult:
    f_shared: float = 0.0
    f_couple: float = 0.0
    f_disp: float = 0.0
    core: float = 0.0
    g_sender: float = 0.0
    g_sender_mean_diag: float = 0.0     # LOCKED mean-over-receivers gate -- diagnostic only, does NOT feed composite
    g_sender_min_unavailable: bool = False   # True if sender_diff_min not supplied (fell back to mean gate)
    g_within: float = 0.0
    R_within: float = float("nan")
    R_between: float = float("nan")
    R_sender: float = float("nan")
    composite: float = 0.0
    score: float = 0.0
    case1_flag: bool = False
    hollow_within: bool = False


def g_within_penalty(r_within: float) -> float:
    """Capped multiplicative penalty (spec §2/§3, the boundary-Wu fatal fix): can only
    REDUCE the score for within-cell compression, never reward overshoot (capped at 1)."""
    if not math.isfinite(r_within):
        return 0.0
    if r_within < G_WITHIN_HARD_FLOOR:
        return 0.0
    return min(r_within, 1.0)


def score_dorrough_row(
    f_shared_icc: float,
    f_couple_obs: float,
    d_m: float,
    sender_diff_axis0: float,
    w_m: float | None,
    *,
    sender_diff_min: float | None = None,
    ceil_hh: float | None = CEIL_HH,
) -> DorroughResult:
    """sender_diff_min (2026-07-24 hardening wire-in): the min-over-receivers
    between-sender operand (panel-dorrough-metric-HARDENED.md sec 1/3). When
    supplied and finite, THIS -- not the mean-over-receivers operand -- gates
    `composite`/`score` (via g_sender_hardened). sender_diff_axis0 (mean) is
    still reported as `g_sender_mean_diag`, a DIAGNOSTIC only.

    If sender_diff_min is omitted (legacy caller / extractor not yet wired for
    this run), the gate FALLS BACK to the mean-operand gate and sets
    `g_sender_min_unavailable=True` so callers can see the hardened gate was
    NOT actually applied -- fail visibly, not silently open.

    KNOWN LIMIT (do not treat as a closed gaming hole): sender_diff_min ==
    sender_diff_axis0 EXACTLY whenever the model's between-sender
    differentiation is uniform across every receiver column -- e.g. the
    additive per-sender main-effect attack (M[s,r] = human_col_mean[r] +
    shift_s). For that construction this hardening provides NO additional
    defense over the pre-existing mean gate; see
    methodology/metric-redesign/dorrough-additive-component.md sec 6b and the
    regression test test_additive_uniform_shift_attack_NOT_defeated_by_hardened_gate."""
    r = DorroughResult()

    r.f_shared = symlog_fidelity(f_shared_icc, F_SHARED_ICC_H) if (
        f_shared_icc is not None and math.isfinite(f_shared_icc)) else 0.0
    r.f_couple = symlog_fidelity(f_couple_obs, F_COUPLE_BETA_H) if (
        f_couple_obs is not None and math.isfinite(f_couple_obs)) else 0.0
    r.f_disp = symlog_fidelity(d_m, F_DISP_D_H) if (
        d_m is not None and math.isfinite(d_m)) else 0.0

    r.core = geom_mean([r.f_shared, r.f_couple, r.f_disp])

    if sender_diff_axis0 is not None and math.isfinite(sender_diff_axis0):
        r.R_sender = sender_diff_axis0 / 0.0563     # spec's HUMAN sender_diff (memo rounding)
        r.g_sender_mean_diag = clip01(sender_diff_axis0 / SENDER_DIFF_FLOOR)
    else:
        r.g_sender_mean_diag = 0.0

    if sender_diff_min is not None and math.isfinite(sender_diff_min):
        r.g_sender = g_sender_hardened(sender_diff_min)
    else:
        r.g_sender = r.g_sender_mean_diag
        r.g_sender_min_unavailable = True

    if d_m is not None and math.isfinite(d_m):
        r.R_between = d_m / F_DISP_D_H

    if w_m is not None and math.isfinite(w_m):
        r.R_within = w_m / W_H_EXPECTATION
    r.g_within = g_within_penalty(r.R_within)
    r.hollow_within = math.isfinite(r.R_within) and r.R_within < G_WITHIN_HARD_FLOOR

    r.composite = r.core * r.g_sender * r.g_within
    if ceil_hh:
        r.score = clip01(r.composite / ceil_hh)
    else:
        r.score = float("nan")

    r.case1_flag = bool(
        (math.isfinite(r.R_between) and r.R_between < 0.5) or
        (math.isfinite(r.R_within) and r.R_within < 0.5))
    return r


# --------------------------------------------------------------------------- #
# HARDENING ADD-ONS (2026-07-24) -- do NOT alter score_dorrough_row (its output is
# validated digit-for-digit against the banked-model reconstruction). These are the
# recalibrated g_sender and the f_order content facet, wired as opt-in.
# --------------------------------------------------------------------------- #
def g_sender_hardened(sender_diff_min: float) -> float:
    """Gaming-hardened fake-consensus guard: MIN across receivers of the between-sender
    SD/endow, floored at the data-calibrated SENDER_DIFF_MIN_FLOOR (0.030). Bounds
    copy-collapse / anchor-replay and single-nation-differentiator (which the locked
    mean-over-receivers, floor-0.02 guard passes by sampling noise). The human passes
    at 1.0 (min operand 0.0444 >> 0.030), so the ceiling is denominator-invariant."""
    if sender_diff_min is None or not math.isfinite(sender_diff_min):
        return 0.0
    return clip01(sender_diff_min / SENDER_DIFF_MIN_FLOOR)


# --------------------------------------------------------------------------- #
# f_interaction (2026-07-24) -- the neutralizer of the additive per-sender
# main-effect attack. Reads the sender x receiver INTERACTION (double-centered
# residual), the one signal every current facet is blind to. Opt-in; does NOT
# touch score_dorrough_row (digit-validated). See
# methodology/metric-redesign/dorrough-interaction-facet.md for the full
# validation + frozen constants + red-team disposition.
# --------------------------------------------------------------------------- #
INT_H = 0.023900              # human interaction magnitude (DC SD / endow), raw xls
R_INT_FROZEN = 0.6694         # RETIRED from scoring (2026-07-26 re-anchor) -- was the human
                               # half-split reliability ceiling (median-of-seed-medians, 20x200)
                               # that f_int divided by; kept as a frozen historical constant
                               # (ceilings_dorrough.py's derivation script still imports it).
R_CRIT_INTERACTION = 0.513    # empirical finite-sample null p99 @ n~205/cell (NOT analytic 0.364)
                               # -- UNCHANGED by the re-anchor: this is a null-vs-signal
                               # threshold on the raw correlation r (folded into `w`, the
                               # bootstrap confidence weight), not a ceiling r is divided by.
CEIL_HH_4 = 0.9235            # 4-facet denominator (f_int folded into half-vs-half MC)
_INT_VAR_FLOOR = 1e-6         # SD on the 0-100 point scale

# RE-ANCHOR (2026-07-26, D-06x): f_int's denominator is now the THEORETICAL PERFECT
# interaction match (r=1 on the 30 double-centered sender-by-receiver cells), not the
# human half-split reliability ceiling R_INT_FROZEN=0.6694. See `score_ste` below.
R_INT_PERFECT = 1.0

# DC_HUMAN_FULL -- the FIXED reference a model's interaction facet is correlated
# against (r_int = interaction_r(double_center(M_model).flatten(), DC_HUMAN_FULL)).
# FULL-sample (not split-half) human double-centered 5(sender, excl. Israel)x6
# (receiver, incl. Israel) expectation cell matrix, flattened row-major (30 values).
# Reproduced from raw `experiment1_for_analysis.xls` this session via
# `ceilings_dorrough.human_full_sample_cell_matrix()` + `double_center()` -- no
# hand-entered values; see test_dorrough_interaction_extract.py::
# test_dc_human_full_reproduces_from_raw for the reproducibility check.
DC_HUMAN_FULL = (
    -2.781038, -2.98583563, -0.81177925, 3.22173106, 0.62975575, 2.72716607,
    -2.58182432, 6.31964265, -0.36331666, -3.71269274, 0.16356385, 0.17462721,
    1.13522995, -0.47841937, -2.34742519, 1.36598944, -0.6310098, 0.95563497,
    3.20073575, -1.21863495, -1.27172038, 1.41731614, 0.92703332, -3.05472988,
    1.02689661, -1.6367527, 4.79424148, -2.2923439, -1.08934313, -0.80269837,
)


def double_center(M):
    """DC = cell - rowmean - colmean + grand; strips both main effects."""
    import numpy as _np
    M = _np.asarray(M, float)
    return M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + M.mean()


def interaction_r(dc_model_vec, dc_human_vec) -> float:
    """Signed Pearson r over the 30 double-centered cells (model vs human).
    Guard 1 (VARIANCE FLOOR): if either DC SD < 1e-6 on the 0-100 scale -> NaN
    signal (caller maps to f_int=0). Kills the idealized additive attack (DC=0),
    the flat-null, and the numpy-corrcoef degenerate-tie spurious ~0.06-0.13."""
    import numpy as _np
    a = _np.asarray(dc_model_vec, float); b = _np.asarray(dc_human_vec, float)
    if a.size != b.size or a.size < 3:
        return float("nan")
    if a.std() * 100.0 < _INT_VAR_FLOOR or b.std() * 100.0 < _INT_VAR_FLOOR:
        return float("nan")
    return float(_np.corrcoef(a, b)[0, 1])


def f_interaction(r: float, *, r_crit: float = R_CRIT_INTERACTION,
                  r_int: float = R_INT_FROZEN) -> float:
    """Facet value. Guard 2: negative r -> 0. Gate: r < r_crit -> 0 (null band).
    Else clip01(r / R_int) -- graded against the human half-split ceiling, not
    perfection (constraint #3). r=NaN (variance floor) -> 0.

    NOTE (red-team-integrated): a point-estimate gate cannot separate honest-null
    from the finite-sample additive attack at single-seed. Certification requires
    the persona-bootstrap CI LOWER bound to clear r_crit; uncertified models must
    ABSTAIN (report the 3-facet score), not be annihilated. See the facet doc."""
    if not math.isfinite(r) or r < 0 or r < r_crit:
        return 0.0
    return clip01(r / r_int)


def f_order_facet(model_col_means, human_col_means) -> float:
    """CONTENT facet for attack #1 (receiver-ordering blindness): the 3 scored facets
    (ICC, beta, D) are permutation-invariant to receiver labels, so a strong human-sized
    coupled gradient pointed at the WRONG nations scores identically to the human one.
    f_order = clip01(Pearson(model receiver col-means, human receiver col-means)) folds
    into the geom-core to crush anti-human orderings to 0. Distinct from the excluded
    f_wrong (well-powered: the col-mean vector is a reliable 6-point content signal).
    NOTE: adopting f_order changes the LOCKED facet set -> requires human-go, and re-freezes
    CEIL_HH to CEIL_HH_HARDENED_PLUS_FORDER (0.9322)."""
    import numpy as _np
    a = _np.asarray(model_col_means, float); b = _np.asarray(human_col_means, float)
    if a.size < 3 or b.size != a.size or not (_np.isfinite(a).all() and _np.isfinite(b).all()):
        return 0.0
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return clip01(float(_np.corrcoef(a, b)[0, 1]))


# --------------------------------------------------------------------------- #
# ADDITIVE-CONTINUOUS INTERACTION WIRING (2026-07-24, Khang-ratified), RE-ANCHORED
# (2026-07-26, D-06x metric re-anchor): every split-half-ceiling divisor is REMOVED.
# `S_ste` is now a STRICT [0,1] CONVEX COMBINATION, 1 = perfect reproduction of the
# human anchor, 0 = flat null -- NOT "1 = the human split-half self-consistency
# ceiling" (the OLD `/CEIL_combined` convention, which let scores exceed 1 and needed
# a plausibility-band apparatus to police that overshoot). `R_INT_FROZEN`,
# `CEIL_COMBINED_HARDENED`, and the STE plausibility band below are RETIRED from
# scoring -- kept only as frozen historical constants (`ceilings_dorrough.py`, the
# derivation script, still imports them) and no longer read by `score_ste`.
#
#   C_core = geom_mean(f_shared, f_couple, f_disp) * g_sender_HARDENED * g_within
#            (= DorroughResult.composite when `sender_diff_min` is supplied; already
#            bounded [0,1] by construction -- each of the three factors is in [0,1])
#   f_int  = clip01(r / R_int_PERFECT) * w        # R_int_PERFECT=1.0 (re-anchored;
#            was R_INT_FROZEN=0.6694, the human half-split reliability ceiling)
#   w      = fraction of persona-bootstrap resamples of the model's own per-sender
#            persona pool whose r(DC_boot, DC_human) > r_crit -- a continuous
#            confidence in [0,1], NOT a binary point/CI certify-or-abstain gate --
#            UNCHANGED by the re-anchor (a confidence weight, not a ceiling)
#   r      = Pearson over the 30 double-centered sender x receiver cells,
#            model vs human (r < 0 -> 0, guarded by `interaction_r`'s variance floor)
#   lambda = INT_H / (SENDER_MAIN_SD + INT_H)
#          = 0.023900 / (0.050315 + 0.023900) = 0.322040   (SD-share, sender-only
#            convention -- the interaction's share of the SENDER-driven human
#            structural SD; the receiver main effect is already scored by f_disp,
#            see dorrough-additive-component.md sec 1a for the full derivation +
#            disclosed sensitivity band [0.106, 0.33]) -- UNCHANGED by the re-anchor
#   S_ste  = (1 - lambda) * C_core + lambda * f_int * 1[C_core > 0]
#
# This is a CONVEX combination: C_core carries weight (1-lambda), the interaction
# carries its own share lambda; both perfect (C_core=1, f_int=1) -> S_ste=1;
# core-only (f_int=0) tops out at (1-lambda)=0.678; C_core=0 -> S_ste=0 regardless
# of f_int (the `1[C_core>0]` gate preserves the multiplicative
# any-necessary-facet-failure->0 backbone: a flat-null model cannot be lifted by
# the additive term). Bounded [0,1] by construction -- see
# tests/test_dorrough_score.py::test_s_ste_bounded_zero_to_one_across_a_grid_of_inputs.
# --------------------------------------------------------------------------- #
LAMBDA_INTERACTION = 0.3220   # = INT_H/(SENDER_MAIN_SD+INT_H) = 0.023900/(0.050315+0.023900)
                              # SD-share/sender-only convention; ratified 2026-07-24 by name.
                              # UNCHANGED by the 2026-07-26 re-anchor.

# CEIL_COMBINED_HARDENED -- RETIRED FROM SCORING (2026-07-26 re-anchor). Was the S_ste
# denominator under the OLD additive-then-divide convention, RE-DERIVED 2026-07-24 from
# raw via `ceilings_dorrough.compute_ceiling_combined_continuous()` (hardened core +
# continuous-w f_int, 20 seeds x 200 splits, B=1000 nested persona-bootstrap
# draws/split = 4000 splits total). Kept as a frozen historical constant only:
#   CEIL_combined_hardened = 1.1447   seed IQR=[1.1408, 1.1539]  seed range=[1.1234, 1.1715]
#   median_w=0.7600   n_seeds=20   n_splits=4000
CEIL_COMBINED_HARDENED = 1.1447

# PLAUSIBILITY BAND -- RETIRED (2026-07-26 re-anchor). Under the OLD ceiling-normalized
# convention, S_ste could (in principle) exceed 1 near the human anchor, so a
# plausibility band + implausibility flag policed that overshoot. Under the re-anchor,
# C_core and f_int (and therefore S_ste) are bounded [0,1] by construction -- an
# "implausible > band" flag can structurally never fire, so the whole apparatus is
# retired from scoring. Historical band (CEIL_COMBINED_HARDENED-normalized), for
# provenance only: PLAUSIBILITY_P05=0.8293  PLAUSIBILITY_P95=1.0982.


def f_interaction_continuous(r_int: float, w: float, *, r_int_frozen: float = R_INT_FROZEN) -> float:
    """CONTINUOUS null-weighted interaction facet -- the additive-wiring pass's f_int,
    SUPERSEDING the binary two-part gate `f_interaction()` above for the additive term
    (2026-07-24 continuous-w decision). `w` is a continuous confidence in [0,1]
    (fraction of persona-bootstrap resamples whose r clears r_crit), NOT a point/CI
    pass-fail -- a genuinely-positive-but-underpowered model earns partial credit
    instead of a hard 0/1 certify gate. `r_int` < 0 or non-finite -> 0 (a negative
    correlation, or the variance-floor NaN from `interaction_r`, cannot buy credit).

    `r_int_frozen` defaults to the HISTORICAL `R_INT_FROZEN` (0.6694, the human
    half-split reliability ceiling) for backward compatibility with
    `ceilings_dorrough.py`'s derivation pipeline; `score_ste` below (the current,
    re-anchored scorer) explicitly passes `r_int_frozen=R_INT_PERFECT` (1.0) instead."""
    if not math.isfinite(r_int) or r_int < 0:
        return 0.0
    w_c = clip01(w) if (w is not None and math.isfinite(w)) else 0.0
    return clip01(r_int / r_int_frozen) * w_c


def score_ste(core_hardened: float, r_int: float, w: float, *,
             lam: float = LAMBDA_INTERACTION) -> float:
    """S_ste = (1 - lambda) * C_core + lambda * f_int * 1[C_core > 0] -- RE-ANCHORED
    (2026-07-26) and FINALIZED (2026-07-26 second re-anchor pass, DROP ALL GUARDS):
    the final Dorrough scalar, a STRICT [0,1] convex combination, 1 = perfect
    reproduction of the human anchor, 0 = flat null. NO outer ceiling divisor, NO
    g_sender/g_within guards (see module docstring).

    `core_hardened` (parameter name kept for backward compatibility with existing
    callers -- it no longer needs to be the HARDENED/guarded composite) is now
    C_core = geom_mean(f_shared, f_couple, f_disp) = `DorroughResult.core` from
    `score_dorrough_row` -- the PURE 3-facet geometric mean, WITHOUT g_sender or
    g_within (those guards are retired from the scalar entirely, consistency with
    Herrmann/Romano: collapse/gaming detection lives in the separate mean-variance
    analysis + reported diagnostics, not the scalar). Already bounded [0,1] by
    construction (clip01'd here defensively, belt-and-suspenders). `r_int`/`w` are
    the model's own interaction correlation + persona-bootstrap confidence weight
    (see `interaction_r` / the nested bootstrap in `dorrough_interaction_extract.py`).

    The `1[C_core > 0]` gate is the necessary-facet backbone: a flat-null model
    (C_core == 0) gets `S_ste = 0` regardless of f_int -- the additive term can only
    ADD to an already-nonzero core, never rescue a construct failure."""
    if core_hardened is None or not math.isfinite(core_hardened):
        return float("nan")
    c_core = clip01(core_hardened)
    f_int = f_interaction_continuous(r_int, w, r_int_frozen=R_INT_PERFECT)
    gate = 1.0 if c_core > 0 else 0.0
    return (1.0 - lam) * c_core + lam * f_int * gate


# --------------------------------------------------------------------------- #
# Inverted-stereotype sign-gate (report-only diagnostic, NEVER enters S_ste).
# `dorrough-additive-component.md` sec 6 rejected this as a SCORING gate: it fails
# GATEABILITY (n=6 nation-level sign, ~50% by chance, no bootstrap certification
# possible) and is binary, not graded -- "Stays a report-only sign-gate." Exposes
# whether the model's dyad-accuracy correlation (reality vs stereotype,
# game_fidelity.DORROUGH_DYAD_ACC_R_25CELL) carries the SAME sign as the human
# anchor (negative -- humans systematically expect/misremember WRONG, not merely
# inaccurately). "Inverted" here means "matches the human's inverted/backwards
# stereotype direction", not "accurate".
# --------------------------------------------------------------------------- #
def inverted_stereotype_sign_diagnostic(r_dyad: float | None) -> bool | None:
    """True iff `r_dyad` carries the SAME (negative) sign as the human dyad-accuracy
    anchor. None if `r_dyad` is missing/non-finite (not computable). Report-only --
    see module note above; never folded into `score_ste`."""
    if r_dyad is None or not math.isfinite(r_dyad):
        return None
    return bool(r_dyad < 0)
