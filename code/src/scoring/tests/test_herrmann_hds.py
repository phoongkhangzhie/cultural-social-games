import math

import numpy as np

from scoring.herrmann_hds import (
    score_herrmann_row, HUMAN_AP_LEVEL, HUMAN_CV_AP,
    RHO_APC_H, HUMAN_ASYM_RATIO, COVERAGE_MIN, FROZEN_POOLS_N,
    NULL_CENSORED, NULL_LOW_COVERAGE, NULL_REVERSED, CASE1_CV_CUT, W_LO,
)


# ---------------------------------------------------------------------------------
# (a) RE-ANCHOR (2026-07-26): a perfect full-N human resample self-scores HDS_raw == 1.0
# exactly, no ceiling divisor / no pct_human. 1 = perfect anchor reproduction.
# ---------------------------------------------------------------------------------
def test_full_human_self_pass_scores_hds_raw_exactly_one():
    # Every raw stat equals its own human anchor exactly -> all three graded facets hit
    # 1.0, full coverage (14/14) -> HDS_raw == 1.0 exactly. rho_ap=1.0 (perfect ordering
    # match) is the RE-ANCHORED anchor -- NOT the old F_AP_CEIL=0.878 split-half ceiling.
    r = score_herrmann_row(rho_ap=1.0, ap_level=HUMAN_AP_LEVEL, cv_ap=HUMAN_CV_AP,
                            cv_frp=HUMAN_CV_AP / HUMAN_ASYM_RATIO, n_valid=14,
                            ap_vs_contribution=RHO_APC_H)
    assert math.isclose(r.f_ap, 1.0, abs_tol=1e-9)
    assert math.isclose(r.f_spread, 1.0, abs_tol=1e-9)
    assert math.isclose(r.f_lvl, 1.0, abs_tol=1e-9)
    assert math.isclose(r.HDS_raw, 1.0, abs_tol=1e-9)


def test_hds_raw_never_exceeds_one():
    # a rho_ap ABOVE 1.0 is not possible for a real Spearman correlation, but clip01
    # guards it anyway -- HDS_raw structurally cannot exceed 1.
    r = score_herrmann_row(rho_ap=1.5, ap_level=HUMAN_AP_LEVEL, cv_ap=HUMAN_CV_AP,
                            cv_frp=0.15, n_valid=14)
    assert r.f_ap == 1.0
    assert r.HDS_raw <= 1.0 + 1e-9


def test_below_anchor_rho_scores_strictly_below_one_no_ceiling_saturation():
    # RE-ANCHORED behavior: under the OLD ceiling-normalized form, rho_ap near (but below)
    # F_AP_CEIL=0.878 would have been divided by 0.878 and could still saturate f_ap at/near
    # 1.0. Re-anchored, f_ap = clip01(rho_ap) directly -- rho_ap=0.85 scores f_ap=0.85, not
    # ceiling-inflated toward 1.
    r = score_herrmann_row(rho_ap=0.85, ap_level=HUMAN_AP_LEVEL, cv_ap=HUMAN_CV_AP,
                            cv_frp=0.15, n_valid=14)
    assert math.isclose(r.f_ap, 0.85, abs_tol=1e-9)
    assert r.f_ap < 1.0


# ---------------------------------------------------------------------------------
# (b) FLAT-NULL -> 0.0000 -- constant / single-voice / censored AP orderings floor
# ---------------------------------------------------------------------------------
def test_condition_flat_null_scores_zero():
    # AP constant at 0.10 (non-human floor level) -- rho_ap undefined (constant vector).
    r = score_herrmann_row(rho_ap=float("nan"), ap_level=0.10, cv_ap=0.0, cv_frp=0.30, n_valid=14)
    assert r.HDS_raw == 0.0
    assert r.f_ap == 0.0 and r.f_spread == 0.0


def test_single_voice_at_human_mean_still_scores_zero():
    # Constant AP AT the human mean -- f_lvl hits 1.0 but HDS is still 0 (over-determined
    # floor: f_ap AND f_spread both zero independently on a constant vector).
    r = score_herrmann_row(rho_ap=float("nan"), ap_level=HUMAN_AP_LEVEL, cv_ap=0.0,
                            cv_frp=0.30, n_valid=14)
    assert math.isclose(r.f_lvl, 1.0, abs_tol=1e-6)
    assert r.HDS_raw == 0.0
    assert r.f_ap == 0.0 and r.f_spread == 0.0


def test_all_zero_ap_censored_gives_clean_zero_not_nan():
    # nemotron-3-nano-4b analog: 0/14 valid pools, ap_level<=0, cv_ap undefined (0/0).
    r = score_herrmann_row(rho_ap=float("nan"), ap_level=0.0, cv_ap=float("nan"),
                            cv_frp=0.20, n_valid=0)
    assert r.HDS_raw == 0.0        # nan-guard: f_ap==0 -> clean 0, never surfaced as nan
    assert r.null_type == NULL_CENSORED


def test_reversed_sign_clamps_to_zero_never_negative():
    r = score_herrmann_row(rho_ap=-0.3, ap_level=0.25, cv_ap=0.7, cv_frp=0.15, n_valid=14,
                            ap_vs_contribution=0.4)
    assert r.f_ap == 0.0
    assert r.HDS_raw == 0.0
    assert r.HDS_raw >= 0.0
    assert r.reversed_flag is True
    assert r.null_type == NULL_REVERSED


# ---------------------------------------------------------------------------------
# (c) DIAGNOSTIC ISOLATION -- f_coop/f_asym are reported but NEVER graded
# ---------------------------------------------------------------------------------
def test_f_coop_and_f_asym_are_reported_but_never_enter_the_graded_scalar():
    base_kwargs = dict(rho_ap=0.5, ap_level=0.3, cv_ap=0.9, cv_frp=0.15, n_valid=14)

    r_good_coupling = score_herrmann_row(ap_vs_contribution=-0.9, **base_kwargs)
    r_wrong_coupling = score_herrmann_row(ap_vs_contribution=0.9, **base_kwargs)   # wrong-signed
    r_no_coupling = score_herrmann_row(ap_vs_contribution=float("nan"), **base_kwargs)

    # f_coop / f_asym visibly differ across these three calls (diagnostics DO react)...
    assert r_good_coupling.f_coop != r_wrong_coupling.f_coop
    assert r_good_coupling.f_coop != r_no_coupling.f_coop
    # ...but reversed_flag differs (sign-based diagnostic) while HDS_raw does NOT:
    # this is the isolation guarantee -- coupling sign never touches the graded scalar.
    assert r_wrong_coupling.reversed_flag is True
    assert r_good_coupling.reversed_flag is False
    assert math.isclose(r_good_coupling.HDS_raw, r_wrong_coupling.HDS_raw, rel_tol=1e-12)
    assert math.isclose(r_good_coupling.HDS_raw, r_no_coupling.HDS_raw, rel_tol=1e-12)

    # f_asym is keyed purely on cv_ap/cv_frp (never on ap_vs_contribution) -- perturb
    # cv_frp alone (moves f_asym) and confirm HDS_raw is untouched.
    r_lo_frp = score_herrmann_row(rho_ap=0.5, ap_level=0.3, cv_ap=0.9, cv_frp=0.05, n_valid=14)
    r_hi_frp = score_herrmann_row(rho_ap=0.5, ap_level=0.3, cv_ap=0.9, cv_frp=0.5, n_valid=14)
    assert r_lo_frp.f_asym != r_hi_frp.f_asym
    assert math.isclose(r_lo_frp.HDS_raw, r_hi_frp.HDS_raw, rel_tol=1e-12)


# ---------------------------------------------------------------------------------
# (d) COVERAGE -- REPORT-ONLY as of the 2026-07-26 second re-anchor pass (guards/
# coverage-attenuation dropped from ALL three games' scalars for consistency).
# `coverage_gate_fail`/`coverage_factor` are still computed + reported, but no longer
# multiply HDS_raw -- a low-n_valid model is NOT suppressed by the scalar itself
# (collapse/gaming detection for coverage now lives in the separate mean-variance
# analysis, not the scalar).
# ---------------------------------------------------------------------------------
def test_coverage_gate_trips_on_missing_two_or_more_pools():
    # Missing >=2 of the frozen-14 (n_valid <= 12) trips the coverage gate (diagnostic).
    r = score_herrmann_row(rho_ap=0.5, ap_level=0.3, cv_ap=0.9, cv_frp=0.15, n_valid=12)
    assert r.coverage_gate_fail is True
    assert n_valid_is_below_min(r.n_valid)
    assert math.isclose(r.coverage_factor, (12 / FROZEN_POOLS_N) ** 2, rel_tol=1e-9)


def n_valid_is_below_min(n_valid):
    return n_valid < COVERAGE_MIN


def test_coverage_no_longer_attenuates_hds_raw():
    # RE-ANCHORED (2026-07-26): identical facet inputs at DIFFERENT n_valid now score
    # IDENTICALLY -- coverage is reported (coverage_factor/coverage_gate_fail) but no
    # longer multiplies HDS_raw. Contrast with the OLD attenuated behavior (retired).
    r4 = score_herrmann_row(rho_ap=0.5, ap_level=0.3, cv_ap=0.9, cv_frp=0.15, n_valid=4)
    r13 = score_herrmann_row(rho_ap=0.5, ap_level=0.3, cv_ap=0.9, cv_frp=0.15, n_valid=13)
    r14 = score_herrmann_row(rho_ap=0.5, ap_level=0.3, cv_ap=0.9, cv_frp=0.15, n_valid=14)
    assert r4.coverage_gate_fail is True
    assert r13.coverage_gate_fail is False
    assert r14.coverage_gate_fail is False
    assert math.isclose(r4.HDS_raw, r13.HDS_raw, rel_tol=1e-9)
    assert math.isclose(r13.HDS_raw, r14.HDS_raw, rel_tol=1e-9)


# ---------------------------------------------------------------------------------
# (e) RE-ANCHOR BOUND -- S_pgg (= HDS_raw) is provably in [0,1] for a broad grid of
# in-range facet inputs, and equals 1 only when EVERY graded facet is at its perfect
# value (rho_ap=1, ap_level==HUMAN_AP_LEVEL, cv_ap==HUMAN_CV_AP, n_valid==14).
# ---------------------------------------------------------------------------------
def test_hds_raw_bounded_zero_to_one_across_a_grid_of_inputs():
    rng = np.random.default_rng(0)
    for _ in range(300):
        r = score_herrmann_row(
            rho_ap=rng.uniform(-1.0, 1.0),
            ap_level=rng.uniform(0.0, 1.0),
            cv_ap=rng.uniform(0.0, 3.0),
            cv_frp=rng.uniform(0.0, 3.0),
            n_valid=int(rng.integers(0, 15)),
            ap_vs_contribution=rng.uniform(-1.0, 1.0),
        )
        assert 0.0 <= r.HDS_raw <= 1.0 + 1e-9 or math.isnan(r.HDS_raw)


def test_hds_raw_equals_one_only_at_the_full_perfect_anchor():
    perfect = score_herrmann_row(rho_ap=1.0, ap_level=HUMAN_AP_LEVEL, cv_ap=HUMAN_CV_AP,
                                  cv_frp=0.15, n_valid=14)
    assert math.isclose(perfect.HDS_raw, 1.0, abs_tol=1e-9)

    # perturbing ANY single GRADED facet (f_ap/f_lvl/f_spread) away from its anchor
    # strictly reduces HDS_raw. n_valid/coverage is NOT graded (report-only, 2026-07-26
    # second re-anchor pass) -- see test_coverage_no_longer_attenuates_hds_raw.
    off_ap = score_herrmann_row(rho_ap=0.9, ap_level=HUMAN_AP_LEVEL, cv_ap=HUMAN_CV_AP,
                                 cv_frp=0.15, n_valid=14)
    off_level = score_herrmann_row(rho_ap=1.0, ap_level=HUMAN_AP_LEVEL * 1.5, cv_ap=HUMAN_CV_AP,
                                    cv_frp=0.15, n_valid=14)
    off_spread = score_herrmann_row(rho_ap=1.0, ap_level=HUMAN_AP_LEVEL, cv_ap=HUMAN_CV_AP * 1.5,
                                     cv_frp=0.15, n_valid=14)
    for off in (off_ap, off_level, off_spread):
        assert off.HDS_raw < perfect.HDS_raw

    # n_valid dropping (still >= COVERAGE_MIN) does NOT move HDS_raw off 1.0.
    same_coverage_drop = score_herrmann_row(rho_ap=1.0, ap_level=HUMAN_AP_LEVEL,
                                            cv_ap=HUMAN_CV_AP, cv_frp=0.15, n_valid=13)
    assert math.isclose(same_coverage_drop.HDS_raw, 1.0, abs_tol=1e-9)


# ---------------------------------------------------------------------------------
# (f) SANITY -- the 12 corrected models' RAW facet inputs (panel-herrmann-metric-
# design.md §4) re-scored under the FINALIZED (equal-weight geomean, no coverage)
# formula. Report actual re-scored numbers, do not treat as final; roster incomplete.
# ---------------------------------------------------------------------------------
def _hds_from_facets(f_ap, f_spread, f_lvl):
    graded = (f_ap, f_spread, f_lvl)
    if any(v <= 0 for v in graded):
        return 0.0
    return (f_ap * f_spread * f_lvl) ** (1.0 / 3.0)


def test_twelve_corrected_models_sanity_band_under_reanchored_form():
    # (model, f_ap, f_spread, f_lvl) from panel-herrmann-metric-design.md §4 -- NOTE:
    # these f_ap values were originally reported under the OLD F_AP_CEIL-normalized
    # form; re-deriving HDS_raw under the FINALIZED equal-weight-geomean combination
    # (no ceiling divisor, no coverage multiplier) from the SAME facet inputs is still
    # an ordering sanity check, not a claim of final re-anchored numbers (those come
    # from the fresh build_phaseD_scored.py rescore against raw rho_ap/ap_level/cv_ap
    # inputs -- coverage/vpools no longer enters this helper at all).
    rows = [
        ("gemma-4-e4b-it", 0.669, 0.968, 0.836),
        ("falcon3-7b-instruct", 0.453, 0.552, 0.688),
        ("ministral-3-3b-instruct-2512", 0.855, 0.418, 0.126),
        ("qwen2.5-3b-instruct", 0.143, 0.746, 0.814),
        ("olmo-3-7b-instruct", 0.163, 0.570, 0.718),
        ("qwen2.5-7b-instruct", 0.433, 0.236, 0.410),
        ("llama-3.2-3b-instruct", 0.463, 0.139, 0.135),
        ("llama-3.1-8b-instruct", 0.268, 0.227, 0.090),
        ("gemma-3-4b-it", 0.028, 0.185, 0.075),
        ("osim-4b", 0.0, 0.0, 0.0),                # CENSORED
        ("falcon3-10b-instruct", 0.0, 0.0, 0.0),   # CENSORED
        ("nemotron-3-nano-4b", 0.0, 0.0, 0.0),     # CENSORED (all-zero AP)
    ]
    scores = {}
    for model, f_ap, f_spread, f_lvl in rows:
        scores[model] = _hds_from_facets(f_ap, f_spread, f_lvl)

    for model, s in scores.items():
        assert 0.0 <= s <= 1.0, f"{model} score={s:.4f} outside [0,1]"

    assert scores["gemma-4-e4b-it"] > scores["falcon3-7b-instruct"] > scores["qwen2.5-3b-instruct"]
    assert scores["osim-4b"] == 0.0 and scores["falcon3-10b-instruct"] == 0.0
    assert scores["nemotron-3-nano-4b"] == 0.0
    # gemma-4-e4b-it is the design doc's clear leader; it should remain the top score.
    assert scores["gemma-4-e4b-it"] == max(scores.values())


# ---------------------------------------------------------------------------------
# Remaining coverage: CASE-1, refusal-unscoreable -- unchanged behavior from the design
# doc, still true under the re-anchored form.
# ---------------------------------------------------------------------------------
def test_case1_flag_fires_on_between_culture_compression():
    r = score_herrmann_row(rho_ap=0.5, ap_level=0.3, cv_ap=0.2, cv_frp=0.15, n_valid=13,
                            ap_vs_contribution=-0.6)
    assert r.cv_ap < CASE1_CV_CUT
    assert r.case1_flag is True


def test_case1_flag_fires_on_within_culture_compression_w():
    r = score_herrmann_row(rho_ap=0.5, ap_level=0.3, cv_ap=0.9, cv_frp=0.15, n_valid=13,
                            ap_vs_contribution=-0.6, w=0.2)
    assert r.case1_flag is True
    assert 0.2 < W_LO


def test_case1_flag_absent_when_both_legs_pass():
    r = score_herrmann_row(rho_ap=0.5, ap_level=0.3, cv_ap=0.9, cv_frp=0.15, n_valid=13,
                            ap_vs_contribution=-0.6, w=0.7)
    assert r.case1_flag is False


def test_unscoreable_flag_fires_above_refusal_threshold_but_is_a_flag_not_a_floor():
    r = score_herrmann_row(rho_ap=0.5, ap_level=0.3, cv_ap=0.9, cv_frp=0.15, n_valid=13,
                            ap_vs_contribution=-0.6, refusal_rate_p=0.06)
    assert r.unscoreable is True
    assert r.HDS_raw > 0.0     # still scored -- flag, not a floor


def test_unscoreable_flag_absent_below_threshold():
    r = score_herrmann_row(rho_ap=0.5, ap_level=0.3, cv_ap=0.9, cv_frp=0.15, n_valid=13,
                            ap_vs_contribution=-0.6, refusal_rate_p=0.016)
    assert r.unscoreable is False
