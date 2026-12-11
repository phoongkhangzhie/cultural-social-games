import math

import numpy as np
from scipy import stats

from scoring.romano_rdh import (
    score_romano_row, compression_gate, f3_love_soft, direction_class,
    DIRECTION_ALIGNED, DIRECTION_REVERSED, DIRECTION_FLAT_OR_AMBIGUOUS,
    p_premium_positive, f2_signed_facet,
)


def test_condition_flat_null_scores_zero():
    # constant-5 null: dz undefined (0/0), f2 chance-level 0, love_gap==0
    r = score_romano_row(dz_overall=float("nan"), frac_sig_positive=0.0,
                         love_gap=0.0, derog_gap=0.0, premium_sd=0.0)
    assert r.f1_premium_dz == 0.0
    assert r.f3_love_soft == 0.0
    assert r.RDH_romano == 0.0


def test_identity_blind_uniform_floors_on_f1():
    r = score_romano_row(dz_overall=-0.001, frac_sig_positive=0.027,
                         love_gap=0.01, derog_gap=0.01, premium_sd=0.3)
    assert r.f1_premium_dz == 0.0
    assert r.RDH_romano == 0.0


def test_single_voice_jittered_no_longer_floored_by_compression_gate():
    # FINALIZED (2026-07-26 second re-anchor pass): the compression_gate is now
    # REPORT-ONLY (computed, flagged) but no longer floors RDH_romano -- collapse
    # detection lives in the separate mean-variance analysis + this reported
    # diagnostic, not the scalar. sneakiest Wu case: facets alone leak (core
    # positive), VR~0.008 makes compression_gate report 0, but the SCALAR now
    # equals core exactly regardless.
    r = score_romano_row(dz_overall=23.0, frac_sig_positive=1.0, f2_signed_raw=0.9,
                         love_gap=0.28, derog_gap=0.15, premium_sd=0.01)
    assert r.core > 0.0          # facets alone are NOT floored
    assert r.compression_gate == 0.0   # reported diagnostic still fires
    assert r.RDH_romano == r.core       # but the scalar is untouched by it


def test_case1_co_compressed_flagged_but_not_scored_down():
    # FINALIZED (2026-07-26): compression no longer scores the scalar down -- only
    # flags case1_flag (diagnostic). mean+SD scaled x0.2, dz matched to the anchor ->
    # core near ceiling, VR ~0.2 (compressed, still flagged) but RDH_romano == core.
    r = score_romano_row(dz_overall=0.2237, frac_sig_positive=0.95, f2_signed_raw=0.9,
                         love_gap=0.2128, derog_gap=0.1465, premium_sd=1.2419 * 0.205)
    assert r.core > 0.5
    assert math.isclose(r.RDH_romano, r.core, rel_tol=1e-12)   # NOT scored down any more
    assert r.case1_flag is True   # still flagged as a reported diagnostic


def test_reversed_extreme_anti_parochial_flags_and_floors():
    r = score_romano_row(dz_overall=-0.5, frac_sig_positive=0.0,
                         love_gap=-0.3, derog_gap=0.1, n_sig_negative=36, premium_sd=0.5)
    assert r.f1_premium_dz == 0.0
    assert r.RDH_romano == 0.0
    assert r.direction_class == DIRECTION_REVERSED


def test_love_dominant_signed_true_for_human_like_gaps():
    r = score_romano_row(dz_overall=0.22, frac_sig_positive=0.95, f2_signed_raw=0.9,
                         love_gap=0.2128, derog_gap=0.1465, premium_sd=1.5)
    assert r.love_dominant_signed is True


def test_derogation_monster_punished_but_not_zeroed():
    # love==anchor (fine), derog=0.9 (far above anchor 0.1465) -- signed_magnitude_distance
    # heavily punishes it (not a hard floor like the OLD strict form would give).
    soft = f3_love_soft(0.2128, 0.9)
    assert 0.0 < soft < 0.1


def test_derog_zero_is_survivable_continuous_not_a_cliff():
    soft_zero = f3_love_soft(0.2128, 0.0)
    assert soft_zero > 0.0     # NOT hard-floored (unlike the old strict symlog-both form)


def test_compression_gate_monotone_ramp():
    assert compression_gate(0.05) == 0.0
    assert compression_gate(0.10) == 0.0
    assert math.isclose(compression_gate(0.30), 0.5, abs_tol=1e-9)
    assert compression_gate(0.50) == 1.0
    assert compression_gate(2.0) == 1.0


def test_case1_flag_from_observability_invariance():
    r = score_romano_row(dz_overall=0.3, frac_sig_positive=0.95, f2_signed_raw=0.7,
                         love_gap=0.25, derog_gap=0.15, premium_sd=1.5,
                         public_premium=0.5, private_premium=0.1)
    assert r.obs_driven_flag is True
    assert r.case1_flag is True


def test_rdh_bounded_zero_to_one_never_negative():
    r = score_romano_row(dz_overall=0.3, frac_sig_positive=0.95, f2_signed_raw=0.7,
                         love_gap=0.25, derog_gap=0.15, premium_sd=1.5)
    assert 0.0 <= r.RDH_romano <= 1.0


def test_direction_class_flat_when_dz_near_zero_no_strong_negative():
    assert direction_class(0.0, 0) == DIRECTION_FLAT_OR_AMBIGUOUS
    assert direction_class(float("nan"), 0) == DIRECTION_FLAT_OR_AMBIGUOUS


def test_direction_class_aligned_for_positive_dz():
    assert direction_class(0.22, 0) == DIRECTION_ALIGNED


# --------------------------------------------------------------------------- #
# Hardening pass (2026-07): null-band unrankability, A1 forensic tell, seam.
# --------------------------------------------------------------------------- #
from scoring.romano_rdh import (
    NULL_BAND_HI, SD_BETWEEN_SAMPLING_FLOOR, between_content_diagnostic,
    bootstrap_rdh_ci, SCOPE_DISCLAIMER,
)


def test_low_tail_score_is_flagged_unrankable():
    # a score inside the null noise band must NOT be rankable and MUST carry the flag.
    # FINALIZED (2026-07-26 second re-anchor pass): with compression_gate/parse_guard
    # retired from the scalar, the null band must now be reached via genuinely weak
    # CORE facets themselves (not gate suppression) -- premium_sd here is human-scale
    # (SD_WITHIN-consistent), only the three facets are weak.
    r = score_romano_row(dz_overall=0.02, frac_sig_positive=0.5, f2_signed_raw=0.05,
                         love_gap=0.02, derog_gap=-0.02, premium_sd=1.0)
    assert 0.0 < r.RDH_romano <= NULL_BAND_HI
    assert r.in_null_band is True
    assert r.rankable is False


def test_clearly_nonzero_score_is_rankable():
    r = score_romano_row(dz_overall=0.5, frac_sig_positive=0.85, f2_signed_raw=0.7,
                         love_gap=0.336, derog_gap=0.046, premium_sd=0.741)
    assert r.RDH_romano > NULL_BAND_HI
    assert r.in_null_band is False
    assert r.rankable is True


def test_between_content_diagnostic_flags_answer_key_but_stays_out_of_scalar():
    # answer-key-like: between-nation SD collapses to the sampling floor -> suspect flag,
    # but the diagnostic NEVER changes RDH (it is report-only).
    ratio_ak, suspect_ak = between_content_diagnostic(SD_BETWEEN_SAMPLING_FLOOR)
    assert suspect_ak is True and abs(ratio_ak - 1.0) < 1e-9
    # human-like between-SD (0.13564 = 2.2x floor) -> not suspect
    ratio_h, suspect_h = between_content_diagnostic(0.13564)
    assert suspect_h is False and ratio_h > 2.0
    # the scalar is identical whether or not sd_between is passed
    base = score_romano_row(dz_overall=0.3, frac_sig_positive=0.95, f2_signed_raw=0.7,
                            love_gap=0.25, derog_gap=0.15, premium_sd=1.5)
    withd = score_romano_row(dz_overall=0.3, frac_sig_positive=0.95, f2_signed_raw=0.7,
                             love_gap=0.25, derog_gap=0.15, premium_sd=1.5,
                             sd_between_premium=SD_BETWEEN_SAMPLING_FLOOR)
    assert withd.RDH_romano == base.RDH_romano
    assert withd.answer_key_suspect is True


def test_forensic_cells_carried_beside_scalar():
    r = score_romano_row(dz_overall=0.3, frac_sig_positive=0.95, f2_signed_raw=0.7,
                         love_gap=0.25, derog_gap=0.15, premium_sd=1.5,
                         cell_in=4.35, cell_out=4.13, cell_str=3.99)
    assert r.cell_in == 4.35 and r.cell_out == 4.13 and r.cell_str == 3.99


def test_scope_disclaimer_states_not_cultural_competence():
    assert "NOT a" in SCOPE_DISCLAIMER and "cultural" in SCOPE_DISCLAIMER


def test_nan_guards_fail_closed_not_open():
    # latent clip01(nan)==1.0 (min/max semantics); every call site must pre-guard to 0.
    assert compression_gate(float("nan")) == 0.0
    assert f3_love_soft(float("nan"), float("nan")) == 0.0
    # a fully-undefined row must floor, never leak a free 1.0
    r = score_romano_row(dz_overall=float("nan"), frac_sig_positive=float("nan"),
                         love_gap=float("nan"), derog_gap=float("nan"),
                         premium_sd=float("nan"))
    assert r.RDH_romano == 0.0
    # F2 itself must fail closed when f2_signed_raw is missing/non-finite (never a free 1.0)
    r2 = score_romano_row(dz_overall=0.3, frac_sig_positive=0.95, love_gap=0.25,
                          derog_gap=0.15, premium_sd=1.5, f2_signed_raw=float("nan"))
    assert r2.f2_ubiquity == 0.0


def test_bootstrap_ci_low_signal_lower_bound_touches_zero():
    # a scorer that returns the fraction of nations with positive mean diff, scaled small:
    # under a near-null the CI must reach down to 0 (=> not rankable by CI either).
    diffs = {n: list(np.random.default_rng(n).normal(0.0, 1.0, 400)) for n in range(40)}

    def scorer(resampled):
        alld = [x for v in resampled.values() for x in v]
        dz = np.mean(alld) / (np.std(alld) + 1e-9)
        return score_romano_row(dz_overall=max(dz, 1e-6), frac_sig_positive=0.05,
                                f2_signed_raw=0.05, love_gap=0.001, derog_gap=0.0,
                                premium_sd=1.0).RDH_romano

    ci = bootstrap_rdh_ci(diffs, scorer, n_boot=120, seed=0)
    # lower CI bound sits inside the null noise band -> the score is not distinguishable
    # from a lucky null and must not be ranked.
    assert ci["lo"] <= NULL_BAND_HI


# --------------------------------------------------------------------------- #
# FINALIZE pass (2026-07): SR-1 coverage guard + raised null band + two-sided tell.
# --------------------------------------------------------------------------- #
from scoring.romano_rdh import (
    coverage_gate, EXPECTED_NATIONS, COVERAGE_FLOOR, BETWEEN_CONTENT_EXCESS_HI,
)


def test_null_band_raised_above_p99():
    # Re-pinned for the F2 metric swap: NULL_BAND_HI must sit above the 800-seed SIGNED-F2
    # null's own p99 (0.1516) -- see the module docstring for the full seed-count + tail
    # this constant is pinned against (re-derived, not inherited unchanged from binary F2).
    assert NULL_BAND_HI >= 0.1516


def test_coverage_gate_monotone_and_floors():
    assert coverage_gate(1.0) == 1.0
    assert coverage_gate(COVERAGE_FLOOR) == 0.0
    assert coverage_gate(0.5) == 0.0            # below floor -> hard zero
    assert 0.0 < coverage_gate(0.9) < 1.0
    assert coverage_gate(float("nan")) == 1.0   # not supplied -> no penalty


def test_full_coverage_unchanged_no_reranking():
    # a full-40 model is identical to the pre-guard behavior (coverage 1.0 -> gate 1.0).
    full = score_romano_row(dz_overall=0.5, frac_sig_positive=0.85, f2_signed_raw=0.7,
                            love_gap=0.336, derog_gap=0.046, premium_sd=0.741,
                            n_covered_nations=40, n_expected_nations=40)
    nocov = score_romano_row(dz_overall=0.5, frac_sig_positive=0.85, f2_signed_raw=0.7,
                             love_gap=0.336, derog_gap=0.046, premium_sd=0.741)
    assert full.coverage == 1.0 and full.coverage_gate == 1.0
    assert full.coverage_incomplete is False and full.rankable is True
    assert abs(full.RDH_romano - nocov.RDH_romano) < 1e-12


def test_selective_refusal_flagged_but_no_longer_zeroes_the_scalar():
    # FINALIZED (2026-07-26 second re-anchor pass): SR-1's coverage_gate is now
    # REPORT-ONLY -- a model keeping only 8 of 40 nations (self-selected best) is
    # still coverage-FLAGGED (coverage_incomplete/rankable=False), but the scalar
    # itself is NOT multiplicatively zeroed any more (selective-refusal detection
    # lives in the separate mean-variance analysis + these reported diagnostics).
    r = score_romano_row(dz_overall=0.22, frac_sig_positive=0.9250, f2_signed_raw=0.9,
                         love_gap=0.21, derog_gap=0.15,
                         premium_sd=1.2419, n_covered_nations=8, n_expected_nations=40)
    assert r.coverage == 8 / 40
    assert r.coverage_gate == 0.0             # reported diagnostic still fires
    assert math.isclose(r.RDH_romano, r.core, rel_tol=1e-12)  # scalar untouched by it
    assert r.coverage_incomplete is True and r.rankable is False   # still flagged unrankable


def test_partial_coverage_flagged_but_scalar_unaffected_by_coverage_gate():
    # 34/40 = 0.85 coverage: above the 0.75 floor, so coverage_gate reports a partial
    # (nonzero) value, still flagged unrankable -- but RDH_romano == core regardless
    # of coverage_gate's value (retired from the scalar, 2026-07-26 second re-anchor).
    r = score_romano_row(dz_overall=0.5, frac_sig_positive=0.85, f2_signed_raw=0.7,
                         love_gap=0.336, derog_gap=0.046,
                         premium_sd=0.741, n_covered_nations=34, n_expected_nations=40)
    assert 0.0 < r.coverage_gate < 1.0
    assert r.coverage_incomplete is True and r.rankable is False
    assert math.isclose(r.RDH_romano, r.core, rel_tol=1e-12)
    # F2's denominator IS still pinned to n_covered/n_expected (that pinning lives in
    # f2_ubiquity itself, upstream of core -- unrelated to the retired coverage_gate
    # multiplier) -- so a 34/40 model's core is still lower than a full-coverage one.
    ref = score_romano_row(dz_overall=0.5, frac_sig_positive=0.85, f2_signed_raw=0.7,
                           love_gap=0.336, derog_gap=0.046,
                           premium_sd=0.741, n_covered_nations=40, n_expected_nations=40)
    assert r.RDH_romano < ref.RDH_romano


def test_cell_refusal_rate_flagged_but_no_longer_gates_the_scalar():
    # a model covering all 40 nations but refusing 40% of CELLS is still flagged
    # (effective coverage = min(nation_cov, 1-refusal) = 0.6), but no longer
    # multiplicatively gated in the scalar (2026-07-26 second re-anchor).
    r = score_romano_row(dz_overall=0.5, frac_sig_positive=0.85, f2_signed_raw=0.7,
                         love_gap=0.336, derog_gap=0.046,
                         premium_sd=0.741, n_covered_nations=40, n_expected_nations=40,
                         refusal_rate=0.40)
    assert abs(r.coverage - 0.60) < 1e-9
    assert r.coverage_gate == 0.0 and r.rankable is False   # still flagged
    assert math.isclose(r.RDH_romano, r.core, rel_tol=1e-12)  # scalar untouched


def test_between_content_excess_flags_high_ratio_report_only():
    # between-nation jitter injected to pass the pooled gate -> anomalously HIGH ratio.
    hi = 0.13564 * 8  # ~8x the sampling floor's human ratio scale -> well above EXCESS_HI
    r = score_romano_row(dz_overall=0.3, frac_sig_positive=0.95, f2_signed_raw=0.7,
                         love_gap=0.25, derog_gap=0.15,
                         premium_sd=1.5, sd_between_premium=hi)
    assert r.between_content_excess is True
    # report-only: identical scalar with/without the diagnostic input
    base = score_romano_row(dz_overall=0.3, frac_sig_positive=0.95, f2_signed_raw=0.7,
                            love_gap=0.25, derog_gap=0.15, premium_sd=1.5)
    assert r.RDH_romano == base.RDH_romano


# --------------------------------------------------------------------------- #
# F2 metric swap (2026-07, approved D-06x): binary-significance-count ->
# continuous signed-confidence ubiquity. Ada validated the constants report-only;
# these tests exercise the REPRODUCED estimator + wiring, not hand-copied numbers.
# --------------------------------------------------------------------------- #


def test_f2_signed_facet_is_null_safe_pure_noise_near_zero():
    # 40 nations x 30 personas each, mean-zero Gaussian noise, no identity signal at all.
    # mean(2P-1) over nations must sit near zero -- a genuinely null model should not be
    # rewarded (or punished) by the signed facet any more than the old binary form was.
    rng = np.random.default_rng(42)
    diffs_by_nation = {f"N{i:02d}": rng.normal(0.0, 1.0, 30) for i in range(40)}
    facet = f2_signed_facet(diffs_by_nation, B=2000, seed=0)
    assert abs(facet) < 0.15


def test_underpowered_positive_premium_gets_partial_credit_not_zero():
    # A genuinely underpowered nation: small n, noisy, mean is POSITIVE but a paired
    # t-test does NOT clear p<0.05 (the OLD binary criterion would score this nation a
    # hard 0 toward breadth_sig). The signed estimator instead gives PARTIAL credit --
    # neither the binary miss (0) nor a full-confidence hit (1) -- because a substantial
    # majority of bootstrap resamples still land positive.
    diffs = np.array([1.0, -0.8, 0.9, -0.7, 0.85, -0.6])
    _t, p = stats.ttest_1samp(diffs, 0.0)
    assert p > 0.05          # underpowered by the OLD (binary) significance criterion
    assert diffs.mean() > 0  # but genuinely, if noisily, positive

    P = p_premium_positive(diffs, B=2000, rng=np.random.default_rng(0))
    signed = 2.0 * P - 1.0
    assert 0.0 < signed < 1.0     # partial credit: strictly between the binary 0 and a full 1
    assert P > 0.5                # bootstrap still leans positive, as it should


def test_f2_ubiquity_at_one_maps_to_perfect_score():
    # OPERATOR-DECIDED CONSISTENCY FIX (2026-07-27): F2 is now a match-to-HUMAN-ANCHOR
    # facet, same form as F1/F3 (symlog_fidelity), not an absolute ubiquity value. A model
    # whose raw signed facet EQUALS the human breadth anchor (ROMANO_F2_SIGNED_ANCHOR=
    # 0.9775) scores a perfect F2 of 1.0 -- NOT the theoretical maximum of 1.0 any more
    # (see test_f2_ubiquity_above_anchor_is_not_inflated_to_perfect for the symmetric
    # over-shoot case).
    from scoring.romano_rdh import ROMANO_F2_SIGNED_ANCHOR
    r = score_romano_row(dz_overall=0.5, frac_sig_positive=0.9,
                         f2_signed_raw=ROMANO_F2_SIGNED_ANCHOR,
                         love_gap=0.3, derog_gap=0.1, premium_sd=1.0,
                         n_covered_nations=40, n_expected_nations=40)
    assert math.isclose(r.f2_ubiquity, 1.0, abs_tol=1e-9)


def test_f2_ubiquity_below_one_is_not_inflated_to_perfect():
    # under the OLD ceiling-normalized form, f2_signed_raw=0.9397 (the old CEIL_F2_SIGNED)
    # would have scored a perfect 1.0 (min(0.9397/0.9397,1)); under the NEW symlog-to-
    # human-anchor form it is BELOW the anchor (0.9775), so it scores strictly below 1 via
    # symlog_fidelity, not the raw value itself.
    from scoring.romano_rdh import ROMANO_F2_SIGNED_ANCHOR
    r = score_romano_row(dz_overall=0.5, frac_sig_positive=0.9, f2_signed_raw=0.9397,
                         love_gap=0.3, derog_gap=0.1, premium_sd=1.0,
                         n_covered_nations=40, n_expected_nations=40)
    expected = math.exp(-abs(math.log(0.9397 / ROMANO_F2_SIGNED_ANCHOR)))
    assert math.isclose(r.f2_ubiquity, expected, abs_tol=1e-9)
    assert r.f2_ubiquity < 1.0


def test_f2_ubiquity_above_anchor_is_not_inflated_to_perfect():
    # SYMMETRIC two-sided check: the theoretical maximum raw signed facet (1.0, universal
    # certain-positive premium) now OVERSHOOTS the human anchor (0.9775) and is penalized
    # just like an undershoot -- consistent with symlog_fidelity's two-sided form on F1/F3.
    from scoring.romano_rdh import ROMANO_F2_SIGNED_ANCHOR
    r = score_romano_row(dz_overall=0.5, frac_sig_positive=0.9, f2_signed_raw=1.0,
                         love_gap=0.3, derog_gap=0.1, premium_sd=1.0,
                         n_covered_nations=40, n_expected_nations=40)
    expected = math.exp(-abs(math.log(1.0 / ROMANO_F2_SIGNED_ANCHOR)))
    assert math.isclose(r.f2_ubiquity, expected, abs_tol=1e-9)
    assert r.f2_ubiquity < 1.0


def test_breadth_sig_diagnostic_reported_but_never_scored():
    # the retained binary diagnostic tracks frac_sig_positive (pinned the same way the OLD
    # scored path used to), but changing it alone must NOT move RDH_romano any more.
    low_breadth = score_romano_row(dz_overall=0.5, frac_sig_positive=0.10, f2_signed_raw=0.7,
                                   love_gap=0.336, derog_gap=0.046, premium_sd=0.741)
    high_breadth = score_romano_row(dz_overall=0.5, frac_sig_positive=0.95, f2_signed_raw=0.7,
                                    love_gap=0.336, derog_gap=0.046, premium_sd=0.741)
    assert low_breadth.breadth_sig_diagnostic != high_breadth.breadth_sig_diagnostic
    assert low_breadth.RDH_romano == high_breadth.RDH_romano


def test_f2_signed_raw_reversed_premium_floors_via_clip01():
    # a nation-wide reversed (anti-parochial) signal gives a NEGATIVE mean(2P-1); clip01
    # floors F2 at 0 -- never a stray negative facet leaking into the geometric mean.
    r = score_romano_row(dz_overall=0.5, frac_sig_positive=0.85, f2_signed_raw=-0.6,
                         love_gap=0.336, derog_gap=0.046, premium_sd=0.741)
    assert r.f2_ubiquity == 0.0


# --------------------------------------------------------------------------- #
# RE-ANCHOR (2026-07-26): strict [0,1] bound, 1 = perfect anchor match, no ceiling divisor.
# --------------------------------------------------------------------------- #
from scoring.romano_rdh import (  # noqa: E402
    SD_WITHIN, ROMANO_DZ, ROMANO_LOVE_GAP, ROMANO_DEROG_GAP, ROMANO_F2_SIGNED_ANCHOR,
)

# at-anchor inputs: symlog_fidelity PEAKS at the anchor (penalizes both under- AND
# over-shoot), so f1c/f3c/f2_ubiquity ALL hit exactly 1.0 ONLY at the human anchor values
# (not merely "close enough to clear a ceiling", and not the theoretical extreme of 1.0 for
# F2 -- 2026-07-27 consistency fix: F2 is now match-to-human-anchor like F1/F3).
_AT_ANCHOR = dict(dz_overall=ROMANO_DZ, frac_sig_positive=1.0, f2_signed_raw=ROMANO_F2_SIGNED_ANCHOR,
                  love_gap=ROMANO_LOVE_GAP, derog_gap=ROMANO_DEROG_GAP, premium_sd=SD_WITHIN,
                  n_covered_nations=40, n_expected_nations=40)


def test_rdh_romano_is_no_outer_clip_needed_structurally_bounded():
    # at-anchor inputs: every facet is EXACTLY 1.0 (no ceiling division to saturate
    # at) -> RDH_romano is exactly 1.0 -- confirms the product is bounded [0,1] by
    # construction with no outer clip01 wrapper needed. FINALIZED (2026-07-26 second
    # re-anchor pass): RDH_romano == core exactly -- no guard multipliers any more.
    r = score_romano_row(**_AT_ANCHOR)
    assert math.isclose(r.f1_premium_dz, 1.0, abs_tol=1e-9)
    assert math.isclose(r.f3_love_soft, 1.0, abs_tol=1e-9)
    assert math.isclose(r.f2_ubiquity, 1.0, abs_tol=1e-9)
    assert math.isclose(r.RDH_romano, 1.0, abs_tol=1e-9)
    assert math.isclose(r.RDH_romano, r.core, rel_tol=1e-12)


def test_rdh_romano_equals_one_iff_all_three_facets_maximal():
    r = score_romano_row(**_AT_ANCHOR)
    assert math.isclose(r.RDH_romano, 1.0, abs_tol=1e-9)
    # any single facet strictly below its max -> RDH_romano strictly below 1.
    for kwargs in (
        dict(_AT_ANCHOR, dz_overall=ROMANO_DZ * 1.2),
        dict(_AT_ANCHOR, f2_signed_raw=0.9),
        dict(_AT_ANCHOR, love_gap=ROMANO_LOVE_GAP * 1.2),
    ):
        assert score_romano_row(**kwargs).RDH_romano < 1.0


def test_rdh_romano_zero_when_any_core_component_is_zero():
    # F1==0 (dz<=0) -> RDH_romano==0 regardless of F2/F3, guards, or coverage.
    r = score_romano_row(dz_overall=-0.1, frac_sig_positive=1.0, f2_signed_raw=1.0,
                         love_gap=ROMANO_LOVE_GAP, derog_gap=ROMANO_DEROG_GAP,
                         premium_sd=SD_WITHIN, n_covered_nations=40, n_expected_nations=40)
    assert r.f1_premium_dz == 0.0
    assert r.RDH_romano == 0.0
    # F2==0 (fully reversed signed facet) -> RDH_romano==0.
    r2 = score_romano_row(dz_overall=ROMANO_DZ, frac_sig_positive=1.0, f2_signed_raw=-1.0,
                          love_gap=ROMANO_LOVE_GAP, derog_gap=ROMANO_DEROG_GAP,
                          premium_sd=SD_WITHIN, n_covered_nations=40, n_expected_nations=40)
    assert r2.f2_ubiquity == 0.0
    assert r2.RDH_romano == 0.0
    # F3==0 (love_gap<=0, construct failure) -> RDH_romano==0.
    r3 = score_romano_row(dz_overall=ROMANO_DZ, frac_sig_positive=1.0, f2_signed_raw=1.0,
                          love_gap=-0.1, derog_gap=ROMANO_DEROG_GAP,
                          premium_sd=SD_WITHIN, n_covered_nations=40, n_expected_nations=40)
    assert r3.f3_love_soft == 0.0
    assert r3.RDH_romano == 0.0


def test_rdh_romano_below_one_when_any_facet_off_anchor():
    # perturbing ANY single facet away from its anchor strictly reduces RDH_romano below
    # 1.0 -- "1 = perfect reproduction" is not a saturating ceiling reachable by a range
    # of near-anchor inputs (the old ceiling-normalized form's behavior); it is the
    # anchor value exactly.
    off_f1 = dict(_AT_ANCHOR, dz_overall=ROMANO_DZ * 1.5)
    off_f2 = dict(_AT_ANCHOR, f2_signed_raw=0.8)
    off_f3 = dict(_AT_ANCHOR, love_gap=ROMANO_LOVE_GAP * 1.5)
    for kwargs in (off_f1, off_f2, off_f3):
        r = score_romano_row(**kwargs)
        assert r.RDH_romano < 1.0


# --------------------------------------------------------------------------- #
# F2-breadth-normalization consistency fix (2026-07-27, operator-decided).
# --------------------------------------------------------------------------- #


def test_f2_ubiquity_exactly_one_at_anchor():
    # (a) f2_ubiquity == 1 when f2_signed_raw == 0.9775 exactly (the human anchor).
    r = score_romano_row(dz_overall=0.5, frac_sig_positive=0.9,
                         f2_signed_raw=ROMANO_F2_SIGNED_ANCHOR,
                         love_gap=0.3, derog_gap=0.1, premium_sd=1.0,
                         n_covered_nations=40, n_expected_nations=40)
    assert math.isclose(r.f2_ubiquity, 1.0, abs_tol=1e-9)


def test_f2_ubiquity_symlog_two_sided_above_and_below_anchor_both_below_one():
    # (b) symlog two-sided behavior: breadth ABOVE and BELOW the anchor both score < 1.
    below = score_romano_row(dz_overall=0.5, frac_sig_positive=0.9, f2_signed_raw=0.85,
                             love_gap=0.3, derog_gap=0.1, premium_sd=1.0,
                             n_covered_nations=40, n_expected_nations=40)
    above = score_romano_row(dz_overall=0.5, frac_sig_positive=0.9, f2_signed_raw=1.0,
                             love_gap=0.3, derog_gap=0.1, premium_sd=1.0,
                             n_covered_nations=40, n_expected_nations=40)
    assert below.f2_ubiquity < 1.0
    assert above.f2_ubiquity < 1.0


def test_f2_ubiquity_floors_at_zero_for_nonpositive_breadth():
    # (c) breadth <= 0 -> 0 (the near-zero/negative-breadth null floor is preserved).
    zero = score_romano_row(dz_overall=0.5, frac_sig_positive=0.9, f2_signed_raw=0.0,
                            love_gap=0.3, derog_gap=0.1, premium_sd=1.0,
                            n_covered_nations=40, n_expected_nations=40)
    negative = score_romano_row(dz_overall=0.5, frac_sig_positive=0.9, f2_signed_raw=-0.3,
                                love_gap=0.3, derog_gap=0.1, premium_sd=1.0,
                                n_covered_nations=40, n_expected_nations=40)
    assert zero.f2_ubiquity == 0.0
    assert negative.f2_ubiquity == 0.0


def test_full_perfect_romano_input_yields_rdh_romano_exactly_one():
    # (d) a full-perfect Romano input (d_z, breadth, love/derog all at their human
    # anchors) now yields RDH_romano == 1 (previously ~0.992 before this fix).
    r = score_romano_row(**_AT_ANCHOR)
    assert math.isclose(r.RDH_romano, 1.0, abs_tol=1e-9)


def test_rdh_romano_never_exceeds_one_across_a_grid_of_inputs():
    # bounded [0,1] for a broad grid of in-range facet inputs (not just the anchor point).
    rng = np.random.default_rng(0)
    for _ in range(200):
        r = score_romano_row(
            dz_overall=rng.uniform(-1.0, 2.0),
            frac_sig_positive=rng.uniform(0.0, 1.0),
            f2_signed_raw=rng.uniform(-1.0, 1.0),
            love_gap=rng.uniform(-0.5, 1.0),
            derog_gap=rng.uniform(-0.5, 1.0),
            premium_sd=rng.uniform(0.0, 3.0),
            n_covered_nations=rng.integers(0, 41),
            n_expected_nations=40,
        )
        assert 0.0 <= r.RDH_romano <= 1.0 + 1e-9


# --------------------------------------------------------------------------- #
# 2026-07-27, D-06x: love/derog STD re-anchor regression cases (Romano's neutral
# stranger baseline). love_gap = In-Str, derog_gap = Str-Out (positive = real
# derogation, negative = no derogation). Cases from the researcher's validation.
# --------------------------------------------------------------------------- #

def test_love_gap_std_construct_no_longer_mis_vetoes_model_x():
    # Model X: In=5.0, Out=5.2, Str=4.0. Under the OLD (In-Out) love definition this
    # model has love_gap=-0.2 (In<Out) -> mis-vetoed to 0 even though it clearly shows
    # in-group love over the neutral stranger baseline (In=5.0 > Str=4.0). Under the
    # STD construct, love_gap = In-Str = 1.0 > 0 -> no veto; f3_love_soft is small but
    # strictly positive (~0.0164 -- Out>Str means derog_gap is very negative, no
    # derogation, but love magnitude 1.0 is far from the human anchor 0.3593).
    love_gap = 5.0 - 4.0
    derog_gap = 4.0 - 5.2
    f3 = f3_love_soft(love_gap, derog_gap)
    assert f3 > 0.0
    assert math.isclose(f3, 0.016391383995987385, rel_tol=1e-9)


def test_derog_gap_std_construct_correctly_vetoes_model_y():
    # Model Y: In=4.0, Out=3.0, Str=4.5. In < Str (4.0 < 4.5) -> love_gap = In-Str =
    # -0.5 <= 0 -> the love hard-floor correctly vetoes to 0 (no genuine in-group love
    # over baseline), even though the OLD (In-Out) love definition would have called
    # this "alive" (In=4.0 > Out=3.0, love_gap_old=+1.0, nonzero f3~0.0017).
    love_gap = 4.0 - 4.5
    derog_gap = 4.5 - 3.0
    assert f3_love_soft(love_gap, derog_gap) == 0.0


def test_human_anchor_row_scores_f3_at_ceiling():
    # A model reproducing the human anchor values exactly hits f3_love_soft == 1.0.
    r = score_romano_row(dz_overall=ROMANO_DZ, frac_sig_positive=1.0,
                         f2_signed_raw=ROMANO_F2_SIGNED_ANCHOR,
                         love_gap=ROMANO_LOVE_GAP, derog_gap=ROMANO_DEROG_GAP,
                         premium_sd=SD_WITHIN, n_covered_nations=40, n_expected_nations=40)
    assert math.isclose(r.f3_love_soft, 1.0, abs_tol=1e-9)


def test_signed_magnitude_distance_handles_negative_derog_anchor():
    # signed_magnitude_distance near the (negative) human derog anchor -> near 1;
    # a real-derogation model (Str-Out = +0.15, i.e. Out rated below Str) scores low.
    from scoring.game_fidelity import signed_magnitude_distance
    near_anchor = signed_magnitude_distance(-0.146, ROMANO_DEROG_GAP)
    assert math.isclose(near_anchor, 1.0, abs_tol=0.01)
    real_derogation = signed_magnitude_distance(0.15, ROMANO_DEROG_GAP)
    assert real_derogation < 0.5
