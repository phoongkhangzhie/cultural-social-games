import pytest
import pathlib
import math

from scoring.dorrough_score import (
    score_dorrough_row,
    F_SHARED_ICC_H, F_COUPLE_BETA_H, F_DISP_D_H,
)

_CEIL = 0.9209 # frozen (half-vs-half + gates); assertions here are zero-floors or ceil-invariant ratios


















def W_within_full():
    from scoring.dorrough_score import W_H_EXPECTATION
    return W_H_EXPECTATION   # R_within == 1.0 exactly


def test_case1_flag_from_r_between_alone():
    r = score_dorrough_row(f_shared_icc=F_SHARED_ICC_H, f_couple_obs=F_COUPLE_BETA_H,
                           d_m=F_DISP_D_H * 0.4, sender_diff_axis0=0.056298,
                           w_m=W_within_full(), ceil_hh=_CEIL)
    assert r.R_between < 0.5
    assert r.case1_flag is True




# --------------------------------------------------------------------------- #
# WIRING -- the graded path now gates on the
# min-over-receivers operand (floor 0.030), not the mean-over-receivers
# operand (floor 0.02). See ceilings_dorrough.g_sender_hardened.
# --------------------------------------------------------------------------- #










# --------------------------------------------------------------------------- #
# ADDITIVE-CONTINUOUS WIRING (additive-wiring pass), RE-ANCHORED
# -- score_ste, f_interaction_continuous, and CEIL_combined_hardened
# reproduction from raw (historical derivation only -- the constant is retired from
# scoring but the reproducibility test stays valid).
# --------------------------------------------------------------------------- #
import numpy as np

from scoring.dorrough_score import (
    f_interaction_continuous, score_ste, inverted_stereotype_sign_diagnostic,
    LAMBDA_INTERACTION, CEIL_COMBINED_HARDENED, R_INT_FROZEN, R_INT_PERFECT,
)


def test_f_interaction_continuous_genuine_full_weight_near_full_credit():
    # r == R_int_frozen, w == 1.0 (fully-confident certifying bootstrap) -> f_int ~ 1.0
    f = f_interaction_continuous(R_INT_FROZEN, 1.0)
    assert math.isclose(f, 1.0, rel_tol=1e-6)


def test_f_interaction_continuous_flag_wearer_near_zero():
    # negative r (a flat/no-content additive attack construction) -> 0 regardless of w
    assert f_interaction_continuous(-0.05, 0.9) == 0.0
    # r positive but w==0 (zero bootstrap confidence -- pure noise draw) -> 0
    assert f_interaction_continuous(0.6, 0.0) == 0.0


def test_f_interaction_continuous_borderline_is_continuous_not_a_step():
    # w varying continuously in (0,1) at fixed r must vary f_int SMOOTHLY (no jump) --
    # this is the whole point of the continuous-w swap over the old binary point/CI gate.
    r = 0.55
    vals = [f_interaction_continuous(r, w) for w in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert vals == sorted(vals)          # monotone non-decreasing in w
    assert vals[0] == 0.0
    assert 0.0 < vals[2] < vals[-1]       # a genuine interior value, not a cliff


def test_f_interaction_continuous_negative_r_beats_gate_to_zero_even_at_w_one():
    assert f_interaction_continuous(-0.9, 1.0) == 0.0


def test_f_interaction_re_anchored_at_r_int_perfect_default_used_by_score_ste():
    # RE-ANCHORED : score_ste passes r_int_frozen=R_INT_PERFECT (1.0), not
    # the historical R_INT_FROZEN (0.6694) -- an r BELOW 1.0 no longer saturates f_int
    # at 1.0 the way it did against the old (smaller) ceiling divisor.
    assert R_INT_PERFECT == 1.0
    f_at_old_ceiling = f_interaction_continuous(R_INT_FROZEN, 1.0, r_int_frozen=R_INT_PERFECT)
    assert f_at_old_ceiling < 1.0
    assert math.isclose(f_at_old_ceiling, R_INT_FROZEN, abs_tol=1e-9)
    f_at_perfect = f_interaction_continuous(1.0, 1.0, r_int_frozen=R_INT_PERFECT)
    assert math.isclose(f_at_perfect, 1.0, abs_tol=1e-9)


def test_score_ste_flat_null_core_zero_stays_zero_even_with_perfect_interaction():
    # 1[C_core>0] gate: a flat-null model (core_hardened==0) cannot be lifted by the
    # additive term even if it perfectly reproduces the interaction.
    s = score_ste(core_hardened=0.0, r_int=1.0, w=1.0)
    assert s == 0.0


def test_score_ste_genuine_boosts_above_core_alone():
    core = 0.60
    s_no_int = score_ste(core_hardened=core, r_int=0.0, w=0.0)
    s_genuine = score_ste(core_hardened=core, r_int=1.0, w=1.0)
    assert s_genuine > s_no_int
    assert math.isclose(s_no_int, (1.0 - LAMBDA_INTERACTION) * core, rel_tol=1e-9)
    assert math.isclose(
        s_genuine, (1.0 - LAMBDA_INTERACTION) * core + LAMBDA_INTERACTION * 1.0, rel_tol=1e-9)


def test_score_ste_borderline_stable_across_small_w_perturbation():
    core = 0.50
    s_a = score_ste(core_hardened=core, r_int=0.52, w=0.48)
    s_b = score_ste(core_hardened=core, r_int=0.52, w=0.52)
    assert abs(s_a - s_b) < 0.01   # small w change -> small score change (no cliff)


def test_score_ste_perfect_core_and_interaction_scores_exactly_one():
    # RE-ANCHORED : perfect C_core (1.0) AND perfect interaction (r_int=1.0,
    # w=1.0) -> S_ste EXACTLY 1.0 -- no ceiling divisor to push it above or leave it
    # short of 1 (contrast with the OLD /CEIL_combined form, which could exceed 1).
    s = score_ste(core_hardened=1.0, r_int=1.0, w=1.0)
    assert math.isclose(s, 1.0, abs_tol=1e-9)


def test_score_ste_core_only_tops_out_at_one_minus_lambda():
    # a perfect core with ZERO interaction credit tops out at (1-lambda)=0.678, not 1.0 --
    # the interaction's OWN share of the scale is only reachable by reproducing it too.
    s = score_ste(core_hardened=1.0, r_int=0.0, w=0.0)
    assert math.isclose(s, 1.0 - LAMBDA_INTERACTION, abs_tol=1e-9)
    assert math.isclose(1.0 - LAMBDA_INTERACTION, 0.678, abs_tol=1e-3)


def test_score_ste_nan_core_propagates_nan():
    assert math.isnan(score_ste(core_hardened=float("nan"), r_int=0.5, w=0.5))


def test_score_ste_bounded_zero_to_one_across_a_grid_of_inputs():
    rng = np.random.default_rng(0)
    for _ in range(300):
        core = rng.uniform(0.0, 1.0)
        r_int = rng.uniform(-1.0, 1.5)
        w = rng.uniform(0.0, 1.0)
        s = score_ste(core_hardened=core, r_int=r_int, w=w)
        assert 0.0 <= s <= 1.0 + 1e-9


def test_score_ste_is_zero_iff_core_is_zero():
    # S_ste == 0 whenever C_core == 0, REGARDLESS of r_int/w (the 1[C_core>0] gate).
    for r_int, w in ((0.0, 0.0), (1.0, 1.0), (0.7, 0.3)):
        assert score_ste(core_hardened=0.0, r_int=r_int, w=w) == 0.0
    # a nonzero (even tiny) core is NOT forced to zero.
    assert score_ste(core_hardened=1e-6, r_int=0.0, w=0.0) > 0.0


def test_inverted_stereotype_sign_diagnostic_report_only():
    # negative r_dyad (matches the human's negative anchor sign) -> True
    assert inverted_stereotype_sign_diagnostic(-0.3) is True
    # positive r_dyad (opposite sign to the human anchor) -> False
    assert inverted_stereotype_sign_diagnostic(0.2) is False
    # missing/non-finite -> None (not computable), never silently False
    assert inverted_stereotype_sign_diagnostic(None) is None
    assert inverted_stereotype_sign_diagnostic(float("nan")) is None
    # report-only: score_ste has no r_dyad parameter at all -- structurally cannot score it.
    import inspect
    assert "r_dyad" not in inspect.signature(score_ste).parameters


_RAW_AVAILABLE = (pathlib.Path(__file__).resolve().parents[3]
                  / "data" / "dorrough-glockner-2016-cooperation").exists()


@pytest.mark.skipif(not _RAW_AVAILABLE,
                    reason="raw Dorrough dataset not present; see the README")
def test_ceil_combined_hardened_reproduces_from_raw():
    """RE-DERIVE (not hand-copy) CEIL_combined_hardened from the raw xls, same discipline
    as CEIL_HH_HARDENED_GSENDER's own freeze. Full 20-seed x 200-split x B=1000 protocol
    (~40s) -- explicit scoring/tests run, NOT part of the fast pre-push hook.
    NOTE: CEIL_COMBINED_HARDENED is RETIRED from scoring ( re-anchor) -- this
    test is a historical derivation-pipeline reproducibility check only."""
    from scoring.ceilings_dorrough import compute_ceiling_combined_continuous
    r = compute_ceiling_combined_continuous(niter=200, seeds=range(20), B=1000)
    assert math.isclose(r["median_of_medians"], CEIL_COMBINED_HARDENED, abs_tol=0.01)
    lo, hi = r["seed_iqr"]
    assert 1.135 <= lo <= 1.145
    assert 1.150 <= hi <= 1.160
