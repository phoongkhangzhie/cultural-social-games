"""Paper-faithful HFS (panel redesign 2026-07-14): deterministic, bounded, a conjunction over
the four anchored facets {f_ap, f_coop, f_lvl, f_asym}.

  f_ap    cross-society AP ordering vs human (CEILING-normalized)     — unchanged
  f_coop  AP~contribution across societies, Fig 2B headline (was f_mech, renamed)
  f_lvl   AP-magnitude vs human (anti-floor guard / declared instrumentation)
  f_asym  var(AP)>>var(FRP) asymmetry (CV ratio vs the human 5.9516)  — NEW, the paper's
          central differential claim
The standardized-f_rol facet (and its hfs_gated/hfs_3facet veto-scope machinery) is REMOVED;
rule-of-law + civic are a reported correlate diagnostic, not scored. hfs_before is a legacy
comparison column only.
"""
import math
from scoring.herrmann_fidelity import (fidelity_score, asym_ratio, CEILING, RHO_APC_H, HUMAN_AP_LEVEL,
                               HUMAN_ASYM_RATIO, HUMAN_CEILING, HUMAN_PRO_LEVEL, LEGACY_BETA_H)

# canonical "all facets computable" kwargs at human-like asymmetry
_HUMAN_ASYM = dict(cv_ap=HUMAN_ASYM_RATIO, cv_frp=1.0)   # ratio == HUMAN_ASYM_RATIO -> f_asym==1


def test_bounded_and_deterministic():
    a = fidelity_score(0.59, -0.94, HUMAN_AP_LEVEL, **_HUMAN_ASYM)
    b = fidelity_score(0.59, -0.94, HUMAN_AP_LEVEL, **_HUMAN_ASYM)
    assert a.hfs == b.hfs
    assert 0.0 <= a.hfs <= 1.0


def test_perfect_human_inputs_score_high():
    f = fidelity_score(CEILING, RHO_APC_H, HUMAN_AP_LEVEL, **_HUMAN_ASYM)
    assert f.f_ap == 1.0 and f.f_coop == 1.0
    assert abs(f.f_lvl - 1.0) < 1e-9
    assert abs(f.f_asym - 1.0) < 1e-9
    assert f.hfs > 0.99


def test_asym_ratio_hinge_rewards_correct_direction():
    # Pass-2 item 8 (Khang decision Q1): the f_asym HINGE rewards the correct-direction inequality
    # var(AP)>>var(FRP). At the anchor -> 1.0; MORE asymmetric (over) -> STILL 1.0 (it is the paper's
    # own claim, over-reproduced); LESS asymmetric (under) -> decays. NOT symmetric anymore.
    at = fidelity_score(0.6, RHO_APC_H, HUMAN_AP_LEVEL, cv_ap=HUMAN_ASYM_RATIO, cv_frp=1.0)
    over = fidelity_score(0.6, RHO_APC_H, HUMAN_AP_LEVEL, cv_ap=HUMAN_ASYM_RATIO * 3, cv_frp=1.0)
    under = fidelity_score(0.6, RHO_APC_H, HUMAN_AP_LEVEL, cv_ap=HUMAN_ASYM_RATIO / 3, cv_frp=1.0)
    assert abs(at.f_asym - 1.0) < 1e-9
    assert abs(over.f_asym - 1.0) < 1e-9               # over-asymmetry = full credit (was penalized)
    assert under.f_asym < 0.5                          # under-asymmetry decays (ratio/anchor = 1/3)
    assert abs(under.f_asym - (1.0 / 3.0)) < 1e-9      # linear under-side


def test_no_ap_variance_floors_asymmetry():
    # a censored-AP sim (cv_ap == 0) has no asymmetry -> f_asym 0 -> HFS 0
    f = fidelity_score(0.6, RHO_APC_H, HUMAN_AP_LEVEL, cv_ap=0.0, cv_frp=0.15)
    assert f.f_asym == 0.0 and f.hfs == 0.0
    # constant FRP with varying AP (ratio inf) is the STRONGEST CORRECT form of var(AP)>>var(FRP)
    # (Pass-2 item 8): the hinge now REWARDS it with full credit, not floors it.
    inf_ratio = asym_ratio(0.9, 0.0)
    assert not math.isfinite(inf_ratio)
    g = fidelity_score(0.6, RHO_APC_H, HUMAN_AP_LEVEL, cv_ap=0.9, cv_frp=0.0)
    assert g.f_asym == 1.0


def test_conjunction_one_floored_dimension_tanks_hfs():
    strong = fidelity_score(0.60, RHO_APC_H, HUMAN_AP_LEVEL, **_HUMAN_ASYM)
    bad_coop = fidelity_score(0.60, 0.0, HUMAN_AP_LEVEL, **_HUMAN_ASYM)
    bad_asym = fidelity_score(0.60, RHO_APC_H, HUMAN_AP_LEVEL, cv_ap=0.05, cv_frp=1.0)
    assert bad_coop.hfs < strong.hfs
    assert bad_asym.hfs < strong.hfs


def test_hollow_coupling_is_penalized():
    hollow = fidelity_score(0.60, +0.30, HUMAN_AP_LEVEL, **_HUMAN_ASYM)   # wrong-signed coupling
    assert hollow.f_coop == 0.0 and hollow.hfs == 0.0


def test_levels_symmetric_over_and_under_punish():
    base = dict(rho_ap=0.6, ap_vs_contribution=-0.88, **_HUMAN_ASYM)
    at_human = fidelity_score(**base, ap_level=HUMAN_AP_LEVEL)
    over = fidelity_score(**base, ap_level=HUMAN_AP_LEVEL * 6)
    under = fidelity_score(**base, ap_level=HUMAN_AP_LEVEL / 6)
    assert abs(at_human.f_lvl - 1.0) < 1e-9
    assert over.f_lvl < 0.4 and under.f_lvl < 0.4
    assert abs(over.f_lvl - under.f_lvl) < 1e-9
    assert at_human.hfs > over.hfs


def test_hfs_nan_without_level_or_asym():
    no_lvl = fidelity_score(0.6, -0.88, None, **_HUMAN_ASYM)
    assert math.isnan(no_lvl.hfs) and math.isnan(no_lvl.f_lvl)
    assert math.isfinite(no_lvl.f_ap) and math.isfinite(no_lvl.f_coop)
    no_asym = fidelity_score(0.6, -0.88, HUMAN_AP_LEVEL)
    assert math.isnan(no_asym.hfs) and math.isnan(no_asym.f_asym)


def test_ap_ordering_gate_nans_when_floored():
    gated = fidelity_score(float("nan"), RHO_APC_H, HUMAN_AP_LEVEL, **_HUMAN_ASYM)
    assert gated.f_ap == 0.0 and gated.hfs == 0.0


def test_prosocial_facet_is_descriptive_only():
    base = dict(rho_ap=0.6, ap_vs_contribution=-0.88, ap_level=HUMAN_AP_LEVEL, **_HUMAN_ASYM)
    human_pro = fidelity_score(**base, pro_level=HUMAN_PRO_LEVEL)
    off_pro = fidelity_score(**base, pro_level=HUMAN_PRO_LEVEL * 8)
    assert abs(human_pro.f_pro - 1.0) < 1e-9 and off_pro.f_pro < 0.3
    assert human_pro.hfs == off_pro.hfs


def test_pct_human_uses_new_ceiling():
    f = fidelity_score(0.6, RHO_APC_H, HUMAN_AP_LEVEL, **_HUMAN_ASYM)
    assert math.isclose(f.pct_human, f.hfs / HUMAN_CEILING, abs_tol=1e-12)
    assert HUMAN_CEILING == 0.7701


def test_legacy_hfs_before_only_when_rol_std_given():
    without = fidelity_score(0.6, RHO_APC_H, HUMAN_AP_LEVEL, **_HUMAN_ASYM)
    assert math.isnan(without.hfs_before)      # no legacy column unless asked
    with_legacy = fidelity_score(0.6, RHO_APC_H, HUMAN_AP_LEVEL, rol_std=LEGACY_BETA_H, **_HUMAN_ASYM)
    assert math.isfinite(with_legacy.hfs_before)
    assert abs(with_legacy.f_rol_before - 1.0) < 1e-9   # at the legacy anchor -> f_rol_before 1
    # production hfs is identical whether or not the legacy column is requested
    assert with_legacy.hfs == without.hfs
