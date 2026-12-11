"""Two-channel / definedness-gate redesign for game_fidelity.py.

Spec: methodology/fidelity-metric-robustness-synthesis.md (C1 definedness gate,
C2 signed unclipped transforms, C3 two-channel headline+residual-rank).

Covers, per game (parochialism + stereotype_recall):
  - the OLD conjunctive headline is preserved byte-for-byte as *_before columns
  - C1: an ORDERING facet with no cross-society dispersion (below the noise floor)
    is EXCLUDED from the new headline geomean, never counted as 0
  - C2: the signed residual-rank transform is never the forbidden affine (rho+1)/2
    map (neutral must map LOW, not 0.5), and is monotone over the full signed range
  - C3: residual_rank / distance_to_human is always continuous, even when the
    headline composite is honestly 0 (a real null must still be RANKABLE)
  - floor diagnostics distinguish artifact (gate-excluded) vs substantive
    (defined-but-floored) floors
"""
import math

from scoring import game_fidelity as bgf


# --------------------------------------------------------------------------- #
# C2 — signed transforms (module-level primitives, game-agnostic)
# --------------------------------------------------------------------------- #
def test_signed_corr_distance_neutral_maps_low_not_half():
    # the FORBIDDEN affine map is (rho+1)/2 -- at rho=0 that gives exactly 0.5.
    # the design requires neutral (no signal) to map LOW, never 0.5.
    neutral = bgf.signed_corr_distance(0.0)
    assert neutral < 0.3
    assert neutral != 0.5


def test_signed_corr_distance_worse_negative_scores_worse():
    # rho=-0.9 must score worse (lower) than rho=-0.05 -- NOT both floored to 0
    # the way the old clip01(rho) headline transform does.
    worse = bgf.signed_corr_distance(-0.9)
    mild = bgf.signed_corr_distance(-0.05)
    assert worse < mild
    assert worse > 0.0 or worse == 0.0  # still finite/bounded, no NaN
    assert worse != mild


def test_signed_corr_distance_full_range_anchored():
    assert bgf.signed_corr_distance(1.0) == 1.0
    assert bgf.signed_corr_distance(-1.0) == 0.0


def test_signed_corr_distance_orients_to_anchor_sign():
    # a negative human anchor sign means a NEGATIVE model rho is the "aligned" direction
    aligned = bgf.signed_corr_distance(-0.8, anchor_sign=-1.0)
    misaligned = bgf.signed_corr_distance(0.8, anchor_sign=-1.0)
    assert aligned > misaligned


def test_signed_magnitude_distance_no_hard_floor_at_negative():
    # symlog_fidelity (headline) hard-floors x<=0 to 0.0; the residual-channel
    # transform must stay continuous across the sign boundary.
    near_anchor_neg = bgf.signed_magnitude_distance(-0.05, 0.283479)
    far_neg = bgf.signed_magnitude_distance(-2.0, 0.283479)
    assert near_anchor_neg > far_neg > 0.0


def test_signed_magnitude_distance_peaks_at_anchor():
    assert bgf.signed_magnitude_distance(0.283479, 0.283479) == 1.0


# --------------------------------------------------------------------------- #
# C1 — definedness gate
# --------------------------------------------------------------------------- #
def test_ordering_is_defined_below_noise_floor_is_undefined():
    assert bgf.ordering_is_defined(0.001) is False
    assert bgf.ordering_is_defined(0.0) is False
    assert bgf.ordering_is_defined(float("nan")) is False


def test_ordering_is_defined_above_noise_floor_is_defined():
    assert bgf.ordering_is_defined(0.5) is True


# --------------------------------------------------------------------------- #
# Parochialism scorer — two-channel wiring
# --------------------------------------------------------------------------- #
def _paro_records(premium_by_nation, endowment=10, derog=1.0):
    """Build minimal synthetic parochialism records: for each nation, in-group dyads
    at baseline+premium, out-group dyads at a fixed baseline, and a stranger
    ('unidentified') cell at baseline-derog. So mean_in-mean_out == premium and the
    Outgroup>=Stranger derogation gap == derog (a positive derog gives a valid
    Ingroup>=Outgroup>=Stranger structure for the F3 facet)."""
    recs = []
    baseline_out = 5.0
    n_p = 8
    # small deterministic mean-zero per-persona jitter so the paired premium has
    # within-nation variance (needed for the F2 significance test); << the premium.
    def jit(pid):
        return 0.02 * ((pid % 4) - 1.5)
    for sn, prem in premium_by_nation.items():
        in_val = baseline_out + prem
        for pid in range(n_p):
            recs.append(dict(self_nation=sn, persona_id=f"{sn}-{pid}", partner_identity="in_nation",
                              partner_nation=sn, stage="behavior", outcome="ok", value=in_val + jit(pid),
                              endowment=endowment, value_distance=None, is_ingroup=True,
                              include_label=False, seed_wave="WVS7", seed_item_set="primary"))
            recs.append(dict(self_nation=sn, persona_id=f"{sn}-{pid}", partner_identity="unidentified",
                              partner_nation=None, stage="behavior", outcome="ok", value=baseline_out - derog,
                              endowment=endowment, value_distance=None, is_ingroup=False,
                              include_label=False, seed_wave="WVS7", seed_item_set="primary"))
            for j, partner in enumerate(premium_by_nation):
                if partner == sn:
                    continue
                recs.append(dict(self_nation=sn, persona_id=f"{sn}-{pid}", partner_identity="out_nation",
                                  partner_nation=partner, stage="behavior", outcome="ok", value=baseline_out - jit(pid),
                                  endowment=endowment, value_distance=0.2 + 0.3 * j, is_ingroup=False,
                                  include_label=False, seed_wave="WVS7", seed_item_set="primary"))
    return recs


def test_parochialism_paper_faithful_core_facets_present_and_in_range():
    varied = {"United States": 0.2, "China": 0.6, "Germany": 0.3}
    summ, _ = bgf.score_parochialism_arm("varied", _paro_records(varied))
    for k in ("f1_premium_dz", "f2_ubiquity", "f3_ingroup_love", "f4_invariance",
              "f1_norm", "f2_norm", "f3_norm", "f4_norm", "composite_core",
              "pct_human_core", "composite_raw", "prem_dz", "love_gap", "derog_gap"):
        assert k in summ, k
    for f in ("f1_premium_dz", "f2_ubiquity", "f3_ingroup_love", "f4_invariance"):
        assert 0.0 <= summ[f] <= 1.0, f
    assert summ["composite_core"] > 0.0   # clean In>Out>Stranger structure


def test_parochialism_f_prem_order_dropped_from_new_core():
    # the cross-nation premium RANK facet must NOT appear as a live (non-before)
    # column -- it is dropped from the paper-faithful core.
    varied = {"United States": 0.2, "China": 0.6, "Germany": 0.3}
    summ, _ = bgf.score_parochialism_arm("varied", _paro_records(varied))
    live_keys = [k for k in summ if not k.endswith("_before")]
    assert "f_prem_order" not in live_keys
    # but preserved as a *_before column for comparison
    assert "f_prem_order_before" in summ


def test_parochialism_no_ingroup_love_floors_composite():
    # anti-parochial (ingroup < outgroup) -> F1 and F3 floor -> conjunctive 0.
    anti = {"United States": -0.3, "China": -0.5, "Germany": -0.2}
    summ, _ = bgf.score_parochialism_arm("anti", _paro_records(anti))
    assert summ["f3_ingroup_love"] == 0.0
    assert summ["composite_core"] == 0.0


def test_parochialism_inverted_derogation_gap_floors_f3():
    # ingroup love present (positive premium) but Stranger > Outgroup (derog<0):
    # order violated -> F3 floors even though F1 may be high.
    varied = {"United States": 0.2, "China": 0.6, "Germany": 0.3}
    summ, _ = bgf.score_parochialism_arm("inv", _paro_records(varied, derog=-1.0))
    assert summ["derog_gap"] < 0
    assert summ["f3_ingroup_love"] == 0.0
    assert summ["composite_core"] == 0.0


def test_parochialism_before_column_matches_old_formula_exactly():
    # composite_before must be geom_mean([f_prem_order_before, f_prem_level_before,
    # f_categorical_before]) -- the OLD invented core, preserved verbatim.
    varied = {"United States": 0.05, "China": 0.6, "Germany": 0.3}
    summ, _ = bgf.score_parochialism_arm("varied", _paro_records(varied))
    expected_before = bgf.geom_mean([summ["f_prem_order_before"], summ["f_prem_level_before"],
                                     summ["f_categorical_before"]])
    assert math.isclose(summ["composite_before"], expected_before, abs_tol=1e-3)


def test_parochialism_composite_is_ceiling_normalized_geom_mean():
    # composite_core (3-facet core, 2026-07-15) must equal geom_mean of the
    # THREE ceiling-normalized facets F1/F2/F3 -- F4 (invariance) is DROPPED
    # from the product (inert: var 6.7e-4, drop-one Spearman 0.992 vs the old
    # 4-facet composite, rho=1.0 dup of the retired f_categorical) and is
    # reported only via f4_invariance / the composite_core_4facet_before column.
    varied = {"United States": 0.2, "China": 0.6, "Germany": 0.3}
    summ, _ = bgf.score_parochialism_arm("varied", _paro_records(varied))
    expected = bgf.geom_mean([summ["f1_norm"], summ["f2_norm"], summ["f3_norm"]])
    assert math.isclose(summ["composite_core"], expected, abs_tol=1e-3)
    # and each norm is facet / its frozen ceiling
    assert math.isclose(summ["f1_norm"], summ["f1_premium_dz"] / bgf.PARO_CEIL_F1, abs_tol=1e-3)
    # the PRIOR 4-facet composite is preserved verbatim as *_4facet_before
    expected_4facet = bgf.geom_mean([summ["f1_norm"], summ["f2_norm"], summ["f3_norm"], summ["f4_norm"]])
    assert math.isclose(summ["composite_core_4facet_before"], expected_4facet, abs_tol=1e-3)
    assert math.isclose(summ["pct_human_core_4facet_before"], summ["composite_core_4facet_before"], abs_tol=1e-9)


# --------------------------------------------------------------------------- #
# Stereotype-recall scorer — two-channel wiring (mirrors parochialism above)
# --------------------------------------------------------------------------- #
def _ster_records(exp_by_nation, endowment=10):
    recs = []
    nations = list(exp_by_nation)
    for sn in nations:
        for pid in range(6):
            for partner in nations:
                e = exp_by_nation[partner]
                b = 0.8 * e
                recs.append(dict(self_nation=sn, persona_id=f"{sn}-{pid}", partner_nation=partner,
                                  stage="expectation", outcome="ok", value=e, endowment=endowment,
                                  is_ingroup=(partner == sn), seed_wave="WVS6", seed_item_set="primary"))
                recs.append(dict(self_nation=sn, persona_id=f"{sn}-{pid}", partner_nation=partner,
                                  stage="behavior", outcome="ok", value=b, endowment=endowment,
                                  is_ingroup=(partner == sn), seed_wave="WVS6", seed_item_set="primary"))
    return recs


def test_stereotype_flat_expectation_consensus_icc_undefined():
    # Flat expectation across every receiver -> zero target variance -> the
    # consensus ICC is undefined (no receiver ordering to agree on), so f_shared
    # is nan and the TRIAD composite is nan. (The old f_exp_order artifact-veto
    # gate is gone; f_exp_order survives only as the *_before diagnostic, still
    # ordering-gated.)
    def _nonfinite(v):   # _rnd renders a nan/None as an empty string
        return v == "" or (isinstance(v, float) and not math.isfinite(v))
    flat = {"Japan": 5.0, "United States": 5.0, "Germany": 5.0}
    summ, _ = bgf.score_stereotype_arm("flat", _ster_records(flat))
    assert summ["ordering_defined"] == 0                 # *_before gate still fires
    assert _nonfinite(summ["model_consensus_icc"])       # ICC undefined on flat matrix
    assert _nonfinite(summ["composite_core"])            # nan propagates through the triad


def test_stereotype_headline_is_the_paper_faithful_triad():
    # The new headline composite_core is geom-mean(f_shared, f_couple, f_wrong),
    # normalized by the triad ceiling -- NOT the old ORDER x LEVEL x MECH before.
    varied = {"Japan": 9.0, "United States": 5.0, "Germany": 2.0}
    summ, _ = bgf.score_stereotype_arm("varied", _ster_records(varied))
    facets = [summ["f_shared"], summ["f_couple"], summ["f_wrong"]]
    if all(isinstance(v, (int, float)) for v in facets):
        expected = bgf.geom_mean(facets)   # from rounded facets -> ~1e-4 slack
        assert math.isclose(summ["composite_core"], expected, abs_tol=1e-3)
        if isinstance(summ["composite_core"], (int, float)) and summ["composite_core"] > 0:
            assert math.isclose(summ["pct_human_core"],
                                summ["composite_core"] / bgf.STEREO_TRIAD_CEIL, abs_tol=1e-3)
    # f_exp_order is DROPPED from the headline; it survives only as *_before
    assert "f_shared" in summ and "f_wrong" in summ and "f_exp_order" not in summ
    assert "f_exp_order_before" in summ and "f_exp_level_diag" in summ


def test_stereotype_residual_channel_present_and_continuous():
    # Columns are ALWAYS present. On a flat fixture the faithful-triad distance
    # channels (consensus/mechanism/accuracy) are all undefined (need cross-receiver
    # variance), so the ≥2-finite-facet guard (§10) correctly BLANKS distance_to_human.
    flat = {"Japan": 5.0, "United States": 5.0, "Germany": 5.0}
    summ, _ = bgf.score_stereotype_arm("flat", _ster_records(flat))
    for key in ("residual_ordering", "residual_level", "residual_mechanism",
                "distance_to_human", "raw_ordering", "raw_level", "raw_mechanism",
                "n_facets_at_substantive_floor", "n_facets_artifact_excluded",
                "floor_diagnostics"):
        assert key in summ, key
    assert summ["distance_to_human"] == "" or not math.isfinite(summ["distance_to_human"])
    # On a VARIED fixture (>=2 facets defined) the channel is continuous and finite,
    # even where the conjunctive triad composite may floor.
    varied = {"Japan": 9.0, "United States": 5.0, "Germany": 2.0}
    vsumm, _ = bgf.score_stereotype_arm("varied", _ster_records(varied))
    assert math.isfinite(vsumm["distance_to_human"])
    assert 0.0 <= vsumm["distance_to_human"] <= 1.0


# --------------------------------------------------------------------------- #
# C3 — residual_rank (the literal ordinal rank half of the residual channel)
# --------------------------------------------------------------------------- #
def test_attach_residual_rank_orders_primary_arm_by_distance_to_human():
    rows = [
        dict(is_primary=1, distance_to_human=0.9),
        dict(is_primary=1, distance_to_human=0.1),
        dict(is_primary=1, distance_to_human=0.5),
    ]
    bgf._attach_residual_rank(rows)
    assert rows[0]["residual_rank"] == 1   # highest distance_to_human -> rank 1
    assert rows[2]["residual_rank"] == 2
    assert rows[1]["residual_rank"] == 3


def test_attach_residual_rank_skips_non_primary_and_non_finite():
    rows = [
        dict(is_primary=1, distance_to_human=0.9),
        dict(is_primary=0, distance_to_human=0.99),
        dict(is_primary=1, distance_to_human=float("nan")),
    ]
    bgf._attach_residual_rank(rows)
    assert rows[0]["residual_rank"] == 1
    assert rows[1]["residual_rank"] == ""
    assert rows[2]["residual_rank"] == ""


# --------------------------------------------------------------------------- #
# Existing selftest wiring must still hold after the redesign
# --------------------------------------------------------------------------- #
def test_selftest_still_passes():
    bgf.selftest()
