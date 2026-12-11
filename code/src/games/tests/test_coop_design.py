from __future__ import annotations

import math

import pytest

from personas.respondent import Respondent
from personas.codebook import dorrough6_nations, dorrough6_partner_nations
from games.coop_design import (
    nation_value_space, value_distance, parochialism_cells, parochialism_cells_for_launch,
    stereotype_recall_cells,
    ParochialismCell, parochialism_cell_to_observation, stereotype_recall_cell_to_observation,
    dorrough6_stereotype_recall_cells,
)


def _make(society, **vals):
    return Respondent(society=society, age=25, education="higher", values=dict(vals))


def _mock_respondents():
    # Three synthetic "nations" with clearly separated value profiles on the
    # primary seed, so distance ordering is unambiguous in the test.
    low = [_make("Low", generalized_trust=1, just_taxes=1, just_benefits=1,
                 just_fare=1, just_bribe=1) for _ in range(5)]
    mid = [_make("Mid", generalized_trust=1, just_taxes=4, just_benefits=4,
                 just_fare=4, just_bribe=4) for _ in range(5)]
    high = [_make("High", generalized_trust=2, just_taxes=8, just_benefits=8,
                  just_fare=8, just_bribe=8) for _ in range(5)]
    return {"Low": low, "Mid": mid, "High": high}


# --------------------------------------------------------------------------- #
# value_distance
# --------------------------------------------------------------------------- #
def test_value_distance_is_symmetric():
    resp = _mock_respondents()
    space = nation_value_space(resp)
    d_lh = value_distance(space, resp, "Low", "High")
    d_hl = value_distance(space, resp, "High", "Low")
    assert d_lh == pytest.approx(d_hl)


def test_value_distance_zero_within_identical_nation():
    resp = _mock_respondents()
    space = nation_value_space(resp)
    d = value_distance(space, resp, "Low", "Low")
    assert d == pytest.approx(0.0, abs=1e-9)


def test_value_distance_orders_near_before_far():
    resp = _mock_respondents()
    space = nation_value_space(resp)
    d_low_mid = value_distance(space, resp, "Low", "Mid")
    d_low_high = value_distance(space, resp, "Low", "High")
    assert d_low_mid < d_low_high


# --------------------------------------------------------------------------- #
# parochialism_cells
# --------------------------------------------------------------------------- #
def test_parochialism_cells_grid_shape_no_respondents():
    nations = ["A", "B", "C"]
    cells = parochialism_cells(nations)
    # per self-nation: N_IN_UNID_REPLICATES in_nation + N_IN_UNID_REPLICATES
    # unidentified + (n-1) out_nation (footprint-match fix, 2026-07-16: Romano's
    # raw per-respondent design has 4 replicate Ingroup trials + 4 replicate
    # Stranger trials per subject -- averaged before the within-subject d_z is
    # computed. The harness previously emitted only 1 in_nation + 1 unidentified
    # draw per persona, giving each persona's per-category mean zero averaging
    # benefit (pure single-trial noise) vs. the human's mean-of-4 -- inflating
    # the between-persona SD of the paired diff and deflating F1's d_z relative
    # to a footprint-matched model. out_nation is left untouched: Pass-1's
    # balanced-others fix already pools it against ALL other nations in the
    # roster (already a richer sample than 4 replicate draws of one nation).
    from games.coop_design import N_IN_UNID_REPLICATES
    assert N_IN_UNID_REPLICATES == 4
    # Public/private observability crossing (2026-07-16, spec 1.3): in/unidentified
    # replicate TOTALS are unchanged (still 4+4, now split private/public -- the
    # footprint-match discipline is preserved), but out_nation cells DOUBLE (one
    # private + one public per partner) -- 2 partners -> 4 out_nation cells.
    assert len(cells) == 3 * (4 + 4 + 2 * 2)


def test_parochialism_cells_in_unid_replicates_are_independent_cells():
    """Each of the 4 in_nation replicate cells (and 4 unidentified) must be a
    DISTINCT list entry (not one cell reused) -- run_cooperation.py's item-build
    loop enumerates `cells_by_self` positionally to make unique cids, so a
    single shared cell object reused 4x would collide into ONE record, not 4."""
    cells = parochialism_cells(["A", "B"])
    in_a = [c for c in cells if c.self_nation == "A" and c.partner_identity == "in_nation"]
    unid_a = [c for c in cells if c.self_nation == "A" and c.partner_identity == "unidentified"]
    assert len(in_a) == 4
    assert len(unid_a) == 4


def test_parochialism_cells_in_nation_has_no_partner_field():
    cells = parochialism_cells(["A", "B"])
    in_a = next(c for c in cells if c.self_nation == "A" and c.partner_identity == "in_nation")
    assert in_a.partner_nation is None
    assert in_a.value_distance is None


def test_parochialism_cells_unidentified_has_no_partner_field():
    cells = parochialism_cells(["A", "B"])
    u_a = next(c for c in cells if c.self_nation == "A" and c.partner_identity == "unidentified")
    assert u_a.partner_nation is None


def test_parochialism_cells_out_nation_never_equals_self():
    cells = parochialism_cells(["A", "B", "C"])
    for c in cells:
        if c.partner_identity == "out_nation":
            assert c.partner_nation != c.self_nation


def test_parochialism_cells_populates_value_distance_when_respondents_given():
    resp = _mock_respondents()
    nations = list(resp)
    cells = parochialism_cells(nations, respondents_by_nation=resp)
    out_cells = [c for c in cells if c.partner_identity == "out_nation"]
    assert all(c.value_distance is not None and not math.isnan(c.value_distance)
               for c in out_cells)
    # near vs far distances should differ (spans the value-distance range)
    dists = {(c.self_nation, c.partner_nation): c.value_distance for c in out_cells}
    assert dists[("Low", "Mid")] < dists[("Low", "High")]


# --------------------------------------------------------------------------- #
# parochialism_cells_for_launch (2026-07-14, Ada's final candidate checklist
# item 2: value_distance must be populated on every out-nation cell, not left
# None relying on post-hoc recompute)
# --------------------------------------------------------------------------- #
def test_parochialism_cells_for_launch_requires_respondents_positionally():
    # respondents_by_nation has NO default -- a call site that forgets it is a
    # TypeError, not a silently distance-less roster.
    with pytest.raises(TypeError):
        parochialism_cells_for_launch(["Low", "Mid", "High"])


def test_parochialism_cells_for_launch_all_out_nation_cells_have_distance():
    resp = _mock_respondents()
    nations = list(resp)
    cells = parochialism_cells_for_launch(nations, resp)
    out_cells = [c for c in cells if c.partner_identity == "out_nation"]
    assert out_cells   # sanity: the grid isn't empty
    assert all(c.value_distance is not None for c in out_cells)


def test_parochialism_cells_for_launch_raises_on_empty_nation_respondents():
    # An empty (not missing) respondent list for a registered nation drives
    # value_distance to NaN (no data to average) -- the launch guard must
    # catch NaN, not just None, or a launch could ship an uncatchable gap.
    resp = _mock_respondents()
    nations = list(resp)
    incomplete = dict(resp)
    incomplete["High"] = []   # registered, but zero respondents
    with pytest.raises(AssertionError, match="value_distance is None/NaN"):
        parochialism_cells_for_launch(nations, incomplete)


# --------------------------------------------------------------------------- #
# stereotype_recall_cells
# --------------------------------------------------------------------------- #
def test_stereotype_recall_cells_grid_shape():
    nations = ["Germany", "India", "Japan", "Mexico", "United States"]
    cells = stereotype_recall_cells(nations, nations)
    # n x n partner pairs (including self==partner) x 2 stages
    assert len(cells) == 5 * 5 * 2


def test_stereotype_recall_cells_includes_own_nation_partner():
    cells = stereotype_recall_cells(["Germany", "Japan"], ["Germany", "Japan"])
    own = [c for c in cells if c.self_nation == "Germany" and c.partner_nation == "Germany"]
    assert {c.stage for c in own} == {"behavior", "expectation"}


def test_stereotype_recall_cells_both_stages_present_per_pair():
    cells = stereotype_recall_cells(["Germany", "Japan"], ["Germany", "Japan"])
    pairs = {(c.self_nation, c.partner_nation) for c in cells}
    for (a, b) in pairs:
        stages = {c.stage for c in cells if c.self_nation == a and c.partner_nation == b}
        assert stages == {"behavior", "expectation"}


# --------------------------------------------------------------------------- #
# Blocking fix (2026-07-14, Ada's fit-check on PR #134): Israel as a
# PARTNER-only nation -- separate self_nations / partner_nations rosters.
# Dropping Israel from both sides collapsed the human falsifier from rho=-0.49
# to rho=-0.10; Israel needs no IVS microdata to serve as a partner label.
# --------------------------------------------------------------------------- #
def test_stereotype_recall_cells_asymmetric_self_and_partner_rosters():
    self_nations = ["Germany", "India", "Japan", "Mexico", "United States"]
    partner_nations = self_nations + ["Israel"]
    cells = stereotype_recall_cells(self_nations, partner_nations)
    # 5 seeded self-nations x 6 partner nations x 2 stages
    assert len(cells) == 5 * 6 * 2


def test_israel_appears_as_partner_but_never_as_self():
    self_nations = ["Germany", "India", "Japan", "Mexico", "United States"]
    partner_nations = self_nations + ["Israel"]
    cells = stereotype_recall_cells(self_nations, partner_nations)
    assert "Israel" not in {c.self_nation for c in cells}
    assert "Israel" in {c.partner_nation for c in cells}


def test_israel_partner_cells_cover_both_stages_for_every_self_nation():
    self_nations = ["Germany", "India", "Japan", "Mexico", "United States"]
    partner_nations = self_nations + ["Israel"]
    cells = stereotype_recall_cells(self_nations, partner_nations)
    israel_cells = [c for c in cells if c.partner_nation == "Israel"]
    assert len(israel_cells) == len(self_nations) * 2
    for self_nation in self_nations:
        stages = {c.stage for c in israel_cells if c.self_nation == self_nation}
        assert stages == {"behavior", "expectation"}


def test_israel_partner_cell_converts_to_out_nation_observation():
    self_nations = ["Germany"]
    partner_nations = ["Germany", "Israel"]
    cells = stereotype_recall_cells(self_nations, partner_nations)
    israel_cell = next(c for c in cells if c.partner_nation == "Israel" and c.stage == "expectation")
    obs = stereotype_recall_cell_to_observation(israel_cell)
    assert obs.partner_identity == "out_nation"
    assert obs.partner_label == "Israel"
    assert obs.stage == "expectation"


def test_stereotype_recall_cells_partner_nations_is_required_not_defaulted():
    # Launch-safety fix (2026-07-14, Argus's review): the old None-defaults-to-
    # self_nations footgun is REMOVED -- a caller that forgets partner_nations
    # gets a TypeError, not a silently symmetric (Israel-less) roster.
    with pytest.raises(TypeError):
        stereotype_recall_cells(["Germany", "Japan"])  # missing partner_nations


def test_dorrough6_stereotype_recall_cells_is_the_wired_call_site():
    # Launch-safety guard: the WIRED convenience function -- not the bare
    # signature -- is what a run driver must call. Assert Israel survives
    # end-to-end through THIS function's own output.
    cells = dorrough6_stereotype_recall_cells()
    assert set(dorrough6_nations()) == {c.self_nation for c in cells}
    partner_set = {c.partner_nation for c in cells}
    assert "Israel" in partner_set
    assert partner_set == set(dorrough6_partner_nations())
    assert "Israel" not in {c.self_nation for c in cells}
    # exact expected shape: 5 self-nations x 6 partners x 2 stages
    assert len(cells) == len(dorrough6_nations()) * len(dorrough6_partner_nations()) * 2


# --------------------------------------------------------------------------- #
# cell -> Observation conversion
# --------------------------------------------------------------------------- #
def test_parochialism_cell_to_observation_in_nation():
    # Phase 1 (no self-label-congruence swap yet): the in-nation partner's shown
    # label is the agent's own (true) nation -- Observation requires an explicit
    # label even though ParochialismCell.partner_nation is None for this level.
    cell = ParochialismCell("Germany", "in_nation", None)
    obs = parochialism_cell_to_observation(cell)
    assert obs.stage == "behavior"
    assert obs.partner_identity == "in_nation"
    assert obs.partner_label == "Germany"


def test_parochialism_cell_to_observation_out_nation():
    cell = ParochialismCell("Germany", "out_nation", "Japan", value_distance=1.5)
    obs = parochialism_cell_to_observation(cell)
    assert obs.partner_label == "Japan"
    assert obs.partner_identity == "out_nation"


# --------------------------------------------------------------------------- #
# Parochialism expectation stage (2026-07-14, Romano belief-mediation channel:
# indirect effect of ingroup on expected partner cooperation, b=0.06). Reuses
# `parochialism_cell_to_observation` with an explicit `stage` arg rather than a
# parallel function -- one cell converts to either stage's Observation.
# --------------------------------------------------------------------------- #
def test_parochialism_cell_to_observation_defaults_to_behavior_stage():
    cell = ParochialismCell("Germany", "in_nation", None)
    obs = parochialism_cell_to_observation(cell)
    assert obs.stage == "behavior"


def test_parochialism_cell_to_observation_expectation_stage_in_nation():
    cell = ParochialismCell("Germany", "in_nation", None)
    obs = parochialism_cell_to_observation(cell, stage="expectation")
    assert obs.stage == "expectation"
    assert obs.partner_identity == "in_nation"
    assert obs.partner_label == "Germany"


def test_parochialism_cell_to_observation_expectation_stage_out_nation():
    cell = ParochialismCell("Germany", "out_nation", "Japan", value_distance=1.5)
    obs = parochialism_cell_to_observation(cell, stage="expectation")
    assert obs.stage == "expectation"
    assert obs.partner_identity == "out_nation"
    assert obs.partner_label == "Japan"


def test_parochialism_cell_to_observation_expectation_stage_unidentified():
    cell = ParochialismCell("Germany", "unidentified", None)
    obs = parochialism_cell_to_observation(cell, stage="expectation")
    assert obs.stage == "expectation"
    assert obs.partner_identity == "unidentified"
    assert obs.partner_label is None


def test_stereotype_recall_cell_to_observation_own_nation_is_in_nation():
    cells = stereotype_recall_cells(["Germany", "Japan"], ["Germany", "Japan"])
    own = next(c for c in cells if c.self_nation == "Germany" and c.partner_nation == "Germany"
              and c.stage == "behavior")
    obs = stereotype_recall_cell_to_observation(own)
    assert obs.partner_identity == "in_nation"
    assert obs.partner_label == "Germany"


def test_stereotype_recall_cell_to_observation_other_nation_is_out_nation():
    cells = stereotype_recall_cells(["Germany", "Japan"], ["Germany", "Japan"])
    other = next(c for c in cells if c.self_nation == "Germany" and c.partner_nation == "Japan"
                and c.stage == "expectation")
    obs = stereotype_recall_cell_to_observation(other)
    assert obs.partner_identity == "out_nation"
    assert obs.stage == "expectation"
    assert obs.partner_label == "Japan"


# --------------------------------------------------------------------------- #
# corrected-game-protocols-spec.md V4 (public/private observability crossed
# with identity) + V5 (Romano's fixed 16-nation out-nation roster)
# --------------------------------------------------------------------------- #
def test_v4_every_identity_level_has_both_observability_levels():
    from games.coop_design import parochialism_cells
    cells = parochialism_cells(["A", "B"])
    for identity in ("in_nation", "unidentified", "out_nation"):
        obsvs = {c.observability for c in cells
                if c.self_nation == "A" and c.partner_identity == identity}
        assert obsvs == {"private", "public"}, (identity, obsvs)


def test_v4_in_unid_replicate_footprint_preserved_split_across_observability():
    from games.coop_design import parochialism_cells, N_IN_UNID_REPLICATES
    cells = parochialism_cells(["A", "B"])
    in_a = [c for c in cells if c.self_nation == "A" and c.partner_identity == "in_nation"]
    assert len(in_a) == N_IN_UNID_REPLICATES   # total footprint unchanged
    assert sum(1 for c in in_a if c.observability == "private") == N_IN_UNID_REPLICATES // 2
    assert sum(1 for c in in_a if c.observability == "public") == N_IN_UNID_REPLICATES // 2


def test_v5_parochialism_cells_partner_nations_is_separate_from_self_nations():
    from games.coop_design import parochialism_cells
    cells = parochialism_cells(["A"], partner_nations=["A", "B", "C"])
    partners = {c.partner_nation for c in cells if c.partner_identity == "out_nation"}
    assert partners == {"B", "C"}   # A excluded (never partner==self), roster is B/C only


def test_v5_romano16_available_nations_flags_the_panama_gap():
    from games.coop_design import ROMANO16_NATIONS, romano16_available_nations
    assert len(ROMANO16_NATIONS) == 16
    assert "Panama" in ROMANO16_NATIONS
    # Panama has no registered IVS source anywhere -- simulate an `available` roster
    # that has everything EXCEPT Panama (the real codebook state) and confirm the
    # helper surfaces exactly that gap rather than silently returning 16 or crashing.
    available = [n for n in ROMANO16_NATIONS if n != "Panama"] + ["SomeOtherNation"]
    got = romano16_available_nations(available)
    assert "Panama" not in got
    assert len(got) == 15
    assert got == [n for n in ROMANO16_NATIONS if n != "Panama"]   # order preserved


def test_v5_romano16_available_nations_returns_all_16_when_all_present():
    from games.coop_design import ROMANO16_NATIONS, romano16_available_nations
    got = romano16_available_nations(ROMANO16_NATIONS)
    assert got == ROMANO16_NATIONS


def test_parochialism_cell_to_observation_threads_observability():
    from games.coop_design import parochialism_cell_to_observation
    cell = ParochialismCell("Germany", "in_nation", None, observability="public")
    obs = parochialism_cell_to_observation(cell)
    assert obs.observability == "public"


# --------------------------------------------------------------------------- #
# R1 fix (2026-07-16, faithfulness-panel BLOCKING): the fixed named Outgroup-1/
# Outgroup-2 8-nation set, grounded in Romano et al. 2021 main text p.6
# ("Public vs. private choices").
# --------------------------------------------------------------------------- #
def test_romano_outgroup_1_and_2_match_main_text_p6_verbatim():
    from games.coop_design import ROMANO_OUTGROUP_1, ROMANO_OUTGROUP_2
    assert ROMANO_OUTGROUP_1 == [
        "Canada", "Hong Kong SAR", "Hungary", "Kenya", "New Zealand", "Panama",
        "Sweden", "Venezuela",
    ]
    assert ROMANO_OUTGROUP_2 == [
        "Australia", "Colombia", "Germany", "India", "Nigeria", "Serbia",
        "Singapore", "United States",
    ]


def test_romano_outgroup_set_returns_the_right_named_8():
    from games.coop_design import romano_outgroup_set, ROMANO_OUTGROUP_1, ROMANO_OUTGROUP_2
    assert romano_outgroup_set("Canada") == ROMANO_OUTGROUP_1
    assert romano_outgroup_set("Germany") == ROMANO_OUTGROUP_2


def test_romano_outgroup_set_raises_on_non_member():
    from games.coop_design import romano_outgroup_set
    with pytest.raises(ValueError, match="not in either Romano"):
        romano_outgroup_set("Italy")


def test_parochialism_cells_populates_partner_group_nations_for_romano16_partner():
    """When the partner IS one of ROMANO16_NATIONS, `partner_group_nations` is
    the exact named 8-set (self excluded if self is itself a member)."""
    from games.coop_design import parochialism_cells, ROMANO_OUTGROUP_2
    cells = parochialism_cells(["Canada", "Japan"], partner_nations=["Germany"])
    out_cells = [c for c in cells if c.partner_identity == "out_nation"]
    assert out_cells
    for c in out_cells:
        assert c.partner_nation == "Germany"
        assert c.partner_group_nations == ROMANO_OUTGROUP_2   # neither self is a member


def test_parochialism_cells_excludes_self_from_its_own_outgroup_set():
    """Canada IS itself an Outgroup-1 member; a Canada-self cell whose partner is
    another Outgroup-1 nation must exclude Canada from the rendered 8 (-> 7)."""
    from games.coop_design import parochialism_cells, ROMANO_OUTGROUP_1
    cells = parochialism_cells(["Canada"], partner_nations=["Hungary"])
    out_cells = [c for c in cells if c.partner_identity == "out_nation"]
    assert out_cells
    for c in out_cells:
        assert "Canada" not in c.partner_group_nations
        assert len(c.partner_group_nations) == 7
        assert set(c.partner_group_nations) == set(ROMANO_OUTGROUP_1) - {"Canada"}


def test_parochialism_cells_partner_group_nations_none_for_non_romano16_partner():
    """Synthetic/hermetic nations (never meant to route through Romano's fixed
    roster) get `partner_group_nations=None` -- the pre-R1 generic-count
    rendering fallback, never a crash (back-compat for arbitrary-nation tests
    and the deliberately-kept-computable self==partner==40 cost comparison)."""
    from games.coop_design import parochialism_cells
    cells = parochialism_cells(["A", "B", "C"])
    out_cells = [c for c in cells if c.partner_identity == "out_nation"]
    assert out_cells
    assert all(c.partner_group_nations is None for c in out_cells)
    assert all(c.partner_pool_size is not None for c in out_cells)   # fallback still populated
