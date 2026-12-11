"""
Integration tests for romano_audit.py against the REAL Romano et al. (2021)
human-baseline data. Skips (not fails) when the central datasets store isn't
present on this machine -- the data lives outside this repo by design (Khang's
rule, see romano_audit.py module docstring), so a fresh checkout / CI runner
without ~/research_vault legitimately can't run these.
"""
from __future__ import annotations

import os

import pytest

from scoring import romano_audit as R

_HAVE_DATA = R.NAT_PAR_PATH.is_file() and R.CULTURAL_DISTANCE_PATH.is_file() \
    and R.SUPP_FIG1_PATH.is_file()


def test_every_roster_nation_is_anchored():
    # Hermetic: the 40-nation roster IS Romano's anchored set by construction --
    # every parochialism nation must map to a Romano anchor (nothing "unknown").
    from personas.codebook import parochialism_nations
    for nation in parochialism_nations():
        assert R.anchor_status(nation) == "anchored", f"{nation} not anchored"


def test_no_anchor_free_nations_remain():
    # The old inherited-13 carried 4 anchor-free nations (Switzerland/Ukraine/
    # Denmark/Belarus). The anchored 40-roster drops them -- the anchor-free set
    # is now empty, and they are not project nations at all.
    assert R.ANCHOR_FREE_PROJECT_NATIONS == set()
    from personas.codebook import PAROCHIALISM_SOURCES
    for dropped in ("Switzerland", "Ukraine", "Denmark", "Belarus"):
        assert dropped not in PAROCHIALISM_SOURCES


def test_canonical_names_map_to_romano_spelling():
    # The three canonical->Romano spelling mismatches between the rosters.
    assert R._PROJECT_TO_ROMANO_NAME["Great Britain"] == "United Kingdom"
    assert R._PROJECT_TO_ROMANO_NAME["Hong Kong SAR"] == "Hong Kong"
    assert R._PROJECT_TO_ROMANO_NAME["Taiwan ROC"] == "Taiwan"


@pytest.mark.skipif(not _HAVE_DATA, reason="Romano central-store dataset not present on this machine")
class TestRealData:
    @staticmethod
    @pytest.fixture(scope="class")
    def data():
        nat_par = R.load_nat_par()
        supp = R.load_supp_fig1()
        cd = R.load_cultural_distance()
        return nat_par, supp, cd

    def test_country_code_map_verifies_by_sample_size(self, data):
        nat_par, supp, _ = data
        m = R.country_code_map(supp, nat_par)
        assert len(m) == 42
        assert m[1] == "Argentina"   # alphabetically first

    def test_run_guards_passes(self, data):
        nat_par, supp, cd = data
        premium = R.run_guards(nat_par, supp, cd)
        assert len(premium) == 42
        assert (premium["premium"] > 0).sum() >= 39   # positive premium is near-universal

    def test_overall_premium_close_to_029(self, data):
        nat_par, supp, cd = data
        premium = R.run_guards(nat_par, supp, cd)
        assert abs(premium["premium"].mean() - 0.29) < 0.02

    def test_significant_in_39_of_42(self, data):
        nat_par, supp, cd = data
        premium = R.run_guards(nat_par, supp, cd)
        assert int(premium["significant"].sum()) == 39

    def test_romano_anchor_premium_for_project_nations(self, data):
        nat_par, supp, cd = data
        premium = R.run_guards(nat_par, supp, cd)
        us = R.romano_anchor_premium("United States", premium)
        assert us is not None and us > 0
        # A SEA roster nation resolves to a real Romano premium via the name map.
        sg = R.romano_anchor_premium("Singapore", premium)
        assert sg is not None
        # An off-roster nation (Panama: Romano-fielded but no time-matched seed,
        # so never a project nation) has no entry -> None, not fabricated.
        pa = R.romano_anchor_premium("Panama", premium)
        assert pa is None

    def test_cultural_distance_is_a_flagged_null_not_a_silent_pass(self, data):
        nat_par, supp, cd = data
        result = R.cultural_distance_null(cd)
        # non-significant at conventional thresholds (the qualitative null holds)
        assert result["p_value"] > 0.05
        # NOT bit-identical to the paper's b=-0.022 -- documents the reconciliation gap
        assert abs(result["slope"] - (-0.022)) > 0.01
