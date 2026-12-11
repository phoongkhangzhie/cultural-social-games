"""
Integration tests for dorrough_audit.py against the REAL Dorrough & Glockner
(2016) human-baseline data. Skips when the central datasets store isn't present
(same rationale as test_romano_audit.py).
"""
from __future__ import annotations

import pytest

from scoring import dorrough_audit as D

_HAVE_DATA = D.EXPERIMENT1_PATH.is_file()


def test_project_name_mapping_covers_usa_spelling_mismatch():
    assert D._TO_PROJECT_NAME["Usa"] == "United States"


@pytest.mark.skipif(not _HAVE_DATA, reason="Dorrough central-store dataset not present on this machine")
class TestRealData:
    @staticmethod
    @pytest.fixture(scope="class")
    def df():
        return D.load()

    def test_six_nations_present(self, df):
        assert set(df["giveto"].unique()) == set(D.DORROUGH6_NATIONS)

    def test_run_guards_passes(self, df):
        table = D.run_guards(df)
        assert len(table) == 6

    def test_beta_close_to_078(self, df):
        beta = D.pooled_beta(df)
        assert abs(beta["beta"] - 0.78) < 0.05

    def test_japan_highest_expectation_israel_lowest(self, df):
        table = D.per_nation_table(df)
        assert table.iloc[0]["nation"] == "Japan"
        assert table.iloc[-1]["nation"] == "Israel"

    def test_japan_low_real_behavior_israel_high(self, df):
        table = D.per_nation_table(df).set_index("nation")
        assert table.loc["Japan", "B_human"] < table.loc["Israel", "B_human"]

    def test_expectation_accuracy_correlation_is_negative(self, df):
        acc = D.expectation_accuracy_correlation(df)
        assert acc["r"] < 0
        # NOT bit-identical to the paper's r=-0.41 dyad-level partial correlation --
        # documents the reconciliation gap (see module docstring).
        assert abs(acc["r"] - (-0.41)) > 0.01

    def test_dorrough_human_target_for_project_nations(self, df):
        table = D.per_nation_table(df)
        japan = D.dorrough_human_target("Japan", table)
        assert japan is not None
        assert japan["E_human"] > 0
        usa = D.dorrough_human_target("United States", table)   # spelling-mapped
        assert usa is not None

    def test_dorrough_human_target_unknown_nation_returns_none(self, df):
        table = D.per_nation_table(df)
        assert D.dorrough_human_target("Atlantis", table) is None
