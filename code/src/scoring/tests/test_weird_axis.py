"""
Tests for scoring.weird_axis -- ported from the validated
report-only scratchpad (`scratchpad/cfst.py` + `scratchpad/gradient.py`,
session 2026-07-24). See `methodology/metric-redesign/weird-axis.md`.

Three tiers:
1. Fig.2 sanity cases (Muthukrishna et al. 2020) -- pure math, no persona data.
2. Unit tests on `cfst_from_us`/`weird_axis_table` using
   synthetic Respondents (mock_data-style), including the available-case /
   thin-battery / degenerate-variance edge cases.
3. Real-data reproduction + external validation -- skip if the frozen persona
   corpus isn't present in this checkout (same pattern as
   `test_persona_redesign.py`'s `_HAVE_IVS` guard).
"""
from __future__ import annotations

import csv
import math
import os

import pytest

from scoring.weird_axis import (
    ALL_DISTANCE_ITEMS, BINARY_ITEMS, ORDINAL_ITEMS,
    fst_continuous, fst_binary, fst_paper_literal,
    cfst_from_us, weird_axis_table, CFstResult,
    load_frozen_weird_axis, FROZEN_AXIS_CSV,
)
from personas.respondent import Respondent

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
_FROZEN_PERSONAS = os.path.join(_REPO_ROOT, "data", "personas-frozen.jsonl")
# The committed reference artifact (this PR), NOT the researcher's original
# report-only scratchpad output -- see FROZEN_AXIS_CSV / the sibling
# `.provenance.json` in personas/data/.
_AXIS_CSV = FROZEN_AXIS_CSV
_HAVE_FROZEN_PERSONAS = os.path.isfile(_FROZEN_PERSONAS)


def test_load_frozen_weird_axis_reads_the_committed_reference_table():
    rows = load_frozen_weird_axis()
    assert len(rows) > 0
    games = {r["game"] for r in rows}
    assert games == {"herrmann", "parochialism", "stereotype_recall"}
    us_row = next(r for r in rows if r["game"] == "parochialism" and r["country"] == "United States")
    assert us_row["cfst_from_us"] == pytest.approx(0.0, abs=1e-9)
    assert us_row["published_american_scale_cfst"] is None   # US isn't self-scored in Table 1
    # empty CSV cells are surfaced as None, never fabricated
    egypt = next(r for r in rows if r["game"] == "parochialism" and r["country"] == "Egypt")
    assert egypt["published_american_scale_cfst"] == pytest.approx(0.234, abs=1e-9)


# --------------------------------------------------------------------------- #
# 1. Fig.2 sanity cases (Muthukrishna et al. 2020, pp.681-683)
# --------------------------------------------------------------------------- #
def test_fully_sorted_populations_give_fst_one():
    a = [0.0] * 50
    b = [1.0] * 50
    assert fst_continuous(a, b) == pytest.approx(1.0, abs=1e-9)
    assert fst_binary(a, b) == pytest.approx(1.0, abs=1e-9)


def test_identical_populations_give_fst_zero():
    c = [0.0] * 25 + [1.0] * 25
    d = [0.0] * 25 + [1.0] * 25
    assert fst_binary(c, d) == pytest.approx(0.0, abs=1e-9)
    assert fst_continuous(c, d) == pytest.approx(0.0, abs=1e-9)


def test_one_third_vs_two_thirds_gives_fst_point_one_one_one_one():
    e = [1.0, 0.0, 0.0]   # p = 1/3
    f = [1.0, 1.0, 0.0]   # p = 2/3
    val = fst_binary(e, f)
    assert val == pytest.approx(0.1111111, abs=1e-4)


def test_paper_literal_fully_sorted_is_a_constant_factor_of_two():
    a = [0.0] * 50
    b = [1.0] * 50
    # Wright form = 1.0 exactly (asserted above); paper-literal (s-1) form is
    # the documented constant-factor-of-2 alternative convention.
    assert fst_paper_literal(a, b, binary=True) == pytest.approx(2.0, abs=1e-9)


def test_fst_functions_return_none_for_degenerate_inputs():
    assert fst_continuous([1.0], [1.0, 2.0]) is None            # n<2 one side
    assert fst_binary([1.0], [1.0, 2.0]) is None
    assert fst_continuous([1.0, 1.0], [1.0, 1.0]) is None        # zero total variance
    assert fst_binary([1.0, 1.0], [1.0, 1.0]) is None            # pbar(1-pbar) == 0


# --------------------------------------------------------------------------- #
# Item battery: sanity on the codebook-derived classification
# --------------------------------------------------------------------------- #
def test_item_battery_matches_the_ported_scratchpad_counts():
    # cfst.py hardcoded BINARY_ITEMS (5) + ORDINAL_ITEMS (19) = 24 seedable
    # items; here they are derived from codebook.Item.kind instead of
    # re-hardcoded -- assert the counts still match the ported reference.
    assert len(ALL_DISTANCE_ITEMS) == 24
    assert len(BINARY_ITEMS) == 5
    assert len(ORDINAL_ITEMS) == 19
    assert set(BINARY_ITEMS) == {
        "generalized_trust", "child_obedience", "child_religious_faith",
        "child_independence", "child_imagination",
    }


# --------------------------------------------------------------------------- #
# 2. Unit tests with synthetic Respondents
# --------------------------------------------------------------------------- #
def _mk(nation, **items) -> Respondent:
    values = {k: v for k, v in items.items() if k not in {"importance_of_god", "national_pride",
              "just_abortion", "child_obedience", "child_religious_faith", "child_independence",
              "child_imagination", "happiness", "postmat_4", "petition_signing", "gender_jobs"}}
    iw_values = {k: v for k, v in items.items() if k not in values}
    return Respondent(society=nation, values={**values, **iw_values})


def _battery(shift: float) -> dict:
    """A full 24-item battery, shifted by `shift` on the ordinal items and
    biased on the binary items -- enough support/variance to clear the
    min_n/min_items floors and give a well-defined (non-degenerate) F_ST."""
    ordinal = {k: max(1, min(4, round(2 + shift))) for k in ORDINAL_ITEMS}
    # keep just_* on their 1-10 scale distinctly (still fine at round(2+shift))
    binary = {k: (1 if shift > 0 else 0) for k in BINARY_ITEMS}
    return {**ordinal, **binary}


def _roster(n, shift, nation) -> list[Respondent]:
    import random
    rng = random.Random(hash(nation) & 0xFFFF)
    out = []
    for i in range(n):
        b = _battery(shift)
        # small per-respondent jitter so within-group variance isn't exactly 0
        b = {k: (v + (1 if rng.random() < 0.2 else 0)) if k in ORDINAL_ITEMS else v
             for k, v in b.items()}
        out.append(_mk(nation, **b))
    return out


def test_cfst_from_us_scores_us_itself_as_zero():
    by_nation = {"United States": _roster(20, 0.0, "United States"),
                 "Country A": _roster(20, 2.0, "Country A")}
    result = cfst_from_us(by_nation, "United States")
    assert result["United States"].cfst == pytest.approx(0.0, abs=1e-9)
    assert result["Country A"].cfst > 0.0


def test_cfst_from_us_raises_if_us_reference_absent():
    by_nation = {"Country A": _roster(20, 1.0, "Country A")}
    with pytest.raises(KeyError):
        cfst_from_us(by_nation, "United States")


def test_cfst_from_us_reports_none_when_battery_too_thin():
    # Only 3 of the 24 items present -> below min_items=8, must surface None
    # rather than averaging over a tiny, unrepresentative subset.
    thin = [Respondent(society="Thin", values={**{"generalized_trust": 1, "just_taxes": 3}, **{"happiness": 2}}) for _ in range(20)]
    us = [Respondent(society="United States",
                     values={**{"generalized_trust": 2, "just_taxes": 5}, **{"happiness": 1}}) for _ in range(20)]
    result = cfst_from_us({"United States": us, "Thin": thin}, "United States")
    assert result["Thin"].cfst is None
    assert result["Thin"].n_items < 8


def test_cfst_from_us_reports_none_when_group_below_min_n():
    small = _roster(5, 2.0, "Small")   # below default min_n=10
    us = _roster(20, 0.0, "United States")
    result = cfst_from_us({"United States": us, "Small": small}, "United States")
    assert result["Small"].cfst is None
    assert result["Small"].n_personas == 5


def test_cfst_higher_for_more_different_nation():
    by_nation = {
        "United States": _roster(30, 0.0, "United States"),
        "Close": _roster(30, 0.3, "Close"),
        "Far": _roster(30, 3.0, "Far"),
    }
    result = cfst_from_us(by_nation, "United States")
    assert result["Far"].cfst > result["Close"].cfst > 0.0


def test_cfst_literal_and_wright_agree_in_rank_across_nations():
    # NOTE: the "constant factor of 2" in the module/paper docstrings is only
    # exact per-item, in the numerator (size-weighted var_between vs the
    # unweighted (s-1)-normalised var_g, equal for n1==n2); the denominator's
    # N-1 vs N correction means the AGGREGATE ratio is n-dependent, not
    # exactly 2 (it's 2*(2n-1)/(2n) for balanced n, -> 2 only as n->inf). The
    # write-up's actual claim (weird-axis.md) is RANK-identity (Spearman
    # 0.988 across countries) -- test that, not a literal factor-of-2 equality.
    by_nation = {"United States": _roster(30, 0.0, "United States"),
                 "Close": _roster(30, 0.3, "Close"),
                 "Far": _roster(30, 3.0, "Far")}
    result = cfst_from_us(by_nation, "United States")
    us, close, far = result["United States"], result["Close"], result["Far"]
    assert us.cfst_literal == pytest.approx(0.0, abs=1e-9)
    assert 0.0 < close.cfst_literal < far.cfst_literal
    assert 0.0 < close.cfst < far.cfst
    # same ordering under both conventions
    assert (close.cfst < far.cfst) == (close.cfst_literal < far.cfst_literal)


def test_weird_axis_table_sorted_ascending_by_cfst_with_none_last():
    fit_roster = {"United States": _roster(30, 0.0, "United States"),
                 "Close": _roster(30, 0.3, "Close"),
                 "Far": _roster(30, 3.0, "Far"),
                 "Thin": [Respondent(society="Thin", values={**{"generalized_trust": 1}, **{}}) for _ in range(20)]}
    pooled = [r for rs in fit_roster.values() for r in rs]
    rows = weird_axis_table(fit_roster, "United States")
    nations_in_order = [r.nation for r in rows]
    assert nations_in_order[0] == "United States"
    assert nations_in_order[-1] == "Thin"          # None-cfst nation sorts last
    close_idx = nations_in_order.index("Close")
    far_idx = nations_in_order.index("Far")
    assert close_idx < far_idx


# --------------------------------------------------------------------------- #
# 3. Real-data reproduction + external validation
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not _HAVE_FROZEN_PERSONAS,
                    reason="data/personas-frozen.jsonl not present in this checkout")
class TestRealDataReproduction:
    @classmethod
    def setup_class(cls):
        from personas.tests._frozen_personas_loader import load_frozen_personas_by_game
        cls.by_game = load_frozen_personas_by_game(_FROZEN_PERSONAS)
        cls.axis_rows = list(csv.DictReader(open(_AXIS_CSV)))
        cls.US_REF = {"herrmann": "Boston", "parochialism": "United States",
                      "stereotype_recall": "United States"}

    def _reproduced(self, game):
        nations = self.by_game[game]
        return cfst_from_us(nations, self.US_REF[game])

    @pytest.mark.slow
    @pytest.mark.parametrize("game", ["herrmann", "parochialism", "stereotype_recall"])
    def test_cfst_reproduces_frozen_csv_to_the_digit(self, game):
        reproduced = self._reproduced(game)
        rows = [r for r in self.axis_rows if r["game"] == game]
        assert rows, f"no frozen rows for {game!r} -- csv/game mismatch"
        for row in rows:
            nation = row["country"]
            assert nation in reproduced, f"{nation!r} ({game}) missing from reproduced axis"
            got = reproduced[nation]
            frozen_cfst = float(row["cfst_from_us"])
            frozen_lit = float(row["cfst_paper_literal_s1"])
            assert got.cfst == pytest.approx(frozen_cfst, abs=1e-9), (
                f"{game}/{nation}: cfst {got.cfst} != frozen {frozen_cfst}")
            assert got.cfst_literal == pytest.approx(frozen_lit, abs=1e-9), (
                f"{game}/{nation}: cfst_literal {got.cfst_literal} != frozen {frozen_lit}")
            assert got.n_items == int(row["n_items"])
            assert got.n_personas == int(row["n_personas"])

    @pytest.mark.slow
    def test_cfst_validates_against_published_american_scale_romano(self):
        """The write-up's certification roster: Romano (parochialism), clean
        WVS7/EVS, 24 items -- reproduced rho should be >= 0.7 against
        Muthukrishna et al. 2020 Table 1's American-scale CFst-from-US
        (values pulled from the frozen CSV's own published-scale column,
        transcribed by the researcher from a real retrieval this session --
        not re-fetched or re-transcribed here)."""
        from scipy.stats import spearmanr

        reproduced = self._reproduced("parochialism")
        ours, published = [], []
        for row in self.axis_rows:
            if row["game"] != "parochialism":
                continue
            pub = row["published_american_scale_cfst"]
            if not pub:
                continue
            nation = row["country"]
            got = reproduced[nation].cfst
            if got is None:
                continue
            ours.append(got)
            published.append(float(pub))
        assert len(ours) >= 20, f"too few matched nations for a meaningful Spearman (n={len(ours)})"
        rho = spearmanr(ours, published).statistic
        assert rho >= 0.7, (
            f"Romano CFst-from-US validation rho={rho:.3f} < 0.7 against "
            f"Muthukrishna 2020 Table 1 (n={len(ours)})")
