"""
Hermetic (no real IVS .dta needed) tests for the faithfulness-panel fixes to
`runner.design`'s builders -- S3 (representative sampling, not
student-like, for parochialism/stereotype_recall) and D1 (Dorrough endowment
logged correctly). `load_nation_respondents` is monkeypatched to a synthetic
respondent pool spanning BOTH the student-like stratum and the wider national
population, so the two predicates are actually distinguishable.
"""
from __future__ import annotations

import pytest

import runner.design as FS
from personas.respondent import Respondent


def _synthetic_pool(nation: str) -> list[Respondent]:
    """20 respondents per nation: 4 student-like (age<=30, higher ed), 16 NOT
    (older and/or non-higher-ed) -- so `predicate=national` draws from the
    FULL 20, while `predicate=student_like` would be capped at 4."""
    vals = dict(generalized_trust=2, trust_family=3, trust_neighborhood=2,
               trust_known=3, trust_strangers=2, trust_other_religion=2,
               trust_other_nationality=2, conf_courts=3, conf_police=3,
               just_taxes=4, just_benefits=3, just_fare=5, just_bribe=1)
    out = []
    for i in range(4):
        out.append(Respondent(society=nation, respondent_id=f"{nation}-stu-{i}",
                              age=24, education="higher", values=dict(vals)))
    for i in range(16):
        out.append(Respondent(society=nation, respondent_id=f"{nation}-nat-{i}",
                              age=45, education="lower", values=dict(vals)))
    return out


@pytest.fixture(autouse=True)
def _mock_ivs(monkeypatch):
    def _fake_load(wvs, evs, sources):
        return {nation: _synthetic_pool(nation) for nation in sources}
    monkeypatch.setattr(FS, "load_nation_respondents", _fake_load)


# --------------------------------------------------------------------------- #
# S3: representative (national) sampling, not student_like, for both coop games
# --------------------------------------------------------------------------- #
def test_build_paro_sample_full_draws_more_than_the_student_like_cell_allows():
    """The student-like cell has only 4/20 eligible per nation -- if the builder
    still used `student_like`, requesting 10/nation would trigger the small-cell
    under-draw warning path (n_available=4 < n_target=10). With S3's `national`
    predicate, all 20 are eligible, so a request for 10 draws cleanly with NO
    oversampling/under-draw needed."""
    cells_by_persona, block2_by_pid, seed_wave, respondent_by_pid = FS.build_paro_sample_full(
        wvs="x.dta", evs="y.dta", seed=0,
        nations=["Canada", "Germany"], partner_nations=["Canada", "Germany"],
        n_per_nation=10,
    )
    # 10 personas drawn per nation (national pool has 20 available >= 10) --
    # the student-like-only pool (4) could never reach this without oversampling.
    n_canada = sum(1 for (n, _pid) in cells_by_persona if n == "Canada")
    n_germany = sum(1 for (n, _pid) in cells_by_persona if n == "Germany")
    assert n_canada == 10
    assert n_germany == 10
    # confirm at least one drawn persona is from the NON-student-like age/ed band
    # (id suffix "-nat-") -- proves the national pool, not just the 4 students,
    # was actually sampled from.
    drawn_pids = {pid for (_n, pid) in cells_by_persona}
    assert any("nat" in respondent_by_pid[pid].respondent_id for pid in drawn_pids)


def test_build_stereo_sample_full_draws_more_than_the_student_like_cell_allows():
    cells_by_persona, block2_by_pid, seed_wave, respondent_by_pid = FS.build_stereo_sample_full(
        wvs="x.dta", evs="y.dta", seed=0,
        self_nations=["Germany", "Japan"], n_per_nation=10,
    )
    n_germany = sum(1 for (n, _pid) in cells_by_persona if n == "Germany")
    assert n_germany == 10
    drawn_pids = {pid for (_n, pid) in cells_by_persona}
    assert any("nat" in respondent_by_pid[pid].respondent_id for pid in drawn_pids)


# --------------------------------------------------------------------------- #
# D1: Dorrough & Glockner's 0-100-step-10 endowment must be logged correctly
# --------------------------------------------------------------------------- #
def test_build_stereo_sample_full_observations_carry_the_real_100_endowment():
    """D1 fix (2026-07-16, faithfulness-panel BLOCKING): every stereotype_recall
    Observation built by the launch path must have `my_endowment == 100`
    (STEREOTYPE_COOP_GAME), never the Romano/parochialism default of 10."""
    from games.coop_game import STEREOTYPE_COOP_GAME
    cells_by_persona, *_ = FS.build_stereo_sample_full(
        wvs="x.dta", evs="y.dta", seed=0, self_nations=["Germany"], n_per_nation=2,
    )
    any_triple = False
    for triples in cells_by_persona.values():
        for _cell, obs_b, obs_e in triples:
            any_triple = True
            assert obs_b.my_endowment == STEREOTYPE_COOP_GAME.endowment == 100
            assert obs_e.my_endowment == STEREOTYPE_COOP_GAME.endowment == 100
    assert any_triple, "no triples built -- test is vacuous"
