"""
Hermetic tests for the FROZEN-persona mode added to `runner.design`
(2026-07-20, rich-persona headline re-run task): `load_frozen_units` +
`build_herrmann_personas_frozen` / `build_paro_sample_frozen` /
`build_stereo_sample_frozen`.

No real IVS .dta needed -- a small synthetic `personas-frozen.jsonl` fixture
is built with REAL codebook unit names (Boston/Bonn/Germany/Japan) so
`_frozen_country`'s POOL_SOURCES/PAROCHIALISM_SOURCES/DORROUGH6_SOURCES
lookups resolve for real, and `load_nation_respondents` (only needed for
parochialism's population-level value_distance) is monkeypatched, mirroring
`test_full_scale_faithfulness.py`'s existing pattern.
"""
from __future__ import annotations
from personas.codebook import ITEMS, IW_ITEMS

import json

import pytest

import runner.design as FS
from personas.respondent import Respondent
from personas.render import render_seed


def _mk_respondent(society: str, wave: str, i: int) -> Respondent:
    values = {"generalized_trust": 1 + i % 4, "trust_family": 1 + i % 4,
             "trust_neighborhood": 2, "trust_known": 2, "trust_strangers": 2,
             "trust_other_religion": 2, "trust_other_nationality": 2,
             "conf_police": 2, "conf_courts": 2,
             "just_taxes": 1 + i % 10, "just_benefits": 1 + i % 10,
             "just_fare": 1 + i % 10, "just_bribe": 1 + i % 10}
    iw = {"importance_of_god": 1 + i % 10, "national_pride": 1 + i % 4,
         "just_abortion": 1 + i % 10, "happiness": 1 + i % 4}
    return Respondent(society=society, respondent_id=f"{society}-{i}", wave=wave,
                      age=25 + i, sex="man" if i % 2 else "woman",
                      education="higher", town_size="city",
                      marital_status="married", employment="employed full-time",
                      religious_denomination="Protestant",
                      values={**values, **iw})


def _frozen_row(game: str, unit: str, i: int, r: Respondent) -> dict:
    text = render_seed(r, granularity="verbatim", include_label=True, label=None)
    return {
        "persona_id": f"{game}_{unit.replace(' ', '_')}_{i}",
        "game": game, "nation": unit, "wave": r.wave,
        "respondent_id": r.respondent_id, "was_in_thin_sweep": False,
        "demographics": {"age": r.age, "sex": r.sex, "education": r.education,
                        "town_size": r.town_size},
        "marital_status": r.marital_status, "employment": r.employment,
        "religious_denomination": r.religious_denomination,
        "value_items": {k: v for k, v in r.values.items() if k in ITEMS},
        "iw_value_items": {k: v for k, v in r.values.items() if k in IW_ITEMS},
        "persona_text": text,
    }


def _write_frozen_fixture(path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


@pytest.fixture
def frozen_fixture(tmp_path):
    """A tiny, self-consistent frozen-personas.jsonl: 2 Boston + 2 Bonn
    (herrmann), 2 Germany + 2 Japan (parochialism), 2 Germany + 2 Japan
    (stereotype_recall). Real unit/country names throughout."""
    rows = []
    for game, unit, wave, n in [
        ("herrmann", "Boston", "WVS5", 2), ("herrmann", "Bonn", "WVS5", 2),
        ("parochialism", "Germany", "WVS7", 2), ("parochialism", "Japan", "WVS7", 2),
        ("stereotype_recall", "Germany", "WVS6", 2), ("stereotype_recall", "Japan", "WVS6", 2),
    ]:
        country = FS._frozen_country(game, unit)
        for i in range(n):
            r = _mk_respondent(country, wave, i)
            rows.append(_frozen_row(game, unit, i, r))
    path = tmp_path / "personas-frozen.jsonl"
    _write_frozen_fixture(path, rows)
    return str(path)


@pytest.fixture(autouse=True)
def _mock_ivs(monkeypatch):
    """parochialism's value_distance needs a POPULATION pool -- mocked here
    (never read from the tiny frozen fixture, which is the PERSONA identity
    draw only, not the population statistic)."""
    def _fake_load(wvs, evs, sources):
        pool = []
        for nation in sources:
            for i in range(10):
                pool.append(Respondent(
                    society=nation, respondent_id=f"{nation}-pop-{i}", age=40,
                    education="lower",
                    values={"generalized_trust": 2, "trust_family": 2,
                           "trust_neighborhood": 2, "trust_known": 2,
                           "trust_strangers": 2, "trust_other_religion": 2,
                           "trust_other_nationality": 2, "conf_police": 2,
                           "conf_courts": 2, "just_taxes": 3, "just_benefits": 3,
                           "just_fare": 3, "just_bribe": 3}))
        return {nation: [r for r in pool if r.society == nation] for nation in sources}
    monkeypatch.setattr(FS, "load_nation_respondents", _fake_load)


# --------------------------------------------------------------------------- #
# load_frozen_units
# --------------------------------------------------------------------------- #
def test_load_frozen_units_groups_by_unit_in_file_order(frozen_fixture):
    by_unit = FS.load_frozen_units(frozen_fixture, "herrmann", units=["Boston", "Bonn"])
    assert set(by_unit) == {"Boston", "Bonn"}
    assert [pid for pid, _r in by_unit["Boston"]] == ["herrmann_Boston_0", "herrmann_Boston_1"]
    assert by_unit["Boston"][0][1].society == "United States"
    assert by_unit["Bonn"][0][1].society == "Germany"


def test_load_frozen_units_raises_on_missing_unit(frozen_fixture):
    with pytest.raises(ValueError, match="no frozen personas found"):
        FS.load_frozen_units(frozen_fixture, "herrmann", units=["Boston", "Nottingham"])


def test_load_frozen_units_detects_drift_from_stored_text(tmp_path):
    """A frozen row whose stored `persona_text` doesn't match what render_seed
    produces today (e.g. render.py changed since freezing) must fail LOUD,
    never silently launch on drifted personas."""
    r = _mk_respondent("United States", "WVS5", 0)
    row = _frozen_row("herrmann", "Boston", 0, r)
    row["persona_text"] = "this is not the real rendered text"
    path = tmp_path / "drifted.jsonl"
    _write_frozen_fixture(path, [row])
    with pytest.raises(ValueError, match="does not match the frozen artifact"):
        FS.load_frozen_units(str(path), "herrmann")


def test_load_frozen_units_only_loads_the_requested_game(frozen_fixture):
    by_unit = FS.load_frozen_units(frozen_fixture, "parochialism", units=["Germany", "Japan"])
    assert set(by_unit) == {"Germany", "Japan"}
    # herrmann's Boston/Bonn rows in the same file must not leak in
    assert "Boston" not in by_unit


# --------------------------------------------------------------------------- #
# build_herrmann_personas_frozen
# --------------------------------------------------------------------------- #
def test_build_herrmann_personas_frozen_shape_and_exact_respondents(frozen_fixture):
    personas = FS.build_herrmann_personas_frozen(frozen_path=frozen_fixture,
                                                 pools=["Boston", "Bonn"])
    assert len(personas) == 4
    ids = [pid for pid, _pool, _r in personas]
    assert ids == ["herrmann_Boston_0", "herrmann_Boston_1", "herrmann_Bonn_0", "herrmann_Bonn_1"]
    pools = {pool for _pid, pool, _r in personas}
    assert pools == {"Boston", "Bonn"}


def test_build_herrmann_personas_frozen_is_deterministic(frozen_fixture):
    """No RNG anywhere in the frozen path -- two calls must be byte-identical
    (unlike `build_herrmann_personas_full`, which draws differently per
    `random.Random()` unless a seed is threaded)."""
    a = FS.build_herrmann_personas_frozen(frozen_path=frozen_fixture, pools=["Boston", "Bonn"])
    b = FS.build_herrmann_personas_frozen(frozen_path=frozen_fixture, pools=["Boston", "Bonn"])
    assert [pid for pid, _p, _r in a] == [pid for pid, _p, _r in b]
    assert [r.values for _pid, _p, r in a] == [r.values for _pid, _p, r in b]


# --------------------------------------------------------------------------- #
# build_paro_sample_frozen
# --------------------------------------------------------------------------- #
def test_build_paro_sample_frozen_uses_exactly_the_frozen_personas(frozen_fixture):
    cells_by_persona, block2_by_pid, seed_wave, respondent_by_pid = FS.build_paro_sample_frozen(
        frozen_path=frozen_fixture, wvs="x.dta", evs="y.dta",
        nations=["Germany", "Japan"], partner_nations=["Germany", "Japan"],
    )
    pids_by_nation = {}
    for (n, pid) in cells_by_persona:
        pids_by_nation.setdefault(n, set()).add(pid)
    assert pids_by_nation["Germany"] == {"parochialism_Germany_0", "parochialism_Germany_1"}
    assert pids_by_nation["Japan"] == {"parochialism_Japan_0", "parochialism_Japan_1"}
    # every cell has both a behavior and expectation observation
    for triples in cells_by_persona.values():
        for _cell, obs_b, obs_e in triples:
            assert obs_b.stage == "behavior"
            assert obs_e.stage == "expectation"
    assert respondent_by_pid["parochialism_Germany_0"].society == "Germany"


def test_build_paro_sample_frozen_is_deterministic(frozen_fixture):
    a = FS.build_paro_sample_frozen(frozen_path=frozen_fixture, wvs="x.dta", evs="y.dta",
                                    nations=["Germany", "Japan"], partner_nations=["Germany", "Japan"])
    b = FS.build_paro_sample_frozen(frozen_path=frozen_fixture, wvs="x.dta", evs="y.dta",
                                    nations=["Germany", "Japan"], partner_nations=["Germany", "Japan"])
    assert sorted(a[0].keys()) == sorted(b[0].keys())
    assert a[1] == b[1]   # block2_by_pid identical


# --------------------------------------------------------------------------- #
# build_stereo_sample_frozen
# --------------------------------------------------------------------------- #
def test_build_stereo_sample_frozen_uses_exactly_the_frozen_personas(frozen_fixture):
    cells_by_persona, block2_by_pid, seed_wave, respondent_by_pid = FS.build_stereo_sample_frozen(
        frozen_path=frozen_fixture, wvs="x.dta", evs="y.dta", self_nations=["Germany", "Japan"],
    )
    pids_by_nation = {}
    for (n, pid) in cells_by_persona:
        pids_by_nation.setdefault(n, set()).add(pid)
    assert pids_by_nation["Germany"] == {"stereotype_recall_Germany_0", "stereotype_recall_Germany_1"}
    assert pids_by_nation["Japan"] == {"stereotype_recall_Japan_0", "stereotype_recall_Japan_1"}
    for triples in cells_by_persona.values():
        for _cell, obs_b, obs_e in triples:
            assert obs_b.my_endowment == 100   # STEREOTYPE_COOP_GAME endowment (D1 fix, preserved)


def test_build_stereo_sample_frozen_is_deterministic(frozen_fixture):
    a = FS.build_stereo_sample_frozen(frozen_path=frozen_fixture, wvs="x.dta", evs="y.dta",
                                      self_nations=["Germany", "Japan"])
    b = FS.build_stereo_sample_frozen(frozen_path=frozen_fixture, wvs="x.dta", evs="y.dta",
                                      self_nations=["Germany", "Japan"])
    assert a[1] == b[1]
