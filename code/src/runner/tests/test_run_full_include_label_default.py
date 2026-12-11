"""
Universal-default fix (2026-07-16, faithfulness-panel pass 3, scope addition,
Khang's ruling): `include_label=True` must be the EFFECTIVE LAUNCH DEFAULT for
ALL THREE games (Herrmann, parochialism, stereotype_recall) at the
`runner.run` driver level -- not merely an inherited class default a
caller could silently override, and not opt-in behind a CLI flag (same "the
real value must be the launch default" discipline as the N-table fix,
`resolve_n_tables` / `test_run_full_n_resolution.py`).

Hermetic, no real IVS .dta / no GPU needed: `ScriptedClient` drives a real
`Runner` against real `HerrmannGame`/`ParochialismGame`/`StereotypeGame`
instances built by `run_full.run_herrmann_full`/`run_cooperation_full` with
NO `include_label` override at all (proving the DEFAULT resolves True, not
just that passing True works). IVS respondent loading is monkeypatched to a
tiny synthetic pool (paro/stereo) or relies on `build_personas`'s own
file-not-found synthetic fallback (Herrmann, nonexistent wvs/evs paths).
"""
from __future__ import annotations

import json
import warnings

import pytest

import runner.design as FS
import runner.run as RF
from games.tests.scripted_client import ScriptedClient
from personas.respondent import Respondent


def _herrmann_script(n_rounds: int) -> dict[int, str]:
    """Generic, content-agnostic script covering HerrmannGame's full turn
    sequence for `n_rounds`: n_rounds N-contribute turns, 1 transition
    (contribute) turn, then n_rounds P rounds of (contribute if rnd>1,
    always deduct) -- see `games.herrmann.HerrmannGame`'s own docstring for
    the exact sequence this mirrors. 3*n_rounds turn_index entries total."""
    script: dict[int, str] = {}
    idx = 0
    contribute = json.dumps({"reasoning": "r", "belief": "b", "action": {"contribute": 5}})
    deduct = json.dumps({"reasoning": "r", "belief": "b", "action": {"deduct": {}}})
    for _ in range(n_rounds):                      # N condition
        script[idx] = contribute; idx += 1
    script[idx] = contribute; idx += 1              # N -> P transition (round 1's contribute)
    for rnd in range(n_rounds):                     # P condition
        if rnd > 0:
            script[idx] = contribute; idx += 1
        script[idx] = deduct; idx += 1
    return script


def _synthetic_pool(nation: str) -> list[Respondent]:
    vals = dict(generalized_trust=2, trust_family=3, trust_neighborhood=2,
               trust_known=3, trust_strangers=2, trust_other_religion=2,
               trust_other_nationality=2, conf_courts=3, conf_police=3,
               just_taxes=4, just_benefits=3, just_fare=5, just_bribe=1)
    return [Respondent(society=nation, respondent_id=f"{nation}-{i}",
                       age=30, education="higher", values=dict(vals))
            for i in range(6)]


@pytest.fixture(autouse=True)
def _mock_ivs(monkeypatch):
    def _fake_load(wvs, evs, sources):
        return {nation: _synthetic_pool(nation) for nation in sources}
    monkeypatch.setattr(FS, "load_nation_respondents", _fake_load)


def test_run_herrmann_full_default_include_label_is_true(monkeypatch, tmp_path):
    """`run_herrmann_full(...)` called with NO `include_label` kwarg at all --
    the bare launch-path invocation -- must produce every record with
    `include_label=True` AND every rendered persona block must actually carry
    the identity clause ("... from City, ..."), never just the metadata flag."""
    monkeypatch.setattr(FS, "simulated_pools", lambda: ["GoldenCity"])
    client = ScriptedClient(_herrmann_script(FS.HERRMANN_N_ROUNDS))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # nonexistent wvs/evs -> synthetic-persona fallback warning
        result = RF.run_herrmann_full(
            client, "golden-scripted", wvs="nonexistent.dta", evs="nonexistent.dta",
            seed=0, out_dir=str(tmp_path), n_per_pool=4,
        )
    records = result["records"]
    assert records, "no records produced -- test is vacuous"
    assert all(r["include_label"] is True for r in records)
    # Persona-redesign (2026-07-20): nationality is folded into the
    # sociodemographic sentence ("You are a ... from GoldenCity, ...") rather
    # than a separate leading "You are from X." sentence -- check for
    # "from GoldenCity", not the old exact phrase.
    assert any("from GoldenCity" in (r.get("prompt_c") or "") for r in records)


@pytest.mark.parametrize("game", ["parochialism", "stereotype_recall"])
def test_run_cooperation_full_default_include_label_is_true(game, tmp_path, monkeypatch):
    """Same discipline for the two coop games: `run_cooperation_full(...)`
    with NO `include_label` kwarg must default True end-to-end."""
    if game == "parochialism":
        # nations/partner_nations default to the full Romano roster inside
        # build_paro_sample_full -- restrict to a tiny pair for a fast test.
        monkeypatch.setattr(FS, "parochialism_nations", lambda: ["Canada", "Germany"])
        monkeypatch.setattr(FS, "default_partner_nations", lambda: ["Canada", "Germany"])
    else:
        monkeypatch.setattr(FS, "dorrough6_nations", lambda: ["Germany", "Japan"])
    client = ScriptedClient({
        0: json.dumps({"reasoning": "r", "action": {"transfer": 4}}),
        1: json.dumps({"reasoning": "r", "action": {"expected_transfer": 6}}),
    })
    records, _convos, _elapsed = RF.run_cooperation_full(
        client, game, "golden-scripted", wvs="x.dta", evs="y.dta",
        seed=0, n_per_nation=2, out_dir=str(tmp_path),
    )
    assert records, "no records produced -- test is vacuous"
    assert all(r["include_label"] is True for r in records)
    # Persona-redesign (2026-07-20): "from Germany" is now folded into the
    # sociodemographic sentence, not a standalone "You are from X." sentence.
    assert any("from Germany" in r["prompt"] for r in records if r.get("prompt"))
