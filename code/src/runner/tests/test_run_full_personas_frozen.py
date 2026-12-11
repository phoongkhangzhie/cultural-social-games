"""
End-to-end wiring tests for `--personas-frozen`/`CSB_PERSONAS_FROZEN`
(2026-07-20, rich-persona headline re-run task): the run harness must
actually build its personas from the frozen artifact when set, and must be
completely byte-identical to the pre-existing RNG-sample default when unset.

Hermetic: drives real `Runner` + `HerrmannGame`/`ParochialismGame` instances
(via `ScriptedClient`) against a tiny, self-consistent frozen-personas.jsonl
fixture built with REAL codebook units (Boston/Germany) -- no GPU, no real
IVS .dta needed.
"""
from __future__ import annotations
from personas.codebook import ITEMS, IW_ITEMS

import inspect
import json

import pytest

import runner.design as FS
import runner.run as RF
from games.tests.scripted_client import ScriptedClient
from personas.respondent import Respondent
from personas.render import render_seed


def _mk_respondent(society: str, wave: str, i: int) -> Respondent:
    values = {"generalized_trust": 1 + i % 4, "trust_family": 1, "trust_neighborhood": 2,
             "trust_known": 2, "trust_strangers": 2, "trust_other_religion": 2,
             "trust_other_nationality": 2, "conf_police": 2, "conf_courts": 2,
             "just_taxes": 3, "just_benefits": 3, "just_fare": 3, "just_bribe": 3}
    iw = {"importance_of_god": 5, "national_pride": 2, "just_abortion": 4, "happiness": 2}
    return Respondent(society=society, respondent_id=f"{society}-{i}", wave=wave,
                      age=25 + i, sex="man" if i % 2 else "woman", education="higher",
                      town_size="city", marital_status="married",
                      employment="employed full-time", religious_denomination="Protestant",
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


def _write_frozen(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


@pytest.fixture
def frozen_path(tmp_path):
    """4 Boston personas (herrmann, forms exactly 1 group of 4) + 3 Germany
    personas (parochialism)."""
    rows = []
    for i in range(4):
        rows.append(_frozen_row("herrmann", "Boston", i, _mk_respondent("United States", "WVS5", i)))
    for i in range(3):
        rows.append(_frozen_row("parochialism", "Germany", i, _mk_respondent("Germany", "WVS7", i)))
    path = tmp_path / "personas-frozen.jsonl"
    _write_frozen(path, rows)
    return str(path)


def _herrmann_script(n_rounds: int) -> dict[int, str]:
    script: dict[int, str] = {}
    idx = 0
    contribute = json.dumps({"reasoning": "r", "belief": "b", "action": {"contribute": 5}})
    deduct = json.dumps({"reasoning": "r", "belief": "b", "action": {"deduct": {}}})
    for _ in range(n_rounds):
        script[idx] = contribute; idx += 1
    script[idx] = contribute; idx += 1
    for rnd in range(n_rounds):
        if rnd > 0:
            script[idx] = contribute; idx += 1
        script[idx] = deduct; idx += 1
    return script


@pytest.fixture(autouse=True)
def _mock_ivs(monkeypatch):
    """parochialism's population-level value_distance still needs an IVS
    pool load -- mocked, never read from the frozen fixture itself."""
    def _fake_load(wvs, evs, sources):
        pool = []
        for nation in sources:
            for i in range(5):
                pool.append(Respondent(
                    society=nation, respondent_id=f"{nation}-pop-{i}", age=40, education="lower",
                    values={"generalized_trust": 2, "trust_family": 2, "trust_neighborhood": 2,
                           "trust_known": 2, "trust_strangers": 2, "trust_other_religion": 2,
                           "trust_other_nationality": 2, "conf_police": 2, "conf_courts": 2,
                           "just_taxes": 3, "just_benefits": 3, "just_fare": 3, "just_bribe": 3}))
        return {nation: [r for r in pool if r.society == nation] for nation in sources}
    monkeypatch.setattr(FS, "load_nation_respondents", _fake_load)


# --------------------------------------------------------------------------- #
# CLI default
# --------------------------------------------------------------------------- #
def test_cli_personas_frozen_flag_is_registered():
    src = inspect.getsource(RF.main)
    assert '"--personas-frozen"' in src


def test_default_personas_frozen_is_none_when_env_unset(monkeypatch):
    monkeypatch.delenv("CSB_PERSONAS_FROZEN", raising=False)
    assert RF._default_personas_frozen() is None


def test_default_personas_frozen_reads_env_var(monkeypatch):
    monkeypatch.setenv("CSB_PERSONAS_FROZEN", "/some/frozen.jsonl")
    assert RF._default_personas_frozen() == "/some/frozen.jsonl"


def test_default_personas_frozen_empty_env_var_is_none(monkeypatch):
    monkeypatch.setenv("CSB_PERSONAS_FROZEN", "")
    assert RF._default_personas_frozen() is None


# --------------------------------------------------------------------------- #
# run_herrmann_full: frozen mode uses EXACTLY the frozen respondents
# --------------------------------------------------------------------------- #
def test_run_herrmann_full_frozen_mode_uses_exact_frozen_personas(frozen_path, tmp_path):
    monkeypatch_pools = ["Boston"]
    import unittest.mock as mock
    with mock.patch.object(FS, "simulated_pools", lambda: monkeypatch_pools):
        client = ScriptedClient(_herrmann_script(FS.HERRMANN_N_ROUNDS))
        result = RF.run_herrmann_full(
            client, "golden-scripted", wvs="nonexistent.dta", evs="nonexistent.dta",
            seed=0, out_dir=str(tmp_path), n_per_pool=999,   # deliberately WRONG -- must be ignored
            personas_frozen=frozen_path,
        )
    records = result["records"]
    assert records, "no records produced -- test is vacuous"
    # exactly the 4 frozen persona_ids show up (n_per_pool=999 ignored) --
    # read back via the seed manifest, which joins by persona_id.
    manifest_path = tmp_path / "herrmann_seed_manifest.jsonl"
    seen_ids = {json.loads(line)["persona_id"] for line in manifest_path.read_text().splitlines()}
    assert seen_ids == {"herrmann_Boston_0", "herrmann_Boston_1", "herrmann_Boston_2", "herrmann_Boston_3"}


def test_run_herrmann_full_frozen_mode_is_deterministic(frozen_path, tmp_path):
    import unittest.mock as mock
    with mock.patch.object(FS, "simulated_pools", lambda: ["Boston"]):
        client_a = ScriptedClient(_herrmann_script(FS.HERRMANN_N_ROUNDS))
        result_a = RF.run_herrmann_full(
            client_a, "golden-scripted", wvs="x.dta", evs="y.dta", seed=0,
            out_dir=str(tmp_path / "a"), personas_frozen=frozen_path)
        client_b = ScriptedClient(_herrmann_script(FS.HERRMANN_N_ROUNDS))
        result_b = RF.run_herrmann_full(
            client_b, "golden-scripted", wvs="x.dta", evs="y.dta", seed=0,
            out_dir=str(tmp_path / "b"), personas_frozen=frozen_path)
    prompts_a = sorted(r.get("prompt_c") or "" for r in result_a["records"])
    prompts_b = sorted(r.get("prompt_c") or "" for r in result_b["records"])
    assert prompts_a == prompts_b


# --------------------------------------------------------------------------- #
# run_cooperation_full (parochialism): frozen mode uses EXACTLY the frozen personas
# --------------------------------------------------------------------------- #
def test_run_cooperation_full_frozen_mode_uses_exact_frozen_personas(frozen_path, tmp_path):
    import unittest.mock as mock
    with mock.patch.object(FS, "parochialism_nations", lambda: ["Germany"]), \
         mock.patch.object(FS, "default_partner_nations", lambda: ["Germany"]):
        client = ScriptedClient({
            0: json.dumps({"reasoning": "r", "action": {"transfer": 4}}),
            1: json.dumps({"reasoning": "r", "action": {"expected_transfer": 6}}),
        })
        records, _convos, _elapsed = RF.run_cooperation_full(
            client, "parochialism", "golden-scripted", wvs="x.dta", evs="y.dta",
            seed=0, n_per_nation=999,   # deliberately WRONG -- must be ignored
            out_dir=str(tmp_path), personas_frozen=frozen_path,
        )
    assert records, "no records produced -- test is vacuous"
    manifest_path = tmp_path / "parochialism_seed_manifest.jsonl"
    seen_ids = {json.loads(line)["persona_id"] for line in manifest_path.read_text().splitlines()}
    # exactly the 3 frozen Germany persona_ids (n_per_nation=999 ignored)
    assert seen_ids == {"parochialism_Germany_0", "parochialism_Germany_1", "parochialism_Germany_2"}


# --------------------------------------------------------------------------- #
# Default path (no --personas-frozen) is UNCHANGED -- covered by the existing
# suite (test_run_full_include_label_default.py, test_herrmann_persona_
# reproducibility.py etc, which call run_herrmann_full/run_cooperation_full
# with no `personas_frozen` kwarg at all and pass unmodified); this test just
# double-checks the parameter truly defaults to None (never silently wired on).
# --------------------------------------------------------------------------- #
def test_run_herrmann_full_personas_frozen_defaults_to_none():
    sig = inspect.signature(RF.run_herrmann_full)
    assert sig.parameters["personas_frozen"].default is None


def test_run_cooperation_full_personas_frozen_defaults_to_none():
    sig = inspect.signature(RF.run_cooperation_full)
    assert sig.parameters["personas_frozen"].default is None


def test_run_one_seed_personas_frozen_defaults_to_none():
    sig = inspect.signature(RF.run_one_seed)
    assert sig.parameters["personas_frozen"].default is None
