"""
Application-level sharding (2026-07-18, supersedes the abandoned vLLM
`--data-parallel-size` fan-out -- see `runner/run_full.py`'s module
docstring): proves `run_cooperation_full`'s + `run_herrmann_full`'s OWN
shard-slicing logic is identity-preserving -- a disjoint, complete partition
of the FULLY-built persona/cell set (or, for Herrmann, group ids), never a
re-sample or re-build under a shard-local seed.

Hermetic: `build_paro_sample_full`/`build_herrmann_personas_full` are
monkeypatched to tiny deterministic fixtures (no real IVS .dta needed); a
`ScriptedClient`-style fake drives the actual LLM-call surface deterministically.
"""
from __future__ import annotations

import json

from games.coop_game import Observation
from games.tests.scripted_client import ScriptedClient
from personas.respondent import Respondent

import runner.run as RF

SEED = 0
MODEL = "shard-slice-test"

# ---------------------------------------------------------------------- #
# Parochialism/cooperation-game shard slicing (no shared RNG -- see
# `run_cooperation_full`'s own docstring on why a disjoint key slice of the
# FULLY-built `cells_by_persona` is sufficient for identity).
# ---------------------------------------------------------------------- #

_COOP_SCRIPT = {
    0: json.dumps({"action": {"transfer": 5}}),
    1: json.dumps({"action": {"expected_transfer": 5}}),
}


def _fake_paro_sample_full(*, wvs, evs, seed, n_per_nation, include_label=True):
    """4 personas across 2 self-nations, ONE cell each -- small but exercises
    the (self_nation, pid) key partition across >1 nation."""
    cells_by_persona = {}
    block2_by_pid = {}
    seed_wave_by_persona = {}
    respondent_by_pid = {}
    for nation in ("NationA", "NationB"):
        for i in range(2):
            pid = f"{nation}_{i}"
            block2_by_pid[pid] = f"You are from {nation}."
            seed_wave_by_persona[pid] = "TEST"
            respondent_by_pid[pid] = Respondent(society=nation, respondent_id=pid, age=30,
                                                education="higher", values={})
            obs_b = Observation(stage="behavior", partner_identity="in_nation", partner_label=nation)
            obs_e = Observation(stage="expectation", partner_identity="in_nation", partner_label=nation)
            cells_by_persona[(nation, pid)] = [("cell", obs_b, obs_e)]
    return cells_by_persona, block2_by_pid, seed_wave_by_persona, respondent_by_pid


def _run_cooperation(monkeypatch, tmp_path, *, shard_index=None, shard_count=None, subdir="run"):
    monkeypatch.setattr(RF, "build_paro_sample_full", _fake_paro_sample_full)
    # `_ctx["obs_b"]`/`["obs_e"]` are plain strings here (not real Observation
    # objects) -- `games.two_turn.build_block3`/`games.two_turn.parse_response`
    # are patched (module-local bound names -- `two_turn.py` does `from
    # games.coop_prompt import build_block3` at import time, so the NAME
    # bound in `games.two_turn`'s own namespace must be patched, not
    # `games.coop_prompt`'s) to bypass real prompt/parse logic entirely --
    # this test is ONLY about the shard PARTITION of `cells_by_persona`, not
    # prompt rendering or parsing (those are covered by the golden-master
    # suite, `games/tests/test_golden_parochialism.py`).
    import games.two_turn as two_turn
    monkeypatch.setattr(two_turn, "build_block3", lambda obs, cfg, game=None: f"render:{obs}")

    class _FakeParsed:
        outcome = "ok"
        value = 5
        action = {"transfer": 5}
        reasoning = "r"
        raw = ""

    monkeypatch.setattr(two_turn, "parse_response", lambda text, obs, cfg=None: _FakeParsed())

    out_dir = str(tmp_path / subdir)
    records, _convos, _elapsed = RF.run_cooperation_full(
        ScriptedClient(_COOP_SCRIPT), "parochialism", MODEL, wvs="w.dta", evs="e.dta",
        seed=SEED, n_per_nation=2, out_dir=out_dir,
        shard_index=shard_index, shard_count=shard_count)
    return records


def _coop_key(r):
    return (r["self_nation"], r["persona_id"], r["condition"])


def test_coop_shard_union_matches_unsharded(tmp_path, monkeypatch):
    full = _run_cooperation(monkeypatch, tmp_path, subdir="full")

    shard0 = _run_cooperation(monkeypatch, tmp_path, shard_index=0, shard_count=2, subdir="s0")
    shard1 = _run_cooperation(monkeypatch, tmp_path, shard_index=1, shard_count=2, subdir="s1")

    full_keys = {_coop_key(r) for r in full}
    shard0_keys = {_coop_key(r) for r in shard0}
    shard1_keys = {_coop_key(r) for r in shard1}

    assert shard0_keys | shard1_keys == full_keys
    assert shard0_keys & shard1_keys == set(), "shards must be strictly disjoint"
    assert len(full) == len(shard0) + len(shard1)


def test_coop_shard_of_one_matches_unsharded_exactly(tmp_path, monkeypatch):
    full = _run_cooperation(monkeypatch, tmp_path, subdir="full2")
    one_shard = _run_cooperation(monkeypatch, tmp_path, shard_index=0, shard_count=1, subdir="one")
    assert {_coop_key(r) for r in full} == {_coop_key(r) for r in one_shard}


# ---------------------------------------------------------------------- #
# Herrmann shard slicing (group-level; RNG-order preserved -- see
# `games/tests/test_herrmann_group_sharding.py` for the low-level RNG-identity
# proof this integration test builds on).
# ---------------------------------------------------------------------- #

# n_rounds is monkeypatched down to 2 (`RF.HERRMANN_N_ROUNDS`) for a short,
# fully-scripted N -> transition -> P(contribute,deduct)x2 sequence:
# turn_index 0,1 (N contribute x2), 2 (transition contribute == P round 1's
# pending contribute), 3 (P1 deduct), 4 (P2 contribute), 5 (P2 deduct).
_HERRMANN_SCRIPT = {
    0: json.dumps({"action": {"contribute": 10}}),
    1: json.dumps({"action": {"contribute": 12}}),
    2: json.dumps({"action": {"contribute": 15}}),
    3: json.dumps({"action": {"deduct": {}}}),
    4: json.dumps({"action": {"contribute": 8}}),
    5: json.dumps({"action": {"deduct": {}}}),
}


def _fake_herrmann_personas_full(*, wvs, evs, seed, n_per_pool, include_label=True):
    demo = [dict(age=30, sex="man", education="higher", town_size="city")] * 4
    vals = dict(generalized_trust=2, trust_family=3, trust_neighborhood=2,
               trust_known=3, trust_strangers=2, trust_other_religion=2,
               trust_other_nationality=2, conf_courts=3, conf_police=3,
               just_taxes=4, just_benefits=3, just_fare=5, just_bribe=1)
    out = []
    for pool in ("PoolA", "PoolB"):
        for i, d in enumerate(demo):
            out.append((f"{pool}_{i}", pool, Respondent(society=pool, respondent_id=f"{pool}_{i}",
                                                        wave="TEST", values=dict(vals), **d)))
    return out


def _run_herrmann(monkeypatch, tmp_path, *, shard_index=None, shard_count=None, subdir="run"):
    monkeypatch.setattr(RF, "build_herrmann_personas_full", _fake_herrmann_personas_full)
    monkeypatch.setattr(RF, "HERRMANN_N_ROUNDS", 2)
    out_dir = str(tmp_path / subdir)
    res = RF.run_herrmann_full(ScriptedClient(_HERRMANN_SCRIPT), MODEL, wvs="w.dta", evs="e.dta",
                               seed=SEED, out_dir=out_dir, n_per_pool=4,
                               shard_index=shard_index, shard_count=shard_count)
    return res["records"]


def _herrmann_key(r):
    return (r["group"], r["agent"], r["condition"], r["period"])


def test_herrmann_shard_union_matches_unsharded(tmp_path, monkeypatch):
    full = _run_herrmann(monkeypatch, tmp_path, subdir="hfull")
    shard0 = _run_herrmann(monkeypatch, tmp_path, shard_index=0, shard_count=2, subdir="hs0")
    shard1 = _run_herrmann(monkeypatch, tmp_path, shard_index=1, shard_count=2, subdir="hs1")

    full_keys = {_herrmann_key(r) for r in full}
    shard0_keys = {_herrmann_key(r) for r in shard0}
    shard1_keys = {_herrmann_key(r) for r in shard1}

    assert shard0_keys | shard1_keys == full_keys
    assert shard0_keys & shard1_keys == set()
    assert len(full) == len(shard0) + len(shard1)
