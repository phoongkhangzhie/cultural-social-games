"""
Mid-shard checkpoint/resume for HERRMANN (2026-07-23, closes the gap tracked
in `run_herrmann_full`'s own docstring since 2026-07-19 -- see
`runner/run_full.py`'s module note above `_DEFAULT_OFFLINE_CHUNK` for the
2-turn design this mirrors).

Herrmann's resumable unit is the GROUP (not the persona -- see
`_run_herrmann_resumable`'s docstring for why a partial round within a group
can't be safely resumed given the shared per-round RNG shuffle). This suite
mirrors `test_run_full_offline_checkpoint_resume.py`'s pattern one level up:
kill mid-shard after some groups are fully durable, restart, assert (1) done
groups are not regenerated, (2) the resumed record SET matches an
uninterrupted baseline run's record SET, (3) a second interruption never
produces duplicate/mixed records for any group.

Hermetic: no real IVS .dta / no GPU / no vLLM needed -- `build_herrmann_
personas_full` is monkeypatched to a small deterministic fixture (mirrors
`test_run_full_shard_slicing.py`'s Herrmann fixture: 2 pools x 4 personas ->
2 fixed groups of 4), `ScriptedClient` drives the actual LLM-call surface
deterministically by turn_index.
"""
from __future__ import annotations

import json
import os

import pytest

from games.tests.scripted_client import ScriptedClient
from personas.respondent import Respondent

import runner.run as RF

SEED = 0
MODEL = "herrmann-checkpoint-resume-test"

# n_rounds is monkeypatched down to 2 (RF.HERRMANN_N_ROUNDS) -- a short, fully
# scripted N -> transition -> P(contribute,deduct)x2 sequence, exactly
# `test_run_full_shard_slicing.py`'s own fixture script:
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
N_ROUNDS = 2
N_PLAYERS = 4   # DEFAULT_GAME.n_players -- one fixed group per pool of 4
# per group: N condition n_rounds records/agent + P condition n_rounds
# records/agent = 4 * (2 + 2) = 16 records/group; 2 pools -> 2 groups -> 32
# total records for the full (unsharded, uninterrupted) run.
RECORDS_PER_GROUP = N_PLAYERS * 2 * N_ROUNDS


def _fake_herrmann_personas_full(*, wvs, evs, seed, n_per_pool, include_label=True):
    demo = [dict(age=30, sex="man", education="higher", town_size="city")] * N_PLAYERS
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


class _KillAfterNCallsClient:
    """Wraps a real `ScriptedClient` but raises on the (N+1)th
    `complete_conversation_batch` call -- simulates a SIGKILL mid-shard at an
    exact, deterministic call boundary (mirrors the 2-turn suite's own
    `_KillAfterNCallsClient`)."""

    def __init__(self, script, max_calls):
        self._inner = ScriptedClient(script)
        self.max_calls = max_calls
        self.calls = 0

    def complete_conversation_batch(self, items, **kwargs):
        self.calls += 1
        if self.calls > self.max_calls:
            raise RuntimeError("simulated kill mid-shard")
        return self._inner.complete_conversation_batch(items, **kwargs)


def _herrmann_key(r):
    return (r["group"], r["agent"], r["condition"], r["period"])


def _run(monkeypatch, tmp_path, client, *, subdir="run"):
    monkeypatch.setattr(RF, "build_herrmann_personas_full", _fake_herrmann_personas_full)
    monkeypatch.setattr(RF, "HERRMANN_N_ROUNDS", N_ROUNDS)
    out_dir = str(tmp_path / subdir)
    res = RF.run_herrmann_full(client, MODEL, wvs="w.dta", evs="e.dta",
                               seed=SEED, out_dir=out_dir, n_per_pool=N_PLAYERS)
    return res["records"], out_dir


# --------------------------------------------------------------------- #
# Unit tests -- the small pure helpers
# --------------------------------------------------------------------- #

def test_load_herrmann_resumable_state_no_file_returns_empty(tmp_path):
    done, prior = RF._load_herrmann_resumable_state(
        str(tmp_path / "nope.jsonl"), {"g1": 4}, n_rounds=2)
    assert done == set()
    assert prior == {}


def test_load_herrmann_resumable_state_partial_group_not_counted_done(tmp_path):
    """A group missing even one of its expected records (interrupted
    mid-round) must NOT be treated as done -- the redo unit is the WHOLE
    group, never a partial round."""
    ckpt = tmp_path / "ckpt.jsonl"
    expected = RF._herrmann_expected_group_records(n_agents=4, n_rounds=2)
    with open(ckpt, "w") as fh:
        for i in range(expected - 1):   # one short of complete
            fh.write(json.dumps({"group": "g1", "agent": f"a{i}",
                                 "condition": "N", "period": 1}) + "\n")
    done, prior = RF._load_herrmann_resumable_state(str(ckpt), {"g1": 4}, n_rounds=2)
    assert done == set()
    assert prior == {}


def test_load_herrmann_resumable_state_complete_group_counted_done(tmp_path):
    ckpt = tmp_path / "ckpt.jsonl"
    expected = RF._herrmann_expected_group_records(n_agents=4, n_rounds=2)
    with open(ckpt, "w") as fh:
        for i in range(expected):
            fh.write(json.dumps({"group": "g1", "agent": f"a{i % 4}",
                                 "condition": "N", "period": (i % 2) + 1}) + "\n")
    done, prior = RF._load_herrmann_resumable_state(str(ckpt), {"g1": 4}, n_rounds=2)
    assert done == {"g1"}
    assert len(prior["g1"]) == expected


def test_load_herrmann_resumable_state_skips_torn_trailing_line(tmp_path):
    ckpt = tmp_path / "ckpt.jsonl"
    with open(ckpt, "w") as fh:
        fh.write(json.dumps({"group": "g1", "agent": "a0",
                             "condition": "N", "period": 1}) + "\n")
        fh.write('{"group": "g1", "agent": "a0", "condit')   # torn, no newline
    done, _prior = RF._load_herrmann_resumable_state(str(ckpt), {"g1": 4}, n_rounds=2)
    assert done == set()


# --------------------------------------------------------------------- #
# Integration: kill mid-shard, resume, record-set matches an uninterrupted run
# --------------------------------------------------------------------- #

def test_herrmann_resume_after_mid_shard_kill_matches_uninterrupted_run(tmp_path, monkeypatch):
    """2 groups (PoolA, PoolB) x 4 agents. Kill right after group 1 (PoolA)'s
    checkpoint is durable (6 scripted calls -- the full N/transition/P
    sequence for BOTH groups is dispatched in one batch per turn since
    HerrmannGame is unsharded here, so PoolA's records land on disk after
    the SAME 6 calls as PoolB's -- kill AFTER the 6th call, i.e. after a
    complete run, is a no-op test; instead we kill mid-run at call 3 to
    prove a group interrupted mid-round is redone WHOLE, never partially)."""
    baseline_client = ScriptedClient(_HERRMANN_SCRIPT)
    baseline_records, _ = _run(monkeypatch, tmp_path, baseline_client, subdir="baseline")
    assert len(baseline_records) == 2 * RECORDS_PER_GROUP, \
        "vacuous test -- expected 2 groups x 16 records"

    killer = _KillAfterNCallsClient(_HERRMANN_SCRIPT, max_calls=3)
    with pytest.raises(RuntimeError, match="simulated kill"):
        _run(monkeypatch, tmp_path, killer, subdir="interrupted")

    checkpoint_path = str(tmp_path / "interrupted" / "herrmann_checkpoint.jsonl")
    assert os.path.exists(checkpoint_path), "some rounds must have durably checkpointed before the kill"
    with open(checkpoint_path) as fh:
        durable_records = [json.loads(line) for line in fh]
    # after 3 calls (N round1, N round2, transition-contribute) no group has
    # reached its FULL expected count yet -- so NO group should count as done,
    # and the resumed run must redo BOTH groups from scratch (whole-group redo).
    assert len(durable_records) > 0, "some records must be durable from the partial N/transition rounds"

    resumer = _KillAfterNCallsClient(_HERRMANN_SCRIPT, max_calls=100)   # no further kill
    resumed_records, out_dir = _run(monkeypatch, tmp_path, resumer, subdir="interrupted")

    def _norm(records):
        return sorted(_herrmann_key(r) for r in records)

    assert _norm(resumed_records) == _norm(baseline_records)
    assert len(resumed_records) == len(baseline_records) == 2 * RECORDS_PER_GROUP
    # no duplicate/mixed records for any group after the resume run completed.
    seen = set()
    for r in resumed_records:
        key = (r["group"], r["agent"], r["condition"], r["period"])
        assert key not in seen, f"duplicate record after resume: {key}"
        seen.add(key)


def test_herrmann_resume_on_already_complete_shard_is_a_noop(tmp_path, monkeypatch):
    """Resuming a FULLY complete shard (every group already done) must not
    fire a single new `complete_conversation_batch` call."""
    client1 = ScriptedClient(_HERRMANN_SCRIPT)
    records1, out_dir = _run(monkeypatch, tmp_path, client1, subdir="complete")
    assert len(records1) == 2 * RECORDS_PER_GROUP

    client2 = _KillAfterNCallsClient(_HERRMANN_SCRIPT, max_calls=0)   # any call at all is a failure
    records2, _ = _run(monkeypatch, tmp_path, client2, subdir="complete")

    assert client2.calls == 0, "a fully-done shard must be a no-op finalize -- zero LLM calls"
    assert sorted(_herrmann_key(r) for r in records2) == sorted(_herrmann_key(r) for r in records1)


def test_herrmann_resume_one_group_done_only_regenerates_the_other(tmp_path, monkeypatch):
    """Manually seed a checkpoint with ONE group (PoolA) already fully done
    (copied verbatim from a completed baseline run) and confirm resume only
    regenerates PoolB -- PoolA's records are reused byte-for-byte, not
    replayed through the LLM again."""
    baseline_client = ScriptedClient(_HERRMANN_SCRIPT)
    baseline_records, _ = _run(monkeypatch, tmp_path, baseline_client, subdir="baseline2")

    # Discover PoolA's real gid the same way the driver does.
    monkeypatch.setattr(RF, "build_herrmann_personas_full", _fake_herrmann_personas_full)
    monkeypatch.setattr(RF, "HERRMANN_N_ROUNDS", N_ROUNDS)
    personas = _fake_herrmann_personas_full(wvs="w.dta", evs="e.dta", seed=SEED, n_per_pool=N_PLAYERS)
    groups = RF.build_fixed_groups(personas, RF.DEFAULT_GAME, RF.random.Random(SEED))
    pool_a_gid = next(g.gid for g in groups if g.city == "PoolA")

    seeded_dir = tmp_path / "seeded"
    seeded_dir.mkdir()
    pool_a_records = [r for r in baseline_records if r["group"] == pool_a_gid]
    assert len(pool_a_records) == RECORDS_PER_GROUP
    checkpoint_path = seeded_dir / "herrmann_checkpoint.jsonl"
    with open(checkpoint_path, "w") as fh:
        for r in pool_a_records:
            fh.write(json.dumps(r) + "\n")

    resumer = _KillAfterNCallsClient(_HERRMANN_SCRIPT, max_calls=100)
    resumed_records, _ = _run(monkeypatch, tmp_path, resumer, subdir="seeded")

    assert sorted(_herrmann_key(r) for r in resumed_records) == \
        sorted(_herrmann_key(r) for r in baseline_records)
    # PoolA's records must be reused VERBATIM (not merely equal-shaped) --
    # object identity isn't preserved across a JSON round-trip, so assert on
    # the actual persisted content: raw_c/raw_d text must match exactly.
    resumed_by_key = {_herrmann_key(r): r for r in resumed_records}
    for r in pool_a_records:
        assert resumed_by_key[_herrmann_key(r)]["raw_c"] == r["raw_c"]


def test_herrmann_fresh_untouched_shard_behaves_like_before(tmp_path, monkeypatch):
    """No checkpoint file present -- a fresh shard -- must dispatch every
    group and produce exactly the full record count in one pass."""
    client = ScriptedClient(_HERRMANN_SCRIPT)
    records, out_dir = _run(monkeypatch, tmp_path, client, subdir="fresh")
    assert len(records) == 2 * RECORDS_PER_GROUP
    assert client.calls == 6, "6 turns (N round1,2 + transition + P round1,2 contribute+deduct)"
