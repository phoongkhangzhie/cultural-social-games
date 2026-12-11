"""
Application-level GROUP-sharding identity proof (2026-07-18, supersedes the
abandoned vLLM `--data-parallel-size` fan-out path -- see `runner/run_full.py`'s
module docstring and Khang's design-pivot rationale: N independent SLURM jobs,
each a plain tp-only vLLM server processing a disjoint shard of a game's work,
merged afterward. Herrmann's shard unit is the GROUP -- a group's multi-round
trajectory can never be split, but different groups are otherwise independent
except for one thing: they share ONE `random.Random` instance for the
per-round DISPLAY-order shuffles (`games/herrmann.py`'s module docstring HAZARD
note). `HerrmannGame(..., dispatch_gids=...)` must reproduce the group's exact
UNSHARDED trajectory by consuming the shared RNG identically (every group,
every round) while only DISPATCHING (rendering/recording) a subset.

This suite proves, with a small hermetic 2-pool/2-group fixture and a
deterministic `ScriptedClient`:
  1. Sharding into 2 single-group shards + concatenating reproduces the SAME
     record SET as an unsharded run (byte-identical per record, order aside).
  2. Each shard's OWN group trajectory is untouched by which OTHER groups are
     (or aren't) dispatched alongside it in the same process.
  3. An unknown gid in `dispatch_gids` fails loud (ValueError), never silently
     drops or invents a shard.
"""
from __future__ import annotations
import json

from personas.respondent import Respondent

from ..engine import Runner
from ..herrmann import HerrmannGame
from .scripted_client import ScriptedClient

SEED = 0
N_ROUNDS = 3
MODEL = "shard-test-model"

_VALS = dict(generalized_trust=2, trust_family=3, trust_neighborhood=2,
            trust_known=3, trust_strangers=2, trust_other_religion=2,
            trust_other_nationality=2, conf_courts=3, conf_police=3,
            just_taxes=4, just_benefits=3, just_fare=5, just_bribe=1)

_DEMO = [
    dict(age=34, sex="man", education="higher", town_size="city"),
    dict(age=27, sex="woman", education="middle", town_size="town"),
    dict(age=45, sex="man", education="lower", town_size="rural"),
    dict(age=22, sex="woman", education="higher", town_size="city"),
]

# A script long enough to cover N_ROUNDS=3's full N -> transition -> P(c,d)x3
# sequence -- turn_index 0,1,2 (N contribute), 3 (transition contribute),
# 4 (P1 deduct), 5 (P2 contribute), 6 (P2 deduct), 7 (P3 contribute),
# 8 (P3 deduct). Every live convo at a call shares turn_index (scripted_client
# docstring), so one script covers every group uniformly.
_SCRIPT = {
    0: json.dumps({"action": {"contribute": 10}}),
    1: json.dumps({"action": {"contribute": 8}}),
    2: json.dumps({"action": {"contribute": 12}}),
    3: json.dumps({"action": {"contribute": 15}}),
    4: json.dumps({"action": {"deduct": {"Player A": 2}}}),
    5: json.dumps({"action": {"contribute": 5}}),
    6: json.dumps({"action": {"deduct": {}}}),
    7: json.dumps({"action": {"contribute": 20}}),
    8: json.dumps({"action": {"deduct": {"Player C": 1}}}),
}


def _pool_personas(pool: str, prefix: str) -> list[tuple[str, str, Respondent]]:
    return [
        (f"{prefix}{i}", pool, Respondent(society=pool, respondent_id=f"{prefix}{i}",
                                          wave="TEST", values=dict(_VALS), **d))
        for i, d in enumerate(_DEMO)
    ]


def _two_pool_personas() -> list[tuple[str, str, Respondent]]:
    """2 pools x 4 personas -> `build_fixed_groups` (n_players=4) chunks each
    pool into exactly ONE group -- 2 groups total, independent GIDs."""
    return _pool_personas("PoolA", "a") + _pool_personas("PoolB", "b")


def _run_full() -> tuple[list[dict], list]:
    game = HerrmannGame(_two_pool_personas(), n_rounds=N_ROUNDS, model=MODEL, seed=SEED)
    result = Runner(ScriptedClient(_SCRIPT)).run(game)
    return result.records, result.groups


def _run_shard(dispatch_gids: set) -> list[dict]:
    """A FRESH game instance + FRESH `random.Random(seed)` per shard -- exactly
    how a real per-shard SLURM job would construct it (each job is its own
    process; nothing is shared across shard jobs except the deterministic
    seed + the FULL persona set)."""
    game = HerrmannGame(_two_pool_personas(), n_rounds=N_ROUNDS, model=MODEL, seed=SEED,
                        dispatch_gids=dispatch_gids)
    result = Runner(ScriptedClient(_SCRIPT)).run(game)
    return result.records


def _record_key(r: dict) -> tuple:
    return (r["group"], r["agent"], r["condition"], r["period"])


def test_sharded_group_union_matches_unsharded_record_set():
    full_records, full_groups = _run_full()
    assert len(full_groups) == 2, "fixture must form exactly 2 groups (one per pool)"
    gid_a, gid_b = (g.gid for g in full_groups)

    shard_a_records = _run_shard({gid_a})
    shard_b_records = _run_shard({gid_b})

    # Disjoint: shard A only ever emits gid_a's records, shard B only gid_b's.
    assert {r["group"] for r in shard_a_records} == {gid_a}
    assert {r["group"] for r in shard_b_records} == {gid_b}

    # Complete + identity-preserving: the union, keyed the same way, is EXACTLY
    # the unsharded record set -- same records, same values, order aside.
    union_by_key = {_record_key(r): r for r in shard_a_records + shard_b_records}
    full_by_key = {_record_key(r): r for r in full_records}
    assert set(union_by_key) == set(full_by_key)
    assert len(union_by_key) == len(shard_a_records) + len(shard_b_records), (
        "no overlap between the two shards' record sets")
    for key, rec in full_by_key.items():
        assert union_by_key[key] == rec, (
            f"record {key} diverged between sharded and unsharded runs -- the "
            f"shared-RNG display-order shuffle desynced")


def test_dispatching_both_gids_in_one_process_matches_unsharded():
    """dispatch_gids={all gids} (the shard_count=1 case) must be byte-identical
    to dispatch_gids=None -- the default path is truly a special case of this
    one, not a separately-maintained branch."""
    full_records, full_groups = _run_full()
    all_gids = {g.gid for g in full_groups}
    shard_records = _run_shard(all_gids)
    assert {_record_key(r): r for r in shard_records} == {_record_key(r): r for r in full_records}


def test_unknown_dispatch_gid_fails_loud():
    game = HerrmannGame(_two_pool_personas(), n_rounds=N_ROUNDS, model=MODEL, seed=SEED,
                        dispatch_gids={"not-a-real-gid"})
    try:
        game.build_conversations()
        assert False, "expected ValueError for an unknown dispatch gid"
    except ValueError as exc:
        assert "not-a-real-gid" in str(exc)


def test_empty_dispatch_gids_terminates_with_zero_records():
    """2026-07-19 olmo-3.1-32b offline-hang investigation: a shard whose
    `dispatch_gids` slice is EMPTY (e.g. `shard_count` > the pool's actual
    group count, or an edge-case shard slice with nothing assigned to it)
    must build zero conversations and `Runner.run` must terminate immediately
    with an empty record set -- never hand a degenerate/empty live-set to the
    Runner and spin. `self.groups` (the shared-RNG shuffle loop target) stays
    the FULL pool either way -- only DISPATCH is empty."""
    game = HerrmannGame(_two_pool_personas(), n_rounds=N_ROUNDS, model=MODEL, seed=SEED,
                        dispatch_gids=set())
    convos = game.build_conversations()
    assert convos == {}, "an empty dispatch set must build zero conversations"

    result = Runner(ScriptedClient(_SCRIPT)).run(game)
    assert result.records == []
    assert len(game.groups) == 2, "group FORMATION is unaffected by an empty dispatch set"
    assert game.dispatch_groups == []


def test_dispatch_groups_reports_only_the_shard_subset():
    full_records, full_groups = _run_full()
    gid_a = full_groups[0].gid
    game = HerrmannGame(_two_pool_personas(), n_rounds=N_ROUNDS, model=MODEL, seed=SEED,
                        dispatch_gids={gid_a})
    Runner(ScriptedClient(_SCRIPT)).run(game)
    assert len(game.groups) == 2, "self.groups must stay the FULL pool, not just the shard"
    assert len(game.dispatch_groups) == 1
    assert game.dispatch_groups[0].gid == gid_a
