"""
Mid-shard checkpoint/resume for the 2-turn coop games (2026-07-19,
offline-backend stop/resume task) -- see `runner/run_full.py`'s module
note directly above `_DEFAULT_OFFLINE_CHUNK` for the full design rationale.

Hermetic: no real IVS .dta / no GPU / no vLLM needed. `build_paro_sample_full`
is monkeypatched to a small deterministic fixture (6 personas across 3
nations, 1 cell each -- matches `test_run_full_shard_slicing.py`'s pattern),
`games.two_turn.build_block3`/`parse_response` are patched to bypass real
prompt rendering/parsing (this suite is about the CHUNK/RESUME machinery,
not prompt content -- that's the golden-master suite's job).
"""
from __future__ import annotations

import json
import os

import pytest

from games.coop_game import Observation
from games.tests.scripted_client import ScriptedClient
from personas.respondent import Respondent

import runner.run as RF

SEED = 0
MODEL = "checkpoint-resume-test"

_COOP_SCRIPT = {
    0: json.dumps({"action": {"transfer": 5}}),
    1: json.dumps({"action": {"expected_transfer": 5}}),
}

N_NATIONS = 3
N_PER_NATION = 2   # -> 6 personas total, 1 cell each -> 6 conversations, 12 records


def _fake_paro_sample_full(*, wvs, evs, seed, n_per_nation, include_label=True):
    cells_by_persona = {}
    block2_by_pid = {}
    seed_wave_by_persona = {}
    respondent_by_pid = {}
    for ni in range(N_NATIONS):
        nation = f"Nation{ni}"
        for i in range(N_PER_NATION):
            pid = f"{nation}_{i}"
            block2_by_pid[pid] = f"You are from {nation}."
            seed_wave_by_persona[pid] = "TEST"
            respondent_by_pid[pid] = Respondent(society=nation, respondent_id=pid, age=30,
                                                education="higher", values={})
            obs_b = Observation(stage="behavior", partner_identity="in_nation", partner_label=nation)
            obs_e = Observation(stage="expectation", partner_identity="in_nation", partner_label=nation)
            cells_by_persona[(nation, pid)] = [("cell", obs_b, obs_e)]
    return cells_by_persona, block2_by_pid, seed_wave_by_persona, respondent_by_pid


class _FakeParsed:
    outcome = "ok"
    value = 5
    action = {"transfer": 5}
    reasoning = "r"
    raw = ""


class _KillAfterNCallsClient:
    """Wraps a real `ScriptedClient` but raises on the (N+1)th
    `complete_conversation_batch` call -- simulates a SIGKILL mid-shard
    (e.g. moving a job off an A100 onto a freed Hopper GPU) at an exact,
    deterministic call boundary."""

    def __init__(self, script, max_calls):
        self._inner = ScriptedClient(script)
        self.max_calls = max_calls
        self.calls = 0

    def complete_conversation_batch(self, items, **kwargs):
        self.calls += 1
        if self.calls > self.max_calls:
            raise RuntimeError("simulated kill mid-shard")
        return self._inner.complete_conversation_batch(items, **kwargs)


@pytest.fixture(autouse=True)
def _patch_prompt_and_parse(monkeypatch):
    import games.two_turn as two_turn
    monkeypatch.setattr(two_turn, "build_block3", lambda obs, cfg, game=None: f"render:{obs}")
    monkeypatch.setattr(two_turn, "parse_response", lambda text, obs, cfg=None: _FakeParsed())


def _coop_key(r):
    return (r["self_nation"], r["persona_id"], r["stage"])


def _run(monkeypatch, tmp_path, client, *, chunk_env=None, subdir="run"):
    monkeypatch.setattr(RF, "build_paro_sample_full", _fake_paro_sample_full)
    if chunk_env is not None:
        monkeypatch.setenv("CSB_OFFLINE_CHUNK", str(chunk_env))
    else:
        monkeypatch.delenv("CSB_OFFLINE_CHUNK", raising=False)
    out_dir = str(tmp_path / subdir)
    records, _convos, _elapsed = RF.run_cooperation_full(
        client, "parochialism", MODEL, wvs="w.dta", evs="e.dta",
        seed=SEED, n_per_nation=N_PER_NATION, out_dir=out_dir)
    return records, out_dir


# --------------------------------------------------------------------- #
# Unit tests -- the small pure helpers
# --------------------------------------------------------------------- #

def test_chunk_persona_items_never_splits_a_persona():
    items = [(("A", "p1"), ["x", "y", "z"]), (("A", "p2"), ["x"]), (("B", "p3"), ["x", "y"])]
    chunks = RF._chunk_persona_items(items, chunk_size=2)
    # p1 has 3 conversations on its own -- exceeds chunk_size=2 but must never split.
    for chunk in chunks:
        seen_keys = {k for k, _ in chunk}
        assert len(seen_keys) == len(chunk), "a persona key must appear in exactly one chunk"
    # union recovers every item, in order, no duplication.
    flat = [item for chunk in chunks for item in chunk]
    assert flat == items


def test_chunk_persona_items_default_chunk_size_one_chunk_for_small_input():
    items = [(("A", "p1"), ["x"]), (("A", "p2"), ["x"])]
    chunks = RF._chunk_persona_items(items, chunk_size=1000)
    assert len(chunks) == 1
    assert chunks[0] == items


def test_resolve_offline_chunk_size_default(monkeypatch):
    monkeypatch.delenv("CSB_OFFLINE_CHUNK", raising=False)
    assert RF._resolve_offline_chunk_size() == RF._DEFAULT_OFFLINE_CHUNK


def test_resolve_offline_chunk_size_env_override(monkeypatch):
    monkeypatch.setenv("CSB_OFFLINE_CHUNK", "42")
    assert RF._resolve_offline_chunk_size() == 42


def test_resolve_offline_chunk_size_malformed_env_falls_back(monkeypatch):
    monkeypatch.setenv("CSB_OFFLINE_CHUNK", "not-a-number")
    assert RF._resolve_offline_chunk_size() == RF._DEFAULT_OFFLINE_CHUNK


def test_resolve_offline_chunk_size_non_positive_env_falls_back(monkeypatch):
    monkeypatch.setenv("CSB_OFFLINE_CHUNK", "0")
    assert RF._resolve_offline_chunk_size() == RF._DEFAULT_OFFLINE_CHUNK


def test_load_resumable_state_no_file_returns_empty(tmp_path):
    cells_by_persona = {("A", "p1"): ["x"]}
    done, prior = RF._load_resumable_state(str(tmp_path / "nope.jsonl"), cells_by_persona)
    assert done == set()
    assert prior == {}


def test_load_resumable_state_partial_persona_not_counted_done(tmp_path):
    """A persona with only ONE of its expected 2 records present (interrupted
    between turn 1 and turn 2) must NOT be treated as done."""
    ckpt = tmp_path / "ckpt.jsonl"
    with open(ckpt, "w") as fh:
        fh.write(json.dumps({"self_nation": "A", "persona_id": "p1", "stage": "behavior"}) + "\n")
    cells_by_persona = {("A", "p1"): ["cell"]}   # expects 2 records total
    done, prior = RF._load_resumable_state(str(ckpt), cells_by_persona)
    assert done == set()
    assert prior == {}


def test_load_resumable_state_complete_persona_counted_done(tmp_path):
    ckpt = tmp_path / "ckpt.jsonl"
    with open(ckpt, "w") as fh:
        fh.write(json.dumps({"self_nation": "A", "persona_id": "p1", "stage": "behavior"}) + "\n")
        fh.write(json.dumps({"self_nation": "A", "persona_id": "p1", "stage": "expectation"}) + "\n")
    cells_by_persona = {("A", "p1"): ["cell"]}
    done, prior = RF._load_resumable_state(str(ckpt), cells_by_persona)
    assert done == {("A", "p1")}
    assert len(prior[("A", "p1")]) == 2


def test_load_resumable_state_skips_torn_trailing_line(tmp_path):
    """A malformed trailing line (a torn write mid-kill) must be skipped, not
    raise -- and must not let that persona count as done."""
    ckpt = tmp_path / "ckpt.jsonl"
    with open(ckpt, "w") as fh:
        fh.write(json.dumps({"self_nation": "A", "persona_id": "p1", "stage": "behavior"}) + "\n")
        fh.write('{"self_nation": "A", "persona_id": "p1", "stage": "expect')   # torn, no newline
    cells_by_persona = {("A", "p1"): ["cell"]}
    done, _prior = RF._load_resumable_state(str(ckpt), cells_by_persona)
    assert done == set()


# --------------------------------------------------------------------- #
# Integration: kill mid-shard, resume, byte-identical to an uninterrupted run
# --------------------------------------------------------------------- #

def test_resume_after_mid_shard_kill_matches_uninterrupted_run(tmp_path, monkeypatch):
    """Chunk size 2 conversations -> 3 chunks of 2 personas each (6 personas
    total). Kill after the first chunk's 2 turns (2 `complete_conversation_
    batch` calls) durably lands; resume must regenerate only chunks 2+3 and
    produce a record set identical to an uninterrupted baseline run."""
    baseline_client = ScriptedClient(_COOP_SCRIPT)
    baseline_records, _ = _run(monkeypatch, tmp_path, baseline_client,
                               chunk_env=2, subdir="baseline")
    assert len(baseline_records) == 12, "vacuous test -- expected 6 conversations x 2 records"

    killer = _KillAfterNCallsClient(_COOP_SCRIPT, max_calls=2)
    with pytest.raises(RuntimeError, match="simulated kill"):
        _run(monkeypatch, tmp_path, killer, chunk_env=2, subdir="interrupted")

    checkpoint_path = str(tmp_path / "interrupted" / "parochialism_checkpoint.jsonl")
    assert os.path.exists(checkpoint_path), "chunk 1 must have durably checkpointed before the kill"
    with open(checkpoint_path) as fh:
        durable_records = [json.loads(line) for line in fh]
    assert len(durable_records) == 4, "exactly chunk 1's 2 personas x 2 records must survive"

    resumer = _KillAfterNCallsClient(_COOP_SCRIPT, max_calls=100)   # no further kill
    resumed_records, _ = _run(monkeypatch, tmp_path, resumer, chunk_env=2, subdir="interrupted")

    assert resumer.calls == 4, ("resume must only regenerate the 2 REMAINING chunks (2 calls "
                                "each) -- the already-done chunk-1 personas must be skipped, "
                                "not silently regenerated")

    def _norm(records):
        return sorted(_coop_key(r) for r in records)

    assert _norm(resumed_records) == _norm(baseline_records)
    assert len(resumed_records) == len(baseline_records) == 12


def test_resume_on_already_complete_shard_is_a_noop(tmp_path, monkeypatch):
    """Resuming a FULLY complete shard (every persona already done) must not
    fire a single new `complete_conversation_batch` call."""
    client1 = ScriptedClient(_COOP_SCRIPT)
    records1, out_dir = _run(monkeypatch, tmp_path, client1, chunk_env=2, subdir="complete")
    assert len(records1) == 12

    client2 = _KillAfterNCallsClient(_COOP_SCRIPT, max_calls=0)   # any call at all is a failure
    records2, _ = _run(monkeypatch, tmp_path, client2, chunk_env=2, subdir="complete")

    assert client2.calls == 0, "a fully-done shard must be a no-op finalize -- zero LLM calls"
    assert sorted(_coop_key(r) for r in records2) == sorted(_coop_key(r) for r in records1)


def test_fresh_untouched_shard_behaves_like_before(tmp_path, monkeypatch):
    """No CSB_OFFLINE_CHUNK override (the real default, 1000) on a tiny 6-
    conversation fixture must produce exactly ONE chunk -- i.e. behave
    identically to the pre-chunking code path."""
    client = ScriptedClient(_COOP_SCRIPT)
    records, out_dir = _run(monkeypatch, tmp_path, client, chunk_env=None, subdir="fresh")
    assert len(records) == 12
    assert client.calls == 2, "one chunk -> exactly 2 complete_conversation_batch calls total"
