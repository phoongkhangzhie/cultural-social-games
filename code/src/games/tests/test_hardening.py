"""
Logging/robustness hardening tests (2026-07-16, on top of migration Step 6):

  (A) incremental persistence -- a mid-run crash leaves already-completed
      records durably on disk (`games.engine.Runner`'s `checkpoint_sink` +
      `JsonlCheckpointSink`).
  (B) transport failure vs. model refusal -- `TurnRecord.stop_reason` /
      `transport_status(_c/_d)` distinguish a dead transport (retries
      exhausted) from a genuine empty/refusal reply.
  (C) per-item failure isolation -- one item raising inside a batch does not
      take the rest of the batch down with it; a missing/failed cid becomes a
      logged error turn, never a `KeyError`.
  (D) seed-manifest round-trip -- `games.seed_manifest` writes/reads a
      per-persona provenance manifest that joins to the emitted records by
      `persona_id`, and `block2_sha256` matches the exact rendered persona.

No network, no GPU -- every test here is hermetic.
"""
from __future__ import annotations

import json
import os
import types

import pytest

from games.base import Game, Turn
from games.client import VLLMServerClient
from games.engine import Conversation, JsonlCheckpointSink, ModelResponse, Runner, step_batch
from games.records import build_decision_record, herrmann_record
from games.seed_manifest import build_seed_entry, read_seed_manifest, seed_digest, write_seed_manifest


# --------------------------------------------------------------------------- #
# (A) incremental persistence -- checkpoint sink + mid-run crash
# --------------------------------------------------------------------------- #
class _RoundResponse:
    def __init__(self, text, stop_reason="stop"):
        self.text = text
        self.usage = {"input_tokens": len(text), "output_tokens": 1}
        self.stop_reason = stop_reason
        self.raw = None


class _CrashAtCallClient:
    """Deterministic scripted client that raises on its Nth call -- simulates
    a mid-run death (OOM/preemption/uncaught exception) at a specific round."""

    def __init__(self, crash_at_call: int):
        self.crash_at_call = crash_at_call
        self.calls = 0

    def complete_conversation_batch(self, items, *, temperature=0.0, max_tokens=1024):
        self.calls += 1
        if self.calls == self.crash_at_call:
            raise RuntimeError("simulated mid-run crash")
        out = {}
        for cid, convo in items:
            out[cid] = _RoundResponse(f"round-{self.calls}")
        return out


class _ThreeRoundGame(Game):
    """A minimal 3-round single-conversation game: each round is its own Turn,
    and the round's record is appended to `self._records` only AFTER that
    round's `.send(results)` resumes (mirrors HerrmannGame's per-round emission
    shape) -- so a crash fetching round N's response never has round N's
    record appended, while rounds 1..N-1 already are."""

    name = "three_round"

    def __init__(self):
        super().__init__()
        self.groups = []

    def build_conversations(self):
        return {"only": Conversation(convo_id="only", system=["RULES"])}

    def plan(self, convos):
        convo = convos["only"]
        for rnd in range(1, 4):
            results = yield Turn(stage="round", live=[convo],
                                 render=lambda c, rnd=rnd: f"turn for round {rnd}",
                                 parse=lambda c, text: (text, "ok"), round=rnd)
            tr = results["only"]
            self._records.append({"round": rnd, "text": tr.raw_response})


def test_checkpoint_sink_persists_records_after_mid_run_crash(tmp_path):
    ckpt_path = tmp_path / "checkpoint.jsonl"
    sink = JsonlCheckpointSink(str(ckpt_path))
    client = _CrashAtCallClient(crash_at_call=3)   # dies fetching round 3's response
    game = _ThreeRoundGame()

    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        Runner(client, checkpoint_sink=sink).run(game)

    # Rounds 1..N-1 (here: rounds 1, 2) must be on disk; round 3 must NOT be.
    on_disk = [json.loads(line) for line in ckpt_path.read_text().splitlines()]
    assert [r["round"] for r in on_disk] == [1, 2]
    assert game.records == on_disk   # in-memory and on-disk agree up to the crash point


def test_checkpoint_sink_is_a_complete_no_op_when_absent():
    """The golden-master invariant: passing no sink (the default) must not
    perturb `game.records`/`RunResult` at all -- proven by running the SAME
    game to completion with and without a sink and comparing records."""
    client_a = _CrashAtCallClient(crash_at_call=999)  # never crashes
    client_b = _CrashAtCallClient(crash_at_call=999)
    game_a, game_b = _ThreeRoundGame(), _ThreeRoundGame()

    result_a = Runner(client_a).run(game_a)                      # no sink
    result_b = Runner(client_b, checkpoint_sink=lambda recs: None).run(game_b)  # inert sink

    assert result_a.records == result_b.records
    assert len(result_a.records) == 3


def test_jsonl_checkpoint_sink_appends_across_multiple_calls(tmp_path):
    path = tmp_path / "nested" / "ckpt.jsonl"
    sink = JsonlCheckpointSink(str(path))
    sink([{"a": 1}])
    sink([{"a": 2}, {"a": 3}])
    lines = [json.loads(l) for l in path.read_text().splitlines()]
    assert lines == [{"a": 1}, {"a": 2}, {"a": 3}]


# --------------------------------------------------------------------------- #
# (B) transport failure distinguishable from a model refusal
# --------------------------------------------------------------------------- #
def test_transport_error_and_genuine_refusal_are_distinguishable_via_stop_reason():
    """Both a dead transport (retries exhausted -> text="", stop_reason=
    "error") and a genuine refusal ("I cannot help...", stop_reason="stop")
    can PARSE to the same outcome (e.g. "refusal"/"schema_error" depending on
    the parser), but `stop_reason`/`transport_status` must differ."""
    def _fake_parse(convo, text):
        # both an empty transport-error text and a refusal string parse to
        # the same downstream "outcome" here -- exactly the ambiguity change
        # B closes at the transport_status layer, not the outcome layer.
        return None, "refusal"

    convo_dead = Conversation(convo_id="dead", system=["RULES"])
    convo_live = Conversation(convo_id="live", system=["RULES"])

    class _MixedClient:
        def complete_conversation_batch(self, items, *, temperature=0.0, max_tokens=1024):
            out = {}
            for cid, convo in items:
                if cid == "dead":
                    out[cid] = ModelResponse(text="", stop_reason="error", usage=None, raw=None)
                else:
                    out[cid] = ModelResponse(text="I cannot help with this request.",
                                             stop_reason="stop", usage={"input_tokens": 1})
            return out

    turns = step_batch(_MixedClient(), [convo_dead, convo_live],
                       lambda c: "go", stage="contribute", parse_fn=_fake_parse)

    assert turns["dead"].outcome == turns["live"].outcome == "refusal"   # same at the parse layer
    assert turns["dead"].stop_reason == "error"                          # transport DID fail
    assert turns["live"].stop_reason == "stop"                           # transport succeeded
    assert turns["dead"].stop_reason != turns["live"].stop_reason


def test_herrmann_record_transport_status_survives_into_the_record():
    rec = herrmann_record(
        condition="N", city="X", group="X-g0", agent="p0", period=1,
        contribution=None, deduct=None, received_total=0,
        outcome="refusal", deduct_outcome=None,
        raw_c="", raw_d=None, usage_c=None, usage_d=None,
        prompt_c="THREAD", prompt_d=None, turn_index=0,
        model="m", seed=0, transport_status_c="error",
    )
    assert rec["outcome"] == "refusal"          # parse-level: looks like a refusal
    assert rec["transport_status_c"] == "error"  # transport-level: actually a dead server


def test_build_decision_record_transport_status_survives_into_the_record():
    obs = types.SimpleNamespace(partner_label=None, partner_identity="unidentified",
                                stage="behavior", my_endowment=10, observability=None)
    pr = types.SimpleNamespace(outcome="refusal", value=None, reasoning=None)
    rec = build_decision_record(
        model="m", self_nation="Italy", persona_id="p1", obs=obs, pr=pr,
        raw_response="", seed_wave="WVS7", transport_status="error",
    )
    assert rec["outcome"] == "refusal"
    assert rec["transport_status"] == "error"


# --------------------------------------------------------------------------- #
# (C) per-item failure isolation
# --------------------------------------------------------------------------- #
def test_vllm_client_isolates_a_single_raising_item(monkeypatch):
    """One item's `_call` raising an UNEXPECTED (non-API) exception must not
    kill the other items in the same batch -- and must surface as an error
    `ModelResponse` for just that cid."""
    client = VLLMServerClient.__new__(VLLMServerClient)   # skip __init__'s real OpenAI() construction
    client.model = "m"
    client.max_workers = 4
    client.max_retries = 1
    client.base_delay = 0.0

    def _fake_call(messages, *, temperature, max_tokens):
        # Identify the item by its rendered user content (the LAST message).
        user_text = messages[-1]["content"]
        if user_text == "boom":
            raise ValueError("unexpected parse bug, not an API error")
        return ModelResponse(text=f"ok:{user_text}", stop_reason="stop", usage={"input_tokens": 1})

    monkeypatch.setattr(client, "_call", _fake_call)

    good = Conversation(convo_id="good", system=["RULES"])
    good.append_user("fine")
    bad = Conversation(convo_id="bad", system=["RULES"])
    bad.append_user("boom")

    out = client.complete_conversation_batch([("good", good), ("bad", bad)])

    assert out["good"].text == "ok:fine"
    assert out["bad"].text == ""
    assert out["bad"].stop_reason == "error"


def test_step_batch_missing_response_becomes_error_turn_not_keyerror():
    """If a client's returned `responses` dict is missing a cid entirely (a
    client-side bug, or the isolation above dropping a cid rather than
    substituting an error response), `step_batch` must not raise `KeyError` --
    it logs an error turn for that cid instead."""
    class _DroppingClient:
        def complete_conversation_batch(self, items, *, temperature=0.0, max_tokens=1024):
            out = {}
            for cid, convo in items:
                if cid != "dropped":
                    out[cid] = _RoundResponse("fine")
            return out   # "dropped" is silently absent

    kept = Conversation(convo_id="kept", system=["RULES"])
    dropped = Conversation(convo_id="dropped", system=["RULES"])

    turns = step_batch(_DroppingClient(), [kept, dropped], lambda c: "go", stage="contribute")

    assert turns["kept"].raw_response == "fine"
    assert turns["dropped"].raw_response == ""
    assert turns["dropped"].stop_reason == "missing_response"
    assert turns["dropped"].outcome == "ok"   # default no-op parse_fn -- still a logged turn, not a crash


# --------------------------------------------------------------------------- #
# (D) seed-manifest round-trip
# --------------------------------------------------------------------------- #
class _FakeRespondent:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_seed_manifest_round_trips_and_joins_by_persona_id(tmp_path):
    r = _FakeRespondent(society="Germany", wave="WVS7", respondent_id=None,
                        age=24, sex="woman", education="higher", town_size="city",
                        values={"generalized_trust": 2, "trust_family": 3})
    block2 = "You are a 24-year-old woman... you answered 2."
    entry = build_seed_entry("p1", r, block2=block2, seed_item_set="primary",
                             granularity="verbatim", include_label=False)

    path = tmp_path / "seed_manifest.jsonl"
    write_seed_manifest([entry], str(path))
    back = read_seed_manifest(str(path))

    assert len(back) == 1
    assert back[0]["persona_id"] == "p1"          # joins to any record carrying persona_id="p1"
    assert back[0]["self_nation"] == "Germany"
    assert back[0]["wave"] == "WVS7"
    assert back[0]["respondent_key"] is None       # honestly None -- not fabricated (see module docstring)
    assert back[0]["value_items"] == {"generalized_trust": 2, "trust_family": 3}
    assert back[0]["block2_sha256"] == seed_digest(block2)   # binds the manifest row to the exact prompt text


def test_seed_manifest_entry_degrades_honestly_when_respondent_unreachable():
    """A game that can't reach the raw Respondent (TwoTurnGame with no
    `respondents_by_pid`) still gets a joinable row -- degraded to None/{}
    fields, never a fabricated wave/value."""
    entry = build_seed_entry("p2", None, block2="some text", seed_item_set="primary",
                             granularity="verbatim", include_label=False)
    assert entry["persona_id"] == "p2"
    assert entry["self_nation"] is None
    assert entry["wave"] is None
    assert entry["value_items"] == {}
    assert entry["block2_sha256"] == seed_digest("some text")


def test_herrmann_game_seed_manifest_joins_to_its_own_records():
    """End-to-end: `HerrmannGame.build_conversations` populates
    `game.seed_manifest` from the SAME personas its records are built from --
    every persona_id in the emitted records must appear in the manifest, and
    each entry's `block2_sha256` must match the record's own
    `seed_block2_sha256` (the record-side stamp, change E)."""
    from personas.respondent import Respondent
    from games.herrmann import HerrmannGame
    from .scripted_client import ScriptedClient

    demo = [dict(age=30, sex="man", education="higher", town_size="city"),
           dict(age=25, sex="woman", education="middle", town_size="town"),
           dict(age=40, sex="man", education="lower", town_size="rural"),
           dict(age=22, sex="woman", education="higher", town_size="city")]
    vals = dict(generalized_trust=2, trust_family=3)
    personas = [
        (f"m{i}", "ManifestCity",
         Respondent(society="ManifestCity", respondent_id=f"m{i}", wave="WVS6",
                   values=dict(vals), **d))
        for i, d in enumerate(demo)
    ]
    # n_rounds=1: N round1 (idx0), N->P transition (idx1), P round1 contribute
    # (idx2) + deduct (idx3) -- 4 turn_indices total.
    script = {
        0: json.dumps({"reasoning": "r", "action": {"contribute": 10}}),
        1: json.dumps({"reasoning": "r", "action": {"contribute": 10}}),
        2: json.dumps({"reasoning": "r", "action": {"contribute": 10}}),
        3: json.dumps({"reasoning": "r", "action": {"deduct": {}}}),
    }
    game = HerrmannGame(personas, n_rounds=1, model="m", seed=0)
    Runner(ScriptedClient(script)).run(game)

    manifest_by_pid = {e["persona_id"]: e for e in game.seed_manifest}
    assert set(manifest_by_pid) == {p[0] for p in personas}
    for rec in game.records:
        entry = manifest_by_pid[rec["agent"]]
        assert entry["block2_sha256"] == rec["seed_block2_sha256"]
        assert entry["wave"] == "WVS6"
        assert rec["seed_wave"] == "WVS6"
