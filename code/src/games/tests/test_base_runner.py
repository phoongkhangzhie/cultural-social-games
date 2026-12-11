"""
Hermetic tests for `games.base.Game`/`Runner` (games/engine.py's new addition,
migration Step 1) -- no network, no model, no real game wired onto the ABC yet.
A minimal 2-turn `_ToyGame` proves `Runner.run` drives `plan()`'s generator
correctly: build -> yield Turn -> execute -> .send results -> yield next Turn
-> execute -> StopIteration -> RunResult.
"""
from __future__ import annotations
import json

from games.base import Game, Turn
from games.engine import Conversation, Runner
from games.tests.scripted_client import ScriptedClient


class _ToyGame(Game):
    name = "toy"

    def __init__(self, personas: list[str]):
        super().__init__()
        self.personas = personas
        self.groups = []

    def build_conversations(self) -> dict[str, Conversation]:
        return {pid: Conversation(convo_id=pid, system=["RULES"]) for pid in self.personas}

    def _parse(self, convo, text):
        obj = json.loads(text)
        return obj, "ok"

    def plan(self, convos):
        live = list(convos.values())
        results = yield Turn(stage="behavior", live=live,
                             render=lambda c: "Decide turn 1.", parse=self._parse)
        for cid, tr in results.items():
            self._records.append({"convo_id": cid, "stage": "behavior", "value": tr.parsed["v"]})

        results = yield Turn(stage="expectation", live=live,
                             render=lambda c: "Decide turn 2.", parse=self._parse)
        for cid, tr in results.items():
            self._records.append({"convo_id": cid, "stage": "expectation", "value": tr.parsed["v"]})
        return


def test_runner_drives_two_turns_and_collects_records():
    script = {0: json.dumps({"v": 1}), 1: json.dumps({"v": 2})}
    game = _ToyGame(["a", "b"])
    result = Runner(ScriptedClient(script)).run(game)

    assert set(result.conversations) == {"a", "b"}
    assert len(result.records) == 4   # 2 personas x 2 stages
    assert {r["stage"] for r in result.records} == {"behavior", "expectation"}
    for cid in ("a", "b"):
        convo = result.conversations[cid]
        assert len(convo.turns) == 2
        assert convo.turns[0].stage == "behavior"
        assert convo.turns[1].stage == "expectation"


def test_runner_records_property_matches_game_records():
    script = {0: json.dumps({"v": 5}), 1: json.dumps({"v": 6})}
    game = _ToyGame(["only"])
    result = Runner(ScriptedClient(script)).run(game)
    assert result.records == game.records


def test_runner_terminates_on_zero_live_conversations():
    """2026-07-19 olmo-3.1-32b offline-hang investigation: a game whose
    `build_conversations()` yields NO conversations at all (e.g. an empty
    persona/group set for this invocation) must terminate in the SAME bounded
    number of turns as a non-empty run -- `step_batch`'s
    `client.complete_conversation_batch([])` call on an empty `live` list
    must return immediately (`{}`), never block/spin, so `plan()`'s generator
    still runs to its normal `StopIteration` in finite time. Uses an
    UNSCRIPTED client (no canned replies at all) -- if this ever DID try to
    look up a scripted reply for a real turn_index, `ScriptedClient` would
    raise `KeyError` (loud, not a silent hang), proving the empty-live-set
    path never actually dereferences the script."""
    game = _ToyGame([])   # zero personas -> build_conversations() returns {}
    result = Runner(ScriptedClient({})).run(game)
    assert result.conversations == {}
    assert result.records == []
