"""
`ScriptedClient` -- the deterministic `Client` implementation the golden-master
characterization suite runs against (methodology/games-engine-architecture.md
Section 4.1, build-spec Section 4.4).

Canned replies are keyed by `turn_index` (the 0-based count of turns already
recorded on a conversation, i.e. the position about to be produced). Because
every game drives its turns in a FIXED, game-specific (stage, round) sequence
(Herrmann: N rounds, then the P transition/round-1 contribute, then per-round
contribute+deduct pairs; the coop games: behavior then expectation), a
conversation's `turn_index` is a deterministic proxy for its `(stage,
round_number)` -- so this satisfies the spec's "pure function of (stage,
round_number) and nothing else": the client never reads `convo_id`, persona
content, or any other per-conversation state, only how many turns that
conversation has already taken. Every live conversation at a given call is at
the SAME turn_index (games batch all conversations together per stage/round),
so the whole batch gets the identical scripted reply -- deterministic across
runs, and across the pre-refactor smoke drivers vs. the post-refactor `games/`
engine.
"""
from __future__ import annotations
from typing import Any


class _ScriptedResponse:
    """Matches the `ModelResponse` shape the drivers/step_batch consume
    (`.text`, `.usage`) -- no need to import `llm.client.ModelResponse`
    itself, keeping this test helper import-light."""
    def __init__(self, text: str):
        self.text = text
        self.usage = {"input_tokens": len(text), "output_tokens": 0}
        self.stop_reason = "stop"
        self.raw = None


class ScriptedClient:
    """Deterministic `Client` Protocol implementation: `script[turn_index]` is
    the raw text every live conversation receives as its assistant reply for
    that turn. Raises a clear `KeyError` (not a silent default) if a game's
    turn sequence runs past the scripted length -- a fixture/driver mismatch
    should fail loudly, never silently degrade the golden capture."""

    def __init__(self, script: dict[int, str]):
        self.script = script
        self.calls = 0

    def complete_conversation_batch(self, items: list[tuple[str, Any]], *,
                                    temperature: float = 0.0,
                                    max_tokens: int = 1024) -> dict[str, _ScriptedResponse]:
        self.calls += 1
        out: dict[str, _ScriptedResponse] = {}
        for cid, convo in items:
            idx = len(convo.turns)
            try:
                text = self.script[idx]
            except KeyError as exc:
                raise KeyError(
                    f"ScriptedClient: no scripted reply for turn_index={idx} "
                    f"(convo {cid!r}) -- the fixture's script is shorter than "
                    f"the game's actual turn sequence") from exc
            out[cid] = _ScriptedResponse(text)
        return out
