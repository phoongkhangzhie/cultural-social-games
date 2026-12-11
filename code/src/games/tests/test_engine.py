"""Hermetic tests for the conversation engine (games/engine.py) -- no
network, no model. Covers the invariants methodology/multi-turn-game-build-
spec.md Section 2 requires of the transport: append-only accumulation, the
provider-payload seam, and `step_batch`'s one-batched-turn contract."""
from __future__ import annotations

from games.engine import (
    Conversation,
    conversation_to_anthropic_payload,
    conversation_to_openai_messages,
    step_batch,
)
from llm.client import ModelResponse


class _FakeConversationClient:
    """Deterministic fake: echoes back a fixed reply per call, records every
    payload it was asked to send (for asserting no echo/re-injection)."""

    def __init__(self, reply: str = "assistant-reply"):
        self.reply = reply
        self.seen_payloads: list[list[dict]] = []

    def complete_conversation_batch(self, items, *, temperature=0.0, max_tokens=1024):
        out = {}
        for cid, convo in items:
            self.seen_payloads.append(conversation_to_openai_messages(convo))
            out[cid] = ModelResponse(text=self.reply, usage={"input_tokens": 1})
        return out


def test_conversation_to_openai_messages_merges_system_and_orders_thread():
    convo = Conversation(convo_id="c1", system=["RULES", "PERSONA"])
    convo.append_user("turn 1 user")
    convo.append_assistant("turn 1 assistant")
    convo.append_user("turn 2 user")

    msgs = conversation_to_openai_messages(convo)
    assert msgs[0] == {"role": "system", "content": "RULES\n\nPERSONA"}
    assert [m["role"] for m in msgs[1:]] == ["user", "assistant", "user"]
    assert msgs[1]["content"] == "turn 1 user"
    assert msgs[3]["content"] == "turn 2 user"


def test_conversation_to_anthropic_payload_keeps_system_separate_and_cached():
    convo = Conversation(convo_id="c1", system=["RULES", "PERSONA"])
    convo.append_user("hi")
    payload = conversation_to_anthropic_payload(convo)
    assert len(payload["system"]) == 2
    assert all(b["cache_control"] == {"type": "ephemeral"} for b in payload["system"])
    assert payload["messages"] == [{"role": "user", "content": "hi"}]


def test_step_batch_appends_user_then_assistant_and_returns_turn_records():
    client = _FakeConversationClient(reply='{"action": {"contribute": 7}}')
    convo = Conversation(convo_id="c1", system=["RULES"])

    def parse_fn(convo, text):
        import json
        return json.loads(text), "ok"

    turns = step_batch(client, [convo], lambda c: "Round 1.", stage="contribute",
                       round_number=1, parse_fn=parse_fn)

    assert turns["c1"].outcome == "ok"
    assert turns["c1"].parsed == {"action": {"contribute": 7}}
    assert turns["c1"].turn_index == 0
    # append-only: exactly one user then one assistant message
    assert [m.role for m in convo.messages] == ["user", "assistant"]
    assert convo.messages[0].content == "Round 1."
    assert convo.messages[1].content == '{"action": {"contribute": 7}}'
    assert convo.turns == [turns["c1"]]


def test_step_batch_second_call_never_re_injects_prior_own_action():
    """The line the spec holds (Section 0): a later user turn must never carry
    back the persona's own prior action. `step_batch` never rewrites/re-sends
    prior turns -- it only appends -- so this is a structural guarantee, tested
    here by asserting the round-2 render function is never handed the parsed
    round-1 action (it only sees the Conversation, and the user turn IT builds
    is the only thing appended)."""
    client = _FakeConversationClient(reply='{"action": {"contribute": 7}}')
    convo = Conversation(convo_id="c1", system=["RULES"])

    step_batch(client, [convo], lambda c: "Round 1.", stage="contribute", round_number=1)
    # A round-2 renderer that only ever emits the FIXED text below -- if the
    # engine silently prepended an echo, this assertion on the SENT payload
    # (not just the renderer's return) would catch it.
    step_batch(client, [convo], lambda c: "Round 2 (no echo).", stage="contribute",
              round_number=2)

    sent = client.seen_payloads[-1]
    last_user = [m for m in sent if m["role"] == "user"][-1]["content"]
    assert last_user == "Round 2 (no echo)."
    assert "7" not in last_user


def test_step_batch_batches_multiple_live_conversations_in_one_call():
    client = _FakeConversationClient(reply="ok")
    convos = [Conversation(convo_id=f"c{i}", system=["RULES"]) for i in range(3)]

    step_batch(client, convos, lambda c: f"turn for {c.convo_id}", stage="behavior")

    assert len(client.seen_payloads) == 3   # one payload per conversation
    assert all(len(c.messages) == 2 for c in convos)


def test_full_thread_text_is_a_superset_reconstructable_log():
    convo = Conversation(convo_id="c1", system=["RULES", "PERSONA"])
    convo.append_user("u1")
    convo.append_assistant("a1")
    text = convo.full_thread_text()
    assert "RULES" in text and "PERSONA" in text
    assert "u1" in text and "a1" in text
