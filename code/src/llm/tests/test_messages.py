"""The wire format: cache breakpoints and the two message shapes.

These cover `llm.messages` only, so the bundle is built literally rather than
through any game's prompt builder.
"""
from __future__ import annotations

import json

from llm.client import MockClient
from llm.messages import PromptBundle, to_anthropic_messages, to_openai_messages

BLOCK1 = "Run-wide rules. Answer in JSON."
BLOCK3 = "This round's state."


def _bundle(persona: str = "You are from Greece.") -> PromptBundle:
    return PromptBundle(BLOCK1, persona, BLOCK3)


def test_shared_prefix_invariant():
    """Two agents share block1 byte-for-byte and differ in block2: the cache key."""
    a, b = _bundle("You are from Greece."), _bundle("You are from Russia.")
    assert a.block1 == b.block1
    assert a.block2 != b.block2


def test_full_text_concatenates_all_three_blocks():
    t = _bundle().full_text()
    assert t.index(BLOCK1) < t.index("Greece") < t.index(BLOCK3)


def test_anthropic_message_structure_and_cache_breakpoints():
    msg = to_anthropic_messages(_bundle())
    assert len(msg["system"]) == 2
    assert all("cache_control" in blk for blk in msg["system"])
    assert msg["system"][0]["text"] == BLOCK1      # run-wide prefix outermost
    assert msg["system"][1]["text"] == "You are from Greece."
    assert len(msg["messages"]) == 1
    assert msg["messages"][0]["role"] == "user"
    assert msg["messages"][0]["content"] == BLOCK3
    # the dynamic suffix must NOT sit inside a cached system block
    assert BLOCK3 not in (msg["system"][0]["text"], msg["system"][1]["text"])


def test_openai_message_structure():
    msgs = to_openai_messages(_bundle())
    assert [m["role"] for m in msgs] == ["system", "user"]
    # static blocks merge into the system message, run-wide block first
    c = msgs[0]["content"]
    assert c.index(BLOCK1) < c.index("Greece")
    assert msgs[1]["content"] == BLOCK3
    # OpenAI prefix-caches automatically: no cache_control markers anywhere
    assert all("cache_control" not in str(m) for m in msgs)
    # a json_object response_format requires the literal "JSON" in the prompt
    assert "JSON" in c


def test_mock_client_roundtrip_takes_a_bundle():
    resp = MockClient().complete(_bundle())        # provider-neutral
    assert "action" in json.loads(resp.text)
