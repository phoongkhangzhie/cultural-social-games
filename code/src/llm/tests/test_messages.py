"""The wire format: the bundle's cache scopes and the message array it sends as.

These cover `llm.messages` only, so the bundle is built literally rather than
through any game's prompt builder.
"""
from __future__ import annotations

from llm.messages import PromptBundle, to_openai_messages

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


