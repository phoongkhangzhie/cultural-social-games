"""Hermetic tests for VLLMServerClient (games/client.py) -- no
network, no real server. Monkeypatches `openai.OpenAI` (same pattern as
test_azure_client.py) so the client's request-shaping + conversation-mode
batching can be verified without a live vLLM process.
"""
from __future__ import annotations
import types

import pytest

from games.engine import Conversation
from llm.prompt import PromptBundle


class _FakeChoice:
    def __init__(self, content, finish_reason="stop"):
        self.message = types.SimpleNamespace(content=content)
        self.finish_reason = finish_reason


class _FakeCompletion:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]
        self.usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=5)


class _FakeChatCompletions:
    def __init__(self):
        self.calls: list[dict] = []

    def create(self, *, model, messages, temperature, max_tokens, extra_body=None):
        self.calls.append(dict(model=model, messages=messages,
                              temperature=temperature, max_tokens=max_tokens,
                              extra_body=extra_body))
        # echo the last user message back, so a test can assert on content
        last_user = [m for m in messages if m["role"] == "user"][-1]["content"]
        return _FakeCompletion(f"reply-to::{last_user}")


class _FakeOpenAI:
    def __init__(self, *, api_key, base_url):
        self.api_key = api_key
        self.base_url = base_url
        self.chat = types.SimpleNamespace(completions=_FakeChatCompletions())


@pytest.fixture()
def fake_openai_sdk(monkeypatch):
    import games.client as mod
    monkeypatch.setattr(mod, "VLLMServerClient", mod.VLLMServerClient)  # no-op, for clarity
    import openai
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    return None


def test_construction_points_at_server_base_url(fake_openai_sdk):
    from games.client import VLLMServerClient
    client = VLLMServerClient("my-model", base_url="http://localhost:8000/v1")
    assert client.client.base_url == "http://localhost:8000/v1"
    assert client.model == "my-model"


def test_complete_conversation_batch_hits_server_once_per_conversation(fake_openai_sdk):
    from games.client import VLLMServerClient
    client = VLLMServerClient("my-model", base_url="http://localhost:8000/v1")
    convo = Conversation(convo_id="c1", system=["RULES"])
    convo.append_user("Round 1.")
    out = client.complete_conversation_batch([("c1", convo)])
    assert out["c1"].text == "reply-to::Round 1."
    fake_calls = client.client.chat.completions.calls
    assert len(fake_calls) == 1
    assert fake_calls[0]["messages"][0] == {"role": "system", "content": "RULES"}


def test_complete_batch_bundle_mode_is_a_drop_in(fake_openai_sdk):
    from games.client import VLLMServerClient
    client = VLLMServerClient("my-model", base_url="http://localhost:8000/v1")
    bundle = PromptBundle(block1="RULES", block2="PERSONA", block3="Decide.")
    out = client.complete_batch([("x", bundle)])
    assert out["x"].text == "reply-to::Decide."


def test_multiple_conversations_batch_concurrently(fake_openai_sdk):
    from games.client import VLLMServerClient
    client = VLLMServerClient("my-model", base_url="http://localhost:8000/v1", max_workers=4)
    convos = [Conversation(convo_id=f"c{i}", system=["RULES"]) for i in range(5)]
    for c in convos:
        c.append_user(f"turn for {c.convo_id}")
    out = client.complete_conversation_batch([(c.convo_id, c) for c in convos])
    assert len(out) == 5
    for c in convos:
        assert out[c.convo_id].text == f"reply-to::turn for {c.convo_id}"
