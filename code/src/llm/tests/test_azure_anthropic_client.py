"""Hermetic tests for AzureAnthropicClient (probe/client.py) -- no live key, no network.

Claude models served through the SAME Azure resource as AzureOpenAIClient, via
Anthropic's native Messages API passthrough (Khang, 2026-07-15). Covers:
  * base_url/api_key construction hits the Azure "/anthropic" path with x-api-key
    (the Anthropic SDK's default header) -- never the OpenAI-style "api-key" header.
  * complete_batch defaults to the SYNC fallback (Batches API status unverified on
    this passthrough) and returns one ModelResponse per item.
  * retry/backoff fires on a simulated 429.
  * use_batch=True routes through the inherited (real) Anthropic Batches API path.
  * missing AZURE_API_KEY raises a clear error (no Entra ID fallback on this surface).
"""
from __future__ import annotations

import types

import httpx
import pytest
from anthropic import RateLimitError

from llm.client import AzureAnthropicClient, PromptBundle, ModelResponse


def _bundle(tag: str = "x") -> PromptBundle:
    return PromptBundle(block1="RULES", block2=f"persona-{tag}", block3="Decide.")


def _req():
    return httpx.Request("POST", "https://example.cognitiveservices.azure.com/anthropic/v1/messages")


def _http_error(cls, status: int, message: str):
    resp = httpx.Response(status, request=_req())
    return cls(message, response=resp, body=None)


@pytest.fixture()
def azure_env(monkeypatch):
    monkeypatch.setenv("AZURE_API_KEY", "test-key-not-real")


def _fake_message(text="hello"):
    return types.SimpleNamespace(
        content=[types.SimpleNamespace(type="text", text=text)],
        stop_reason="end_turn",
        usage=types.SimpleNamespace(input_tokens=5, output_tokens=3,
                                    cache_read_input_tokens=0, cache_creation_input_tokens=0),
    )


def test_construction_hits_azure_anthropic_path_and_api_key(monkeypatch, azure_env):
    seen = {}

    def _factory(**kwargs):
        seen.update(kwargs)
        return types.SimpleNamespace()

    monkeypatch.setattr("anthropic.Anthropic", _factory)
    AzureAnthropicClient(
        deployment="claude-sonnet-4-6",
        azure_endpoint="https://chail-mbirbsgp-eastus2.cognitiveservices.azure.com/",
    )
    assert seen["base_url"] == "https://chail-mbirbsgp-eastus2.cognitiveservices.azure.com/anthropic"
    assert seen["api_key"] == "test-key-not-real"


def test_construction_strips_trailing_slash_before_appending_anthropic(monkeypatch, azure_env):
    seen = {}
    monkeypatch.setattr("anthropic.Anthropic",
                        lambda **kw: (seen.update(kw), types.SimpleNamespace())[1])
    AzureAnthropicClient(
        deployment="claude-haiku-4-5",
        azure_endpoint="https://example.cognitiveservices.azure.com/",   # trailing slash
    )
    assert seen["base_url"] == "https://example.cognitiveservices.azure.com/anthropic"


def test_missing_api_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("AZURE_API_KEY", raising=False)
    monkeypatch.setattr("anthropic.Anthropic", lambda **_kw: types.SimpleNamespace())
    with pytest.raises(RuntimeError, match="AZURE_API_KEY"):
        AzureAnthropicClient(
            deployment="claude-sonnet-4-6",
            azure_endpoint="https://example.cognitiveservices.azure.com/",
        )


def test_complete_batch_defaults_to_sync_maps_one_response_per_custom_id(monkeypatch, azure_env):
    """use_batch defaults to False (Batches API status unverified on this
    passthrough) -- the sync fallback still returns one ModelResponse per item."""
    monkeypatch.setattr("anthropic.Anthropic", lambda **_kw: types.SimpleNamespace())
    client = AzureAnthropicClient(
        deployment="claude-sonnet-4-6",
        azure_endpoint="https://example.cognitiveservices.azure.com/",
    )
    assert client.use_batch is False

    def _fake_create(**kwargs):
        return _fake_message(text=f"reply-for-model-{kwargs['model']}")

    client.client.messages = types.SimpleNamespace(create=_fake_create)

    items = [("cid-1", _bundle("a")), ("cid-2", _bundle("b"))]
    results = client.complete_batch(items, temperature=0.0, max_tokens=64)

    assert set(results.keys()) == {"cid-1", "cid-2"}
    for cid, _b in items:
        assert results[cid].text == "reply-for-model-claude-sonnet-4-6"
        assert results[cid].stop_reason == "end_turn"


def test_sync_fallback_retries_on_429_then_succeeds(monkeypatch, azure_env):
    monkeypatch.setattr("anthropic.Anthropic", lambda **_kw: types.SimpleNamespace())
    client = AzureAnthropicClient(
        deployment="claude-sonnet-4-6",
        azure_endpoint="https://example.cognitiveservices.azure.com/",
        max_retries=4, base_delay=0.001,
    )
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    attempts = {"n": 0}

    def _fake_create(**_kwargs):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise _http_error(RateLimitError, 429, "rate limited")
        return _fake_message(text="ok-after-retry")

    client.client.messages = types.SimpleNamespace(create=_fake_create)
    results = client.complete_batch([("cid-1", _bundle())], temperature=0.0, max_tokens=32)

    assert results["cid-1"].text == "ok-after-retry"
    assert attempts["n"] == 3
    assert len(sleeps) == 2


def test_sync_fallback_exhausts_retries_returns_error_item(monkeypatch, azure_env):
    monkeypatch.setattr("anthropic.Anthropic", lambda **_kw: types.SimpleNamespace())
    client = AzureAnthropicClient(
        deployment="claude-sonnet-4-6",
        azure_endpoint="https://example.cognitiveservices.azure.com/",
        max_retries=2, base_delay=0.001,
    )
    monkeypatch.setattr("time.sleep", lambda *_a, **_k: None)

    def _always_429(**_kwargs):
        raise _http_error(RateLimitError, 429, "rate limited forever")

    client.client.messages = types.SimpleNamespace(create=_always_429)
    results = client.complete_batch([("cid-1", _bundle())], temperature=0.0, max_tokens=32)
    assert results["cid-1"].stop_reason == "error"
    assert results["cid-1"].text == ""


def test_use_batch_true_routes_through_inherited_real_batches_api(monkeypatch, azure_env):
    """use_batch=True skips the sync fallback and goes through
    AnthropicClient.complete_batch (the real Messages Batches API path), unchanged."""
    monkeypatch.setattr("anthropic.Anthropic", lambda **_kw: types.SimpleNamespace())
    client = AzureAnthropicClient(
        deployment="claude-sonnet-4-6",
        azure_endpoint="https://example.cognitiveservices.azure.com/",
        use_batch=True,
    )

    called = {"batch_create": False}

    class _FakeBatches:
        def create(self, *, requests):
            called["batch_create"] = True
            return types.SimpleNamespace(id="batch-1")

        def retrieve(self, bid):
            return types.SimpleNamespace(
                processing_status="ended",
                request_counts=types.SimpleNamespace(succeeded=1, errored=0, processing=0))

        def results(self, bid):
            return [types.SimpleNamespace(
                custom_id="cid-1",
                result=types.SimpleNamespace(type="succeeded", message=_fake_message("batched-reply")))]

    client.client.messages = types.SimpleNamespace(batches=_FakeBatches())
    monkeypatch.setattr("time.sleep", lambda *_a, **_k: None)

    results = client.complete_batch([("cid-1", _bundle())], temperature=0.0, max_tokens=32)
    assert called["batch_create"] is True
    assert results["cid-1"].text == "batched-reply"
