"""Hermetic tests for AzureOpenAIClient (probe/client.py) -- no live key, no network.

Covers the BATCH path (Khang's 2026-07-15 priority: cheaper, higher-throughput, reuses
OpenAIClient.complete_batch nearly unchanged) and the SYNC fallback (--no-batch / smoke
runs), per this task's brief:
  * complete_batch returns one ModelResponse per item keyed by custom_id (batch path).
  * retry/backoff fires on a simulated 429 (sync path).
  * reasoning-off params set correctly per deployment class (_build_kwargs, shared
    with OpenAIClient).
  * unsupported-param drop-and-retry works, both in the sync path directly and as the
    batch path's per-item recovery hook.
"""
from __future__ import annotations

import json
import types

import httpx
import pytest
from openai import BadRequestError, RateLimitError

from llm.client import AzureOpenAIClient, PromptBundle


def _bundle(tag: str = "x") -> PromptBundle:
    return PromptBundle(block1="RULES", block2=f"persona-{tag}", block3="Decide.")


def _req():
    return httpx.Request("POST", "https://example.cognitiveservices.azure.com/")


def _http_error(cls, status: int, message: str):
    resp = httpx.Response(status, request=_req())
    return cls(message, response=resp, body=None)


@pytest.fixture()
def azure_env(monkeypatch):
    monkeypatch.setenv("AZURE_API_KEY", "test-key-not-real")


# --------------------------------------------------------------------------- #
# Fake AzureOpenAI SDK surface (batch path)
# --------------------------------------------------------------------------- #
class _FakeBatch:
    def __init__(self, id_, status, request_counts=None, output_file_id=None):
        self.id = id_
        self.status = status
        self.request_counts = request_counts or types.SimpleNamespace(
            completed=0, failed=0, total=0)
        self.output_file_id = output_file_id


class _FakeFileContent:
    def __init__(self, text):
        self.text = text


class _FakeAzureOpenAISDK:
    """Records the uploaded batch-file lines and the batches.create(endpoint=...) call,
    then serves a canned "completed" batch with a scripted output file."""

    def __init__(self, output_lines_fn, **_kwargs):
        self.uploaded_lines: list[dict] = []
        self.batches_create_kwargs: dict = {}
        self._output_lines_fn = output_lines_fn

        outer = self

        class _Files:
            def create(self, *, file, purpose):
                _name, buf, _ctype = file
                outer.uploaded_lines = [json.loads(l) for l in
                                        buf.read().decode().splitlines() if l.strip()]
                return types.SimpleNamespace(id="file-abc")

            def content(self, file_id):
                return _FakeFileContent(outer._output_lines_fn(outer.uploaded_lines))

        class _Batches:
            def create(self, *, input_file_id, endpoint, completion_window):
                outer.batches_create_kwargs = dict(
                    input_file_id=input_file_id, endpoint=endpoint,
                    completion_window=completion_window)
                return _FakeBatch("batch-1", "completed", output_file_id="file-out")

            def retrieve(self, batch_id):
                return _FakeBatch("batch-1", "completed", output_file_id="file-out")

        self.files = _Files()
        self.batches = _Batches()


def _ok_output(uploaded_lines):
    lines = []
    for req in uploaded_lines:
        lines.append(json.dumps({
            "custom_id": req["custom_id"],
            "response": {
                "status_code": 200,
                "body": {
                    "choices": [{"message": {"content": f"reply-for-{req['custom_id']}"},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            },
            "error": None,
        }))
    return "\n".join(lines)


def _make_azure_client(monkeypatch, output_lines_fn=_ok_output, **kwargs):
    fake_sdk_holder = {}

    def _factory(**sdk_kwargs):
        sdk = _FakeAzureOpenAISDK(output_lines_fn, **sdk_kwargs)
        fake_sdk_holder["sdk"] = sdk
        return sdk

    monkeypatch.setattr("openai.AzureOpenAI", _factory)
    client = AzureOpenAIClient(
        deployment="gpt-4o-deployment",
        api_version="2024-12-01-preview",
        azure_endpoint="https://chail-mbirbsgp-eastus2.cognitiveservices.azure.com/",
        **kwargs,
    )
    return client, fake_sdk_holder


# --------------------------------------------------------------------------- #
# Batch path
# --------------------------------------------------------------------------- #
def test_batch_url_is_azure_form_not_openai_form():
    assert AzureOpenAIClient._BATCH_URL == "/chat/completions"


def test_complete_batch_maps_one_response_per_custom_id(monkeypatch, azure_env, tmp_path,
                                                        monkeypatch_time=None):
    client, holder = _make_azure_client(monkeypatch)
    monkeypatch.setattr("time.sleep", lambda *_a, **_k: None)   # skip the poll_interval wait
    items = [("cid-1", _bundle("a")), ("cid-2", _bundle("b")), ("cid-3", _bundle("c"))]

    results = client.complete_batch(items, temperature=0.0, max_tokens=64, seed=7)

    assert set(results.keys()) == {"cid-1", "cid-2", "cid-3"}
    for cid, _b in items:
        assert results[cid].text == f"reply-for-{cid}"
        assert results[cid].stop_reason == "stop"
    # the batch job used the Azure endpoint shape, not OpenAI's "/v1/..."
    sdk = holder["sdk"]
    assert sdk.batches_create_kwargs["endpoint"] == "/chat/completions"
    for line in sdk.uploaded_lines:
        assert line["url"] == "/chat/completions"
        assert line["body"]["model"] == "gpt-4o-deployment"   # deployment name, not a model id


def test_complete_batch_recovers_failed_item_via_sync_fallback(monkeypatch, azure_env):
    """One item errors inside the batch (Azure-style per-line error, e.g. an
    unsupported param for this deployment) -- the per-item recovery hook retries it
    synchronously and the caller still gets a full result set."""
    calls = {"n": 0}

    def _erroring_output(uploaded_lines):
        lines = []
        for i, req in enumerate(uploaded_lines):
            cid = req["custom_id"]
            if i == 0:
                lines.append(json.dumps({
                    "custom_id": cid, "response": None,
                    "error": {"code": "BadRequest",
                             "message": "Unsupported parameter: 'temperature' is not "
                                        "supported with this model."},
                }))
            else:
                lines.append(json.dumps({
                    "custom_id": cid,
                    "response": {"status_code": 200, "body": {
                        "choices": [{"message": {"content": f"reply-for-{cid}"},
                                    "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5}}},
                    "error": None,
                }))
        return "\n".join(lines)

    client, holder = _make_azure_client(monkeypatch, output_lines_fn=_erroring_output)
    monkeypatch.setattr("time.sleep", lambda *_a, **_k: None)

    def _fake_create(**kwargs):
        calls["n"] += 1
        assert "temperature" not in kwargs   # recovery must have dropped it
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content="recovered-reply"),
                finish_reason="stop")],
            usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1,
                                        prompt_tokens_details=None))

    client.client.chat = types.SimpleNamespace(
        completions=types.SimpleNamespace(create=_fake_create))

    items = [("cid-bad", _bundle("a")), ("cid-good", _bundle("b"))]
    results = client.complete_batch(items, temperature=0.0, max_tokens=64, seed=7)

    assert results["cid-good"].text == "reply-for-cid-good"
    assert results["cid-bad"].text == "recovered-reply"
    assert calls["n"] == 1   # exactly one sync recovery call for the one failed item


# --------------------------------------------------------------------------- #
# Sync fallback path (--no-batch)
# --------------------------------------------------------------------------- #
def test_sync_fallback_retries_on_429_then_succeeds(monkeypatch, azure_env):
    monkeypatch.setattr("openai.AzureOpenAI", lambda **_kw: types.SimpleNamespace())
    client = AzureOpenAIClient(
        deployment="gpt-4o-deployment", api_version="2024-12-01-preview",
        azure_endpoint="https://example.cognitiveservices.azure.com/",
        use_batch=False, max_retries=4, base_delay=0.001,
    )
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    attempts = {"n": 0}

    def _fake_create(**_kwargs):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise _http_error(RateLimitError, 429, "rate limited")
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content="ok-after-retry"),
                finish_reason="stop")],
            usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1,
                                        prompt_tokens_details=None))

    client.client.chat = types.SimpleNamespace(
        completions=types.SimpleNamespace(create=_fake_create))

    results = client.complete_batch([("cid-1", _bundle())], temperature=0.0, max_tokens=32)

    assert results["cid-1"].text == "ok-after-retry"
    assert attempts["n"] == 3
    assert len(sleeps) == 2   # backoff before attempt 2 and attempt 3


def test_sync_fallback_exhausts_retries_returns_error_item(monkeypatch, azure_env):
    monkeypatch.setattr("openai.AzureOpenAI", lambda **_kw: types.SimpleNamespace())
    client = AzureOpenAIClient(
        deployment="gpt-4o-deployment", api_version="2024-12-01-preview",
        azure_endpoint="https://example.cognitiveservices.azure.com/",
        use_batch=False, max_retries=2, base_delay=0.001,
    )
    monkeypatch.setattr("time.sleep", lambda *_a, **_k: None)

    def _always_429(**_kwargs):
        raise _http_error(RateLimitError, 429, "rate limited forever")

    client.client.chat = types.SimpleNamespace(
        completions=types.SimpleNamespace(create=_always_429))

    results = client.complete_batch([("cid-1", _bundle())], temperature=0.0, max_tokens=32)
    assert results["cid-1"].stop_reason == "error"
    assert results["cid-1"].text == ""


def test_sync_fallback_unsupported_param_drop_and_retry(monkeypatch, azure_env):
    """A deployment that rejects `temperature` outright -- caught, dropped, retried
    (without temperature), and the caller still gets a real response."""
    monkeypatch.setattr("openai.AzureOpenAI", lambda **_kw: types.SimpleNamespace())
    client = AzureOpenAIClient(
        deployment="o1-deployment", api_version="2024-12-01-preview",
        azure_endpoint="https://example.cognitiveservices.azure.com/",
        reasoning_effort=None,   # so temperature IS passed (classic-model kwargs shape)
        use_batch=False, max_retries=4, base_delay=0.001,
    )
    monkeypatch.setattr("time.sleep", lambda *_a, **_k: None)

    seen_kwargs: list[dict] = []

    def _fake_create(**kwargs):
        seen_kwargs.append(dict(kwargs))
        if "temperature" in kwargs:
            raise _http_error(BadRequestError, 400,
                              "Unsupported parameter: 'temperature' is not supported "
                              "with this model.")
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content="ok-without-temperature"),
                finish_reason="stop")],
            usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1,
                                        prompt_tokens_details=None))

    client.client.chat = types.SimpleNamespace(
        completions=types.SimpleNamespace(create=_fake_create))

    results = client.complete_batch([("cid-1", _bundle())], temperature=0.0, max_tokens=32)

    assert results["cid-1"].text == "ok-without-temperature"
    assert len(seen_kwargs) == 2
    assert "temperature" in seen_kwargs[0]
    assert "temperature" not in seen_kwargs[1]


def test_sync_fallback_unrecognized_bad_request_surfaces_as_error(monkeypatch, azure_env):
    """A BadRequestError whose message doesn't name a known param -> not retried as a
    param-drop; surfaced as an error item (never silently swallowed)."""
    monkeypatch.setattr("openai.AzureOpenAI", lambda **_kw: types.SimpleNamespace())
    client = AzureOpenAIClient(
        deployment="gpt-4o-deployment", api_version="2024-12-01-preview",
        azure_endpoint="https://example.cognitiveservices.azure.com/",
        use_batch=False, max_retries=3, base_delay=0.001,
    )
    monkeypatch.setattr("time.sleep", lambda *_a, **_k: None)
    calls = {"n": 0}

    def _fake_create(**_kwargs):
        calls["n"] += 1
        raise _http_error(BadRequestError, 400, "content management policy violation")

    client.client.chat = types.SimpleNamespace(
        completions=types.SimpleNamespace(create=_fake_create))

    results = client.complete_batch([("cid-1", _bundle())], temperature=0.0, max_tokens=32)
    assert results["cid-1"].stop_reason == "error"
    assert calls["n"] == 1   # no retry storm on an unrecognized 400


# --------------------------------------------------------------------------- #
# Reasoning-off params per deployment class (shared _build_kwargs, inherited)
# --------------------------------------------------------------------------- #
def test_reasoning_deployment_gets_reasoning_effort_and_max_completion_tokens(monkeypatch, azure_env):
    """gpt-5.1-class deployment: reasoning_effort + max_completion_tokens, NO
    temperature and NO plain max_tokens (Khang's live probe: gpt-5.1 400s on
    max_tokens; use max_completion_tokens instead)."""
    monkeypatch.setattr("openai.AzureOpenAI", lambda **_kw: types.SimpleNamespace())
    client = AzureOpenAIClient(
        deployment="gpt-5.1-deployment", api_version="2024-12-01-preview",
        azure_endpoint="https://example.cognitiveservices.azure.com/",
        reasoning_effort="minimal",   # default; the closest analog to no-think for gpt-5.1
    )
    kwargs = client._build_kwargs(_bundle(), max_tokens=64, seed=3, temperature=0.0)
    assert kwargs["reasoning_effort"] == "minimal"
    assert kwargs["max_completion_tokens"] == 64
    assert "max_tokens" not in kwargs
    assert "temperature" not in kwargs
    assert kwargs["model"] == "gpt-5.1-deployment"
    assert kwargs["response_format"] == {"type": "json_object"}
    assert kwargs["seed"] == 3


def test_classic_deployment_gets_temperature_and_max_tokens_not_reasoning_effort(monkeypatch, azure_env):
    """gpt-4o/gpt-4.1-class deployment: temperature + plain max_tokens, NO
    reasoning_effort and NO max_completion_tokens (Khang's live probe: this Azure API
    version 400s a classic deployment on max_completion_tokens)."""
    monkeypatch.setattr("openai.AzureOpenAI", lambda **_kw: types.SimpleNamespace())
    client = AzureOpenAIClient(
        deployment="gpt-4.1-deployment", api_version="2024-12-01-preview",
        azure_endpoint="https://example.cognitiveservices.azure.com/",
        reasoning_effort=None,   # "classic" sentinel from the CLI resolves to this
    )
    kwargs = client._build_kwargs(_bundle(), max_tokens=64, seed=3, temperature=0.0)
    assert "reasoning_effort" not in kwargs
    assert "max_completion_tokens" not in kwargs
    assert kwargs["max_tokens"] == 64
    assert kwargs["temperature"] == 0.0


def test_azure_reasoning_effort_default_is_minimal_not_none():
    """AzureOpenAIClient's OWN default differs from OpenAIClient's ('none') -- gpt-5.1
    is reasoning-native and may reject 'none' as an unsupported value; 'minimal' is
    the documented closest analog (class docstring caveat, not a bug)."""
    import inspect
    sig = inspect.signature(AzureOpenAIClient.__init__)
    assert sig.parameters["reasoning_effort"].default == "minimal"


# --------------------------------------------------------------------------- #
# Construction: api_key from env (never hardcoded), Entra ID fallback
# --------------------------------------------------------------------------- #
def test_api_key_path_used_when_env_set(monkeypatch):
    """AZURE_API_KEY present -> api-key auth (the default path); Entra ID is never
    touched (DefaultAzureCredential is NOT constructed)."""
    monkeypatch.setenv("AZURE_API_KEY", "test-key-not-real")
    seen = {}

    def _factory(**kwargs):
        seen.update(kwargs)
        return types.SimpleNamespace()

    monkeypatch.setattr("openai.AzureOpenAI", _factory)

    def _fail_if_called():
        raise AssertionError("Entra ID path should not be touched when AZURE_API_KEY is set")
    monkeypatch.setattr("llm.client._entra_id_token_provider", _fail_if_called)

    AzureOpenAIClient(
        deployment="gpt-4o-deployment", api_version="2024-12-01-preview",
        azure_endpoint="https://example.cognitiveservices.azure.com/",
    )
    assert seen["api_key"] == "test-key-not-real"
    assert "azure_ad_token_provider" not in seen


def test_entra_id_fallback_when_api_key_unset(monkeypatch):
    """AZURE_API_KEY unset/empty (Khang: some Azure resources are AD-only and 401 on
    a plain api-key) -> falls back to azure_ad_token_provider via
    DefaultAzureCredential, never raises."""
    monkeypatch.delenv("AZURE_API_KEY", raising=False)
    seen = {}

    def _factory(**kwargs):
        seen.update(kwargs)
        return types.SimpleNamespace()

    monkeypatch.setattr("openai.AzureOpenAI", _factory)
    sentinel_provider = object()
    monkeypatch.setattr("llm.client._entra_id_token_provider",
                        lambda: sentinel_provider)

    AzureOpenAIClient(
        deployment="gpt-4o-deployment", api_version="2024-12-01-preview",
        azure_endpoint="https://example.cognitiveservices.azure.com/",
    )
    assert "api_key" not in seen
    assert seen["azure_ad_token_provider"] is sentinel_provider


def test_entra_id_fallback_when_api_key_empty_string(monkeypatch):
    """An empty-string AZURE_API_KEY (e.g. set-but-blank in .env) is treated the same
    as unset -- falls back to Entra ID, not a blank api_key."""
    monkeypatch.setenv("AZURE_API_KEY", "")
    seen = {}
    monkeypatch.setattr("openai.AzureOpenAI", lambda **kw: (seen.update(kw), types.SimpleNamespace())[1])
    monkeypatch.setattr("llm.client._entra_id_token_provider", lambda: "token-provider")

    AzureOpenAIClient(
        deployment="gpt-4o-deployment", api_version="2024-12-01-preview",
        azure_endpoint="https://example.cognitiveservices.azure.com/",
    )
    assert "api_key" not in seen
    assert seen["azure_ad_token_provider"] == "token-provider"
