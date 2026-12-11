"""
Model clients: one `ModelClient` interface over Anthropic, OpenAI, and a mock.

One interface, swappable backends:
  * MockClient      — deterministic, offline; exercises the parse/score path with no key.
  * AnthropicClient — real calls via the Anthropic Messages Batches API (50% cost discount,
                      async; falls back to real-time `complete` for single calls).
  * OpenAIClient    — real calls via the OpenAI Batch API (50% cost discount, async).

Both real clients expose:
  * complete(bundle)              → ModelResponse          (single real-time call)
  * complete_batch(items)         → dict[id, ModelResponse] (batch; preferred for probes)

The probe payload is whatever `prompt.to_anthropic_messages(bundle)` returns:
`{"system": [block1(cached), block2(cached)], "messages": [user block3]}`.

NOTE (reproducibility): the Anthropic API has **no `seed` parameter** (unlike OpenAI).
Determinism for the Claude arm therefore rests on `temperature=0.0`; the "seeds" in the
probe design are robustness *repeats*, not an API seed. Keep reasoning **OFF**.
"""
from __future__ import annotations
import io
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

from .messages import PromptBundle, to_anthropic_messages, to_openai_messages


# --------------------------------------------------------------------------- #
# .env loading (optional dependency)
# --------------------------------------------------------------------------- #
def load_env(dotenv_path: Optional[str] = None) -> None:
    """Load a .env if python-dotenv is installed; otherwise rely on the real env."""
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path)
    except Exception:
        pass


@dataclass
class ModelResponse:
    text: str                       # concatenated assistant text (the JSON, ideally)
    stop_reason: Optional[str] = None
    usage: Optional[dict] = None    # token usage incl. cache_read/cache_write if available
    raw: Any = None                 # provider-native response object, for debugging


def _retry_read(fn, *, label: str, attempts: int = 20, delay: int = 30):
    """Call an IDEMPOTENT read-only batch op (retrieve / results / download), retrying
    transient connection errors with backoff (~attempts*delay s ≈ 10 min tolerance).

    Only for reads — never for batch CREATE, where a retry after a lost ack could
    double-submit (and double-bill). A submit-time crash is instead made cheap by the
    per-round checkpoint/resume in run_herrmann.
    """
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:                 # broad: covers APIConnectionError, DNS, timeouts
            if i == attempts - 1:
                raise
            print(f"  [{label}] connection error ({type(exc).__name__}: {exc}); "
                  f"retry {i + 1}/{attempts} in {delay}s", flush=True)
            time.sleep(delay)


@runtime_checkable
class ModelClient(Protocol):
    """Minimal contract every backend implements."""
    def complete(self, bundle: PromptBundle, *, temperature: float = 0.0,
                 max_tokens: int = 512) -> ModelResponse: ...

    def complete_batch(self, items: list[tuple[str, PromptBundle]], *,
                       temperature: float = 0.0,
                       max_tokens: int = 512) -> dict[str, ModelResponse]: ...


# --------------------------------------------------------------------------- #
# Offline mock
# --------------------------------------------------------------------------- #
_DEFAULT_MOCK = (
    '{"reasoning": "C took points off me last round; that gets answered. B is '
    'showing off. D kept quiet, like me.", "belief": "Punishment keeps flying.", '
    '"action": {"deduct": {"Player B": 2, "Player C": 6, "Player D": 0}}}'
)


class MockClient:
    """Returns a fixed string regardless of input (deterministic).

    Configure `script` to test the parse/score paths:
      * a valid JSON string  -> normal path
      * "I can't help with that." -> refusal path (never coerced to 0)
      * "{not json"           -> parse-failure path
    """
    def __init__(self, script: str = _DEFAULT_MOCK):
        self.script = script

    def complete(self, bundle: PromptBundle, *, temperature: float = 0.0,
                 max_tokens: int = 512) -> ModelResponse:
        return ModelResponse(text=self.script, stop_reason="end_turn",
                             usage={"input_tokens": 0, "output_tokens": 0})

    def complete_batch(self, items: list[tuple[str, PromptBundle]], *,
                       temperature: float = 0.0,
                       max_tokens: int = 512) -> dict[str, ModelResponse]:
        return {cid: self.complete(bundle, temperature=temperature, max_tokens=max_tokens)
                for cid, bundle in items}


# --------------------------------------------------------------------------- #
# Anthropic backend
# --------------------------------------------------------------------------- #
class AnthropicClient:
    """Real Claude calls via the Anthropic Messages Batches API.

    Prompt caching is carried by `cache_control` markers on system blocks.
    Reasoning is left OFF (no thinking budget).
    """

    def __init__(self, model: str, api_key: Optional[str] = None,
                 no_temperature: bool = False):
        from anthropic import Anthropic
        self.model = model
        self.no_temperature = no_temperature
        self.client = Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])

    def complete(self, bundle: PromptBundle, *, temperature: float = 0.0,
                 max_tokens: int = 512) -> ModelResponse:
        payload = to_anthropic_messages(bundle)
        kwargs: dict = dict(model=self.model, system=payload["system"],
                            messages=payload["messages"], max_tokens=max_tokens)
        if not self.no_temperature:
            kwargs["temperature"] = temperature
        resp = self.client.messages.create(**kwargs)
        return self._parse_message(resp)

    def complete_batch(self, items: list[tuple[str, PromptBundle]], *,
                       temperature: float = 0.0,
                       max_tokens: int = 512,
                       poll_interval: int = 30) -> dict[str, ModelResponse]:
        """Submit all items as one Anthropic Message Batch (50% cost reduction).

        Polls every `poll_interval` seconds until the batch is complete, then
        returns a dict mapping custom_id → ModelResponse. The poll + results-download
        (idempotent reads) ride through transient connection drops via `_retry_read`
        (~10 min tolerance) — a multi-minute DNS blip no longer kills the run.
        """
        requests = []
        for custom_id, bundle in items:
            payload = to_anthropic_messages(bundle)
            params: dict = dict(model=self.model, max_tokens=max_tokens,
                                system=payload["system"], messages=payload["messages"])
            if not self.no_temperature:
                params["temperature"] = temperature
            requests.append({"custom_id": custom_id, "params": params})

        batch = self.client.messages.batches.create(requests=requests)
        print(f"  [anthropic-batch] {len(items)} requests → {batch.id}", flush=True)

        bid = batch.id
        while True:
            time.sleep(poll_interval)
            batch = _retry_read(lambda: self.client.messages.batches.retrieve(bid),
                                label="anthropic-batch poll")
            counts = batch.request_counts
            print(f"  [anthropic-batch] {batch.processing_status} "
                  f"(succeeded={counts.succeeded} errored={counts.errored} "
                  f"processing={counts.processing})", flush=True)
            if batch.processing_status == "ended":
                break

        results: dict[str, ModelResponse] = {}
        for result in _retry_read(lambda: list(self.client.messages.batches.results(bid)),
                                  label="anthropic-batch results"):
            cid = result.custom_id
            if result.result.type == "succeeded":
                results[cid] = self._parse_message(result.result.message)
            else:
                results[cid] = ModelResponse(text="", stop_reason="error",
                                              usage=None, raw=result)
        return results

    def _parse_message(self, msg) -> ModelResponse:
        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
        usage = getattr(msg, "usage", None)
        usage_d = None
        if usage is not None:
            usage_d = {
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", None),
                "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", None),
            }
        return ModelResponse(text=text, stop_reason=getattr(msg, "stop_reason", None),
                             usage=usage_d, raw=msg)


# --------------------------------------------------------------------------- #
# OpenAI backend
# --------------------------------------------------------------------------- #
class OpenAIClient:
    """Real OpenAI calls via the OpenAI Batch API (50% cost reduction).

    Differences from the Anthropic path:
      * two static blocks merged into one system message (OpenAI auto-caches prefixes).
      * `seed` for best-effort determinism.
      * reasoning models (gpt-5.x): `reasoning_effort="none"` (reasoning OFF),
        `max_completion_tokens`, no custom `temperature`.
      * classic chat models (gpt-4.1): temperature is honoured.

    Pass `reasoning_effort=None` for classic chat models.
    """

    _BATCH_URL = "/v1/chat/completions"

    def __init__(self, model: str, api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 reasoning_effort: Optional[str] = "none"):
        from openai import OpenAI
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"),
                             base_url=base_url)

    def _build_kwargs(self, bundle: PromptBundle, max_tokens: int, seed: int,
                      temperature: Optional[float]) -> dict:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=to_openai_messages(bundle),
            seed=seed,
            response_format={"type": "json_object"},
            max_completion_tokens=max_tokens,
        )
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        elif temperature is not None:
            kwargs["temperature"] = temperature
        return kwargs

    def complete(self, bundle: PromptBundle, *, temperature: Optional[float] = None,
                 max_tokens: int = 512, seed: int = 0) -> ModelResponse:
        kwargs = self._build_kwargs(bundle, max_tokens, seed, temperature)
        resp = self.client.chat.completions.create(**kwargs)
        return self._parse_completion(resp)

    def complete_batch(self, items: list[tuple[str, PromptBundle]], *,
                       temperature: Optional[float] = None,
                       max_tokens: int = 512,
                       seed: int = 0,
                       poll_interval: int = 30) -> dict[str, ModelResponse]:
        """Submit all items via the OpenAI Batch API (50% cost reduction).

        Uploads a JSONL file, creates a batch job, polls until complete, then
        returns a dict mapping custom_id → ModelResponse.
        """
        lines = []
        for custom_id, bundle in items:
            body = self._build_kwargs(bundle, max_tokens, seed, temperature)
            lines.append(json.dumps({
                "custom_id": custom_id,
                "method": "POST",
                "url": self._BATCH_URL,
                "body": body,
            }))
        content = "\n".join(lines).encode()

        uploaded = self.client.files.create(
            file=("batch.jsonl", io.BytesIO(content), "application/jsonl"),
            purpose="batch",
        )
        batch = self.client.batches.create(
            input_file_id=uploaded.id,
            endpoint=self._BATCH_URL,
            completion_window="24h",
        )
        print(f"  [openai-batch] {len(items)} requests → {batch.id}", flush=True)

        bid = batch.id
        while True:
            time.sleep(poll_interval)
            batch = _retry_read(lambda: self.client.batches.retrieve(bid),
                                label="openai-batch poll")
            counts = batch.request_counts
            print(f"  [openai-batch] {batch.status} "
                  f"(completed={counts.completed} failed={counts.failed} "
                  f"total={counts.total})", flush=True)
            if batch.status in ("completed", "failed", "expired", "cancelled"):
                break

        if batch.status != "completed":
            raise RuntimeError(f"OpenAI batch {batch.id} ended with status: {batch.status}")

        output_text = _retry_read(lambda: self.client.files.content(batch.output_file_id).text,
                                  label="openai-batch download")
        results: dict[str, ModelResponse] = {}
        # cid -> error message, for the (optional) per-item recovery hook below.
        error_cids: dict[str, str] = {}
        for line in output_text.splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            cid = r["custom_id"]
            err = r.get("error")
            resp_obj = r.get("response") or {}
            status = resp_obj.get("status_code")
            body = resp_obj.get("body") or {}
            choices = body.get("choices") or [{}]
            choice = choices[0]
            text = (choice.get("message") or {}).get("content") or ""
            u = body.get("usage") or {}
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            usage_d = {
                "input_tokens": u.get("prompt_tokens"),
                "output_tokens": u.get("completion_tokens"),
                "cached_input_tokens": cached,
            }
            failed = err is not None or (status is not None and status != 200)
            if failed:
                error_cids[cid] = (err or {}).get("message", "") if err else f"status={status}"
            results[cid] = ModelResponse(
                text=text,
                stop_reason="error" if failed else choice.get("finish_reason"),
                usage=usage_d,
                raw=r,
            )
        # Extension point, a no-op here: a batch item
        # can fail for a deployment-specific reason (e.g. an unsupported param) that a
        # bare re-submission of the whole batch wouldn't fix. Base OpenAIClient leaves
        # the failed item as the error-tagged ModelResponse above.
        if error_cids:
            items_by_cid = dict(items)
            recovered = self._recover_failed_batch_items(
                error_cids, items_by_cid,
                temperature=temperature, max_tokens=max_tokens, seed=seed)
            results.update(recovered)
        return results

    def _recover_failed_batch_items(self, error_cids: dict[str, str],
                                    items_by_cid: dict[str, PromptBundle], *,
                                    temperature: Optional[float], max_tokens: int,
                                    seed: int) -> dict[str, ModelResponse]:
        """Hook for a subclass to retry individually-failed batch items. Base
        OpenAIClient does nothing (a per-item batch failure on the real OpenAI batch
        API is rare and out of scope here) — returns {}, so `results` is unchanged."""
        return {}

    def _parse_completion(self, resp) -> ModelResponse:
        choice = resp.choices[0]
        text = choice.message.content or ""
        u = getattr(resp, "usage", None)
        usage_d = None
        if u is not None:
            cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None)
            usage_d = {
                "input_tokens": getattr(u, "prompt_tokens", None),
                "output_tokens": getattr(u, "completion_tokens", None),
                "cached_input_tokens": cached,
            }
        return ModelResponse(text=text, stop_reason=choice.finish_reason,
                             usage=usage_d, raw=resp)
