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

from .prompt import PromptBundle, to_anthropic_messages, to_openai_messages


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

    # OpenAI's batch-line "url" AND `batches.create(endpoint=...)` both use this exact
    # string. It's the OpenAI form ("/v1/..."); AzureOpenAIClient below overrides it to
    # the Azure Cognitive Services form ("/chat/completions", no "/v1" prefix) — the ONLY
    # endpoint-shape difference between the two batch APIs, so it's a class attribute
    # rather than a duplicated method.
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
        # Extension point (no-op here; AzureOpenAIClient overrides it): a batch item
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


# --------------------------------------------------------------------------- #
# Azure OpenAI backend
# --------------------------------------------------------------------------- #
_UNSUPPORTED_PARAM_RE = re.compile(
    r"Unsupported (?:value|parameter)s?[:\s]+['\"]?(\w+)['\"]?", re.IGNORECASE)


def _is_retryable_status(exc: BaseException) -> bool:
    """429 (rate limit) or 5xx (transient server error) -- both worth a backoff+retry.
    Covers both the typed `RateLimitError`/`InternalServerError` (caught by isinstance
    in `_call_with_retry`) and any other `APIStatusError` subclass with the same code."""
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and (status == 429 or status >= 500)


def _unsupported_param(message: str, kwargs: dict) -> Optional[str]:
    """Best-effort extraction of the rejected parameter name from a BadRequestError
    message (Azure/OpenAI phrase this as e.g. "Unsupported parameter: 'temperature' is
    not supported with this model." or "Unsupported value: 'seed' ..."). Only returns a
    name actually present in `kwargs` -- a message about an unrelated field never causes
    us to pop the wrong key, and an unrecognized message returns None (not retried as
    a param-drop; surfaced as a hard failure instead)."""
    m = _UNSUPPORTED_PARAM_RE.search(message)
    if m and m.group(1) in kwargs:
        return m.group(1)
    for key in ("temperature", "seed", "reasoning_effort", "max_completion_tokens",
               "max_tokens", "response_format"):
        if key in kwargs and key in message:
            return key
    return None


def _entra_id_token_provider():
    """Entra ID (Azure AD) auth fallback -- used when `AZURE_API_KEY` is unset/empty
    (some Azure Cognitive Services resources are AD-only and 401 on a plain api-key;
    Khang, 2026-07-15). Deferred import: `azure-identity` is a real dependency (see
    pyproject.toml) but this path is only exercised when api-key auth isn't in play,
    so importing it lazily keeps the api-key path free of any extra import cost."""
    from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    credential = DefaultAzureCredential()
    return get_bearer_token_provider(
        credential, "https://cognitiveservices.azure.com/.default")


class AzureOpenAIClient(OpenAIClient):
    """Azure OpenAI (Cognitive Services) backend -- BATCH-FIRST (Khang, 2026-07-15):
    Azure's Batch API needs a "Global-Batch" deployment type but is otherwise the SAME
    shape as `OpenAIClient`'s batch flow (files.create(purpose="batch") -> batches.create
    -> poll -> retrieve -> map custom_id), so this subclass reuses that flow almost
    unchanged (charter §6) -- overriding only:
      * client construction (`AzureOpenAI(api_version, azure_endpoint, api_key)` instead
        of `OpenAI(api_key)`),
      * `model=<deployment name>` (Azure's `model` field on each request is actually the
        deployment name, NOT an OpenAI model id -- `self.model` carries this throughout,
        including in `_build_kwargs`, inherited unchanged),
      * `_BATCH_URL` -- Azure's batch-line "url" and `batches.create(endpoint=...)` use
        `"/chat/completions"` (no `/v1` prefix), vs OpenAI's `"/v1/chat/completions"`.

    A synchronous fallback (bounded ThreadPoolExecutor, retry+backoff on 429/5xx) is
    available via `use_batch=False` -- for (a) a smoke run where batch's async latency
    isn't worth it, or (b) a Standard (non-batch) deployment that doesn't support the
    Batch API at all. The sync path also does unsupported-param drop-and-retry (some
    Azure deployments reject `temperature` or `seed` outright); the SAME drop-and-retry
    logic is reused to recover any individual item that fails inside a batch job
    (`_recover_failed_batch_items`), since a batch-level failure can be deployment-
    specific in exactly the same way.

    Reasoning-off + response_format=json_object + the no-think/greedy control, WITH ONE
    AZURE-SPECIFIC OVERRIDE of `_build_kwargs` (2026-07-15, Khang's live probe against
    the 3 deployed models -- gpt-4o, gpt-4.1, gpt-5.1):
      * classic deployments (`reasoning_effort=None`, e.g. gpt-4o/gpt-4.1): `temperature`
        + **`max_tokens`** (NOT `max_completion_tokens` -- this Azure API version
        (2024-12-01-preview) 400s a classic chat deployment on `max_completion_tokens`).
      * reasoning deployments (`reasoning_effort` set, e.g. gpt-5.1): `reasoning_effort`
        + **`max_completion_tokens`** (gpt-5.1 400s on plain `max_tokens`), no
        `temperature` (reasoning models don't take it).
      * Default `reasoning_effort="minimal"` (not OpenAIClient's `"none"` default) --
        gpt-5.1 is REASONING-NATIVE and may reject `"none"` as an unsupported value;
        `"minimal"` is the closest analog to the roster's no-think/greedy control, not a
        true reasoning-off switch. Documented caveat, not a bug -- pass
        `--azure-reasoning-effort classic` (-> `reasoning_effort=None`) for gpt-4o/
        gpt-4.1, leave the default for gpt-5.1. The deployment name (`--azure-
        deployment`) is what determines which class a given run needs; this client
        does not auto-detect it from the deployment string (that mapping lives with the
        caller, since Azure deployment names are arbitrary aliases the caller chose).

    Auth (2026-07-15, Khang): api-key is the DEFAULT path, read from the
    `AZURE_API_KEY` env var (same load-from-`code/.env` convention as
    `ANTHROPIC_API_KEY`/`OPENAI_API_KEY` -- see `load_env()` above; `probe.api_provider
    .make_api_client` calls it before constructing this client). If `AZURE_API_KEY` is
    unset/empty (some Azure resources are AD-only and 401 on a plain api-key), this
    falls back to Entra ID auth via `azure.identity.DefaultAzureCredential` +
    `get_bearer_token_provider(..., "https://cognitiveservices.azure.com/.default")`
    -- whatever `DefaultAzureCredential` finds configured (az login, managed identity,
    env-based service principal, ...). Only raises if NEITHER path is available.
    """

    _BATCH_URL = "/chat/completions"   # Azure form -- no "/v1" prefix

    def __init__(self, deployment: str, api_version: str, azure_endpoint: str,
                api_key: Optional[str] = None,
                reasoning_effort: Optional[str] = "minimal",
                use_batch: bool = True,
                max_workers: int = 8,
                max_retries: int = 6,
                base_delay: float = 1.0):
        from openai import AzureOpenAI
        self.model = deployment    # see class docstring: this is the DEPLOYMENT name.
        self.reasoning_effort = reasoning_effort
        self.use_batch = use_batch
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.base_delay = base_delay

        resolved_key = api_key or os.environ.get("AZURE_API_KEY")
        if resolved_key:
            self.client = AzureOpenAI(
                api_version=api_version,
                azure_endpoint=azure_endpoint,
                api_key=resolved_key,
            )
        else:
            self.client = AzureOpenAI(
                api_version=api_version,
                azure_endpoint=azure_endpoint,
                azure_ad_token_provider=_entra_id_token_provider(),
            )

    def _build_kwargs(self, bundle: PromptBundle, max_tokens: int, seed: int,
                      temperature: Optional[float]) -> dict:
        """OVERRIDES OpenAIClient's version (class docstring has the full rationale):
        classic deployments (gpt-4o/gpt-4.1, `reasoning_effort=None`) take `max_tokens`
        + `temperature`; reasoning deployments (gpt-5.1, `reasoning_effort` set) take
        `max_completion_tokens` + `reasoning_effort`, no `temperature` -- confirmed live
        against this Azure resource's 3 deployments (2024-12-01-preview)."""
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=to_openai_messages(bundle),
            seed=seed,
            response_format={"type": "json_object"},
        )
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens
            if temperature is not None:
                kwargs["temperature"] = temperature
        return kwargs

    def complete_batch(self, items: list[tuple[str, PromptBundle]], *,
                       temperature: Optional[float] = None,
                       max_tokens: int = 512,
                       seed: int = 0,
                       poll_interval: int = 30) -> dict[str, ModelResponse]:
        if not self.use_batch:
            return self._complete_batch_sync(items, temperature=temperature,
                                              max_tokens=max_tokens, seed=seed)
        return super().complete_batch(items, temperature=temperature,
                                      max_tokens=max_tokens, seed=seed,
                                      poll_interval=poll_interval)

    # ---- sync fallback: bounded concurrency + retry/backoff --------------- #
    def _complete_batch_sync(self, items: list[tuple[str, PromptBundle]], *,
                             temperature: Optional[float], max_tokens: int,
                             seed: int) -> dict[str, ModelResponse]:
        results: dict[str, ModelResponse] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._call_with_retry, bundle, temperature=temperature,
                           max_tokens=max_tokens, seed=seed): cid
                for cid, bundle in items
            }
            for fut in as_completed(futures):
                results[futures[fut]] = fut.result()
        return results

    def _call_with_retry(self, bundle: PromptBundle, *, temperature: Optional[float],
                         max_tokens: int, seed: int) -> ModelResponse:
        """One item, synchronous, with 429/5xx exponential backoff AND unsupported-
        param drop-and-retry. Never raises -- an exhausted-retries or unrecognized
        error becomes an error-tagged ModelResponse (stop_reason="error"), matching
        AnthropicClient's error-item convention, so a single bad item never kills the
        whole run."""
        from openai import BadRequestError, InternalServerError, RateLimitError
        kwargs = self._build_kwargs(bundle, max_tokens, seed, temperature)
        dropped: list[str] = []
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                return self._parse_completion(resp)
            except (RateLimitError, InternalServerError) as exc:
                if attempt == self.max_retries - 1:
                    return ModelResponse(text="", stop_reason="error", usage=None, raw=exc)
                delay = self.base_delay * (2 ** attempt) + random.uniform(0, 0.5)
                print(f"  [azure-sync] retryable error ({type(exc).__name__}); "
                     f"retry {attempt + 1}/{self.max_retries} in {delay:.1f}s", flush=True)
                time.sleep(delay)
            except BadRequestError as exc:
                param = _unsupported_param(str(exc), kwargs)
                if param is not None and param not in dropped:
                    dropped.append(param)
                    kwargs.pop(param, None)
                    print(f"  [azure-sync] deployment {self.model!r} rejected "
                         f"param {param!r}; dropping and retrying", flush=True)
                    continue
                return ModelResponse(text="", stop_reason="error", usage=None, raw=exc)
            except Exception as exc:                        # noqa: BLE001 -- last resort
                if _is_retryable_status(exc) and attempt < self.max_retries - 1:
                    delay = self.base_delay * (2 ** attempt) + random.uniform(0, 0.5)
                    print(f"  [azure-sync] retryable error ({type(exc).__name__}); "
                         f"retry {attempt + 1}/{self.max_retries} in {delay:.1f}s", flush=True)
                    time.sleep(delay)
                    continue
                return ModelResponse(text="", stop_reason="error", usage=None, raw=exc)
        return ModelResponse(text="", stop_reason="error", usage=None, raw=None)

    def _recover_failed_batch_items(self, error_cids: dict[str, str],
                                    items_by_cid: dict[str, PromptBundle], *,
                                    temperature: Optional[float], max_tokens: int,
                                    seed: int) -> dict[str, ModelResponse]:
        """A batch item can fail for a deployment-specific reason (e.g. an unsupported
        param) that resubmitting the WHOLE batch wouldn't fix. Retry just the failed
        items synchronously -- same drop-and-retry logic as the sync fallback path
        (`_call_with_retry`), since the root cause is the same class of error."""
        if not error_cids:
            return {}
        print(f"  [azure-batch] {len(error_cids)} item(s) failed in-batch; "
             f"retrying individually via sync fallback", flush=True)
        recovered: dict[str, ModelResponse] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._call_with_retry, items_by_cid[cid], temperature=temperature,
                           max_tokens=max_tokens, seed=seed): cid
                for cid in error_cids
            }
            for fut in as_completed(futures):
                recovered[futures[fut]] = fut.result()
        return recovered


# --------------------------------------------------------------------------- #
# Azure Anthropic (Claude) backend
# --------------------------------------------------------------------------- #
class AzureAnthropicClient(AnthropicClient):
    """Claude models served through the SAME Azure Cognitive Services resource as
    `AzureOpenAIClient` above, via Anthropic's native Messages API passthrough
    (Khang's live probe, 2026-07-15 -- confirmed HTTP 200 on a single `/v1/messages`
    call): `{endpoint}/anthropic/v1/messages`, auth is `x-api-key: $AZURE_API_KEY`
    (NOT `api-key` -- that 401s on this surface) or `Authorization: Bearer`. The
    Anthropic SDK sends `x-api-key` by default and appends `/v1/messages` to
    `base_url` itself, so constructing it with `base_url="{endpoint}/anthropic"` +
    `api_key=<AZURE_API_KEY>` hits the right path with no extra plumbing -- reuses
    `AnthropicClient.complete`/`_parse_message` UNCHANGED (only `__init__` and
    `complete_batch` differ).

    No reasoning-off toggle needed: Claude runs no-think by default on this project's
    roster (no extended-thinking param anywhere in `AnthropicClient`), unlike the
    OpenAI-compat surface's `reasoning_effort`.

    Batch API status UNVERIFIED (2026-07-15): whether this Azure passthrough exposes
    `/v1/messages/batches` has NOT been confirmed live -- only the single-call
    `/v1/messages` path was verified (HTTP 200). Defaults to `use_batch=False`
    (bounded-concurrency sync calls, retry+backoff on 429/5xx, mirroring
    `AzureOpenAIClient`'s sync fallback) until the Batches endpoint is confirmed;
    pass `use_batch=True` to try `AnthropicClient.complete_batch`'s real Messages
    Batches API once that's verified against this resource.

    Auth: api-key only (read from `AZURE_API_KEY`, same env var as the OpenAI-compat
    surface) -- Entra ID fallback is NOT wired here (the Anthropic SDK has no
    `azure_ad_token_provider`-equivalent construction path the way `AzureOpenAI`
    does); raises a clear error if the key is missing rather than silently trying
    something that can't work.
    """

    def __init__(self, deployment: str, azure_endpoint: str,
                api_key: Optional[str] = None,
                use_batch: bool = False,
                max_workers: int = 8,
                max_retries: int = 6,
                base_delay: float = 1.0,
                no_temperature: bool = False):
        from anthropic import Anthropic
        self.model = deployment
        self.no_temperature = no_temperature
        self.use_batch = use_batch
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.base_delay = base_delay
        resolved_key = api_key or os.environ.get("AZURE_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "AzureAnthropicClient requires AZURE_API_KEY (no Entra ID fallback on "
                "this surface -- see class docstring)."
            )
        self.client = Anthropic(
            base_url=azure_endpoint.rstrip("/") + "/anthropic",
            api_key=resolved_key,
        )

    def complete_batch(self, items: list[tuple[str, PromptBundle]], *,
                       temperature: float = 0.0,
                       max_tokens: int = 512,
                       poll_interval: int = 30) -> dict[str, ModelResponse]:
        if self.use_batch:
            return super().complete_batch(items, temperature=temperature,
                                          max_tokens=max_tokens,
                                          poll_interval=poll_interval)
        return self._complete_batch_sync(items, temperature=temperature,
                                         max_tokens=max_tokens)

    # ---- sync fallback: bounded concurrency + retry/backoff --------------- #
    def _complete_batch_sync(self, items: list[tuple[str, PromptBundle]], *,
                             temperature: float, max_tokens: int) -> dict[str, ModelResponse]:
        results: dict[str, ModelResponse] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._call_with_retry, bundle, temperature=temperature,
                           max_tokens=max_tokens): cid
                for cid, bundle in items
            }
            for fut in as_completed(futures):
                results[futures[fut]] = fut.result()
        return results

    def _call_with_retry(self, bundle: PromptBundle, *, temperature: float,
                         max_tokens: int) -> ModelResponse:
        """One item, synchronous, with 429/5xx exponential backoff. Never raises --
        an exhausted-retries error becomes an error-tagged ModelResponse
        (stop_reason="error"), matching the rest of this module's error-item
        convention, so a single bad item never kills the whole run."""
        for attempt in range(self.max_retries):
            try:
                return self.complete(bundle, temperature=temperature, max_tokens=max_tokens)
            except Exception as exc:                        # noqa: BLE001 -- last resort
                if _is_retryable_status(exc) and attempt < self.max_retries - 1:
                    delay = self.base_delay * (2 ** attempt) + random.uniform(0, 0.5)
                    print(f"  [azure-anthropic-sync] retryable error "
                         f"({type(exc).__name__}); retry {attempt + 1}/"
                         f"{self.max_retries} in {delay:.1f}s", flush=True)
                    time.sleep(delay)
                    continue
                return ModelResponse(text="", stop_reason="error", usage=None, raw=exc)
        return ModelResponse(text="", stop_reason="error", usage=None, raw=None)
