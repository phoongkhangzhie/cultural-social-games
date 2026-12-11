"""
The Client seam for multi-turn games (methodology/games-engine-architecture.md
Section 2.4, migration Step 1).

`VLLMServerClient` MOVED VERBATIM from `probe/vllm_server_client.py`
(migration Step 1; the shim there has since been removed, migration Step 6 --
`games.client` is the only import path now). New here: the `Client` Protocol
(Section 2.4) both this client and `games/tests/scripted_client.py::ScriptedClient`
satisfy structurally.

Real-time HTTP client for a vLLM OpenAI-compatible SERVER (`vllm serve <model>`
/ `python -m vllm.entrypoints.openai.api_server`) -- build-spec Section 1: the
multi-turn transport talks to a running SERVER over HTTP, not the offline
in-process `VLLMBatchClient` engine (`probe/vllm_backend.py`) and not the
OpenAI/Azure BATCH API (a self-hosted vLLM server has no `/v1/batches`
endpoint).

Reuses the `openai` SDK's client construction (same shape as
`llm.client.OpenAIClient`) pointed at the server's own base_url
(`http://localhost:<port>/v1`); the server's OWN continuous batching + prefix
caching handle GPU-side concurrency (`--enable-prefix-caching` at launch), so
this client just issues concurrent real-time `/v1/chat/completions` calls
(bounded ThreadPoolExecutor) -- NOT a batch-API submit/poll cycle.

Exposes BOTH:
  * `complete_batch` (bundle-mode, `llm.prompt.PromptBundle`) -- so this client is
    a drop-in for the existing single-shot call sites too.
  * `complete_conversation_batch` (conversation-mode, `games.engine.Conversation`)
    -- the new seam `games.engine.step_batch` drives for the multi-turn games.

API seam (Anthropic/OpenAI/Azure `complete_conversation_batch`) -- PARKED, not
built here (architecture.md Section 2.4, OQ-D): the run target is local vLLM;
adding it is a small, isolated extension when a hosted-API multi-turn run is
actually scheduled.
"""
from __future__ import annotations
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Protocol, runtime_checkable

from llm.client import ModelResponse
from llm.prompt import PromptBundle, to_openai_messages
from llm.run_config import RunConfig, effective_max_tokens, extra_body_for
from llm.vllm_backend import (
    VLLMBatchClient, _env, fold_system_messages, _ReasoningRequestStub,
    _extract_gptoss_content, _GPTOSS_PARSER_NAME,
)

from .engine import Conversation, conversation_to_openai_messages

# Neutral default policy: no thinking-off, no system-fold, plain content-only
# extraction, no extra_body at all -- byte-identical to this client's pre-RUN-CONFIG
# behavior. Used when a caller constructs `VLLMServerClient` without a `run_config`
# (back-compat, e.g. a hermetic test using a placeholder model name outside the
# RUN-CONFIG roster). Real callers look up the real policy via
# `games.run_config.get_run_config(model_name)` and pass it in explicitly -- the
# policy is INJECTED here, never auto-resolved/hardcoded inside the transport.
_NEUTRAL_RUN_CONFIG = RunConfig(family="_none")


@runtime_checkable
class Client(Protocol):
    """The seam every game + transport goes through (architecture.md Section 2.4)."""
    def complete_conversation_batch(
        self, items: list[tuple[str, Conversation]], *,
        temperature: float = 0.0, max_tokens: int = 1024) -> dict[str, Any]: ...


class VLLMServerClient:
    """Talks to ONE already-running vLLM server. Construct with the server's
    base_url (e.g. "http://localhost:8000/v1"). `api_key` is ignored by vLLM's
    server (any non-empty string is accepted) but required by the OpenAI SDK's
    constructor -- default "EMPTY" matches vLLM's own documented convention."""

    def __init__(self, model: str, base_url: str, *, api_key: str = "EMPTY",
                max_workers: int = 32, max_retries: int = 5, base_delay: float = 1.0,
                run_config: "RunConfig | None" = None):
        from openai import OpenAI
        self.model = model
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        # RUN-CONFIG policy (2026-07-16, per-family thinking/system-fold/output-channel --
        # methodology/thinking-mode-policy.md). INJECTED by the caller (defaults to a no-op
        # policy, not auto-resolved from `model`, so this constructor stays usable with any
        # placeholder model name -- see `_NEUTRAL_RUN_CONFIG` above).
        self.run_config = run_config or _NEUTRAL_RUN_CONFIG

    def _call(self, messages: list[dict], *, temperature: float,
             max_tokens: int) -> ModelResponse:
        from openai import APIConnectionError, APIStatusError
        if self.run_config.system_fold:
            messages = fold_system_messages(messages)
        # min_max_tokens floor (2026-07-22, falcon-h1r-7b dry-run fix, D-090): a family
        # whose reasoning trace can't be disabled/minimized any other way needs a bigger
        # generation budget than the call site's own default -- ONE choke point
        # (`_call` is what every one of this client's three public methods routes
        # through) so the floor applies regardless of which game/call-site invoked it.
        # A complete no-op for every family whose `min_max_tokens` is unset.
        max_tokens = effective_max_tokens(self.run_config, max_tokens)
        extra_body = extra_body_for(self.run_config) or None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages,
                    temperature=temperature, max_tokens=max_tokens,
                    extra_body=extra_body,
                )
                return self._parse(resp)
            except (APIConnectionError, APIStatusError) as exc:
                if attempt == self.max_retries - 1:
                    return ModelResponse(text="", stop_reason="error", usage=None, raw=exc)
                delay = self.base_delay * (2 ** attempt) + random.uniform(0, 0.5)
                time.sleep(delay)
        return ModelResponse(text="", stop_reason="error", usage=None, raw=None)

    def _parse(self, resp) -> ModelResponse:
        choice = resp.choices[0]
        text = choice.message.content or ""
        # output_channel policy (methodology/thinking-mode-policy.md):
        #   "content"/"final" -- content IS the answer; NEVER fall back to reasoning_content
        #   even if empty -- an empty final answer is a real failure to surface (this matters
        #   most for gpt-oss's harmony final channel: silently substituting the analysis text
        #   would mislabel chain-of-thought as the model's actual decision).
        #   "content_with_reasoning_fallback" -- Group-C risk (gemma-4): the answer can land
        #   in reasoning_content instead of content under a reasoning-parser; mirrors the
        #   existing fold-in in probe/vllm_backend.py::_map_outputs.
        if not text and self.run_config.output_channel == "content_with_reasoning_fallback":
            reasoning = getattr(choice.message, "reasoning_content", None)
            if reasoning:
                text = reasoning
        u = getattr(resp, "usage", None)
        usage_d = None
        if u is not None:
            usage_d = {"input_tokens": getattr(u, "prompt_tokens", None),
                      "output_tokens": getattr(u, "completion_tokens", None)}
        return ModelResponse(text=text, stop_reason=choice.finish_reason,
                             usage=usage_d, raw=resp)

    # ---- conversation-mode (the multi-turn seam) --------------------------- #
    def complete_conversation_batch(self, items: list[tuple[str, Conversation]], *,
                                    temperature: float = 0.0,
                                    max_tokens: int = 1024) -> dict[str, ModelResponse]:
        """One concurrent real-time chat-completion request per conversation-so-far;
        the server's continuous batching does the actual GPU-side batching.

        Per-item failure isolation (logging-hardening change C): `self._call`
        already catches the two API-level exception classes it retries on
        (`APIConnectionError`/`APIStatusError`), but anything else escaping a
        worker (e.g. a bug in `_parse` hitting an unexpected response shape)
        would otherwise propagate out of `fut.result()` and kill this WHOLE
        batch -- taking every other item's in-memory result down with it, even
        though they already succeeded. Wrapping per-item turns that into one
        error `ModelResponse` for the failing cid only."""
        results: dict[str, ModelResponse] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._call, conversation_to_openai_messages(convo),
                           temperature=temperature, max_tokens=max_tokens): cid
                for cid, convo in items
            }
            for fut in as_completed(futures):
                cid = futures[fut]
                try:
                    results[cid] = fut.result()
                except Exception as exc:
                    results[cid] = ModelResponse(text="", stop_reason="error", usage=None, raw=exc)
        return results

    # ---- bundle-mode (single-shot drop-in, for parity with OpenAIClient) --- #
    def complete_batch(self, items: list[tuple[str, PromptBundle]], *,
                       temperature: float = 0.0,
                       max_tokens: int = 512) -> dict[str, ModelResponse]:
        """Same per-item isolation as `complete_conversation_batch` -- see there."""
        results: dict[str, ModelResponse] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._call, to_openai_messages(bundle),
                           temperature=temperature, max_tokens=max_tokens): cid
                for cid, bundle in items
            }
            for fut in as_completed(futures):
                cid = futures[fut]
                try:
                    results[cid] = fut.result()
                except Exception as exc:
                    results[cid] = ModelResponse(text="", stop_reason="error", usage=None, raw=exc)
        return results

    def complete(self, bundle: PromptBundle, *, temperature: float = 0.0,
                max_tokens: int = 512) -> ModelResponse:
        return self._call(to_openai_messages(bundle), temperature=temperature,
                          max_tokens=max_tokens)


def _reasoning_parser_from_serve_flags(cfg: RunConfig) -> "str | None":
    """Pull the `--reasoning-parser <name>` value out of a RunConfig's
    `serve_flags` (the `vllm serve` CLI flags) -- offline `vllm.LLM(...)`
    takes the same parser name as a constructor kwarg (`reasoning_parser=`),
    so this is how VLLMOfflineClient reuses ONE registry entry for both
    transports instead of a second reasoning-parser mapping."""
    flags = cfg.serve_flags
    for i, flag in enumerate(flags):
        if flag == "--reasoning-parser" and i + 1 < len(flags):
            return flags[i + 1]
    return None


def _max_num_batched_tokens_from_serve_flags(cfg: RunConfig) -> "int | None":
    """Pull the `--max-num-batched-tokens <n>` value out of a RunConfig's
    `serve_flags` (`vllm serve`'s scheduler-config CLI flag) -- offline
    `vllm.LLM(...)` takes the same knob as a constructor kwarg
    (`max_num_batched_tokens=`), so this is the OFFLINE-path counterpart to
    `_reasoning_parser_from_serve_flags`: ONE source of truth
    (`probe/run_config.py`'s `_MODEL_SERVE_FLAG_OVERRIDES`, keyed by exact
    model name -- currently only gemma-4-31b-it) feeds BOTH transports,
    instead of a second per-backend mapping that could silently drift.
    `None` for every model whose `serve_flags` carries no such flag (every
    model except gemma-4-31b-it as of this writing) -- `VLLMBatchClient`
    treats `None` as a complete no-op (vLLM's own scheduler default applies,
    byte-identical to before this knob existed)."""
    flags = cfg.serve_flags
    for i, flag in enumerate(flags):
        if flag == "--max-num-batched-tokens" and i + 1 < len(flags):
            return int(flags[i + 1])
    return None


def _reasoning_parser_plugin_from_serve_flags(cfg: RunConfig) -> "str | None":
    """Same extraction as `_reasoning_parser_from_serve_flags`, for the
    `--reasoning-parser-plugin <file>` flag (2026-07-19, offline-plugin fix).
    Only families that need a custom parser plugin (nemotron3nano's
    "nano_v3") carry this flag in `serve_flags`; every other family's
    `serve_flags` has no `--reasoning-parser-plugin` entry, so this returns
    None and `VLLMOfflineClient` never touches vLLM's plugin-loading path --
    the gate this task requires."""
    flags = cfg.serve_flags
    for i, flag in enumerate(flags):
        if flag == "--reasoning-parser-plugin" and i + 1 < len(flags):
            return flags[i + 1]
    return None


# Concurrency ceiling default (2026-07-19, Khang's spec refinement): the SERVER
# path is bottlenecked at 32 concurrent requests (VLLMServerClient's
# ThreadPoolExecutor `max_workers=32`), far below GPU capacity. The offline
# engine has no such artificial cap -- `max_num_seqs` is vLLM's own scheduler
# concurrency knob, and vLLM's OWN default (256) is still conservative for a
# dedicated single-model job. 512 is a large concurrency unlock -- much of the
# offline path's expected speedup -- and it's a SAFE ceiling, not a hard
# commitment: vLLM bounds actual concurrency by available KV cache (preempts/
# recomputes rather than OOMing), so 512 never forces more in-flight requests
# than the GPU can hold. The env knob (VLLM_MAX_NUM_SEQS, already read by
# VLLMBatchClient) lets a launch dial this down for a big-model x long-context
# combination that shows KV thrashing (e.g. the 70Bs at herrmann's
# max_model_len=28672, 2026-07-20 -- raised from 16384 to fix the rich-persona
# context-overflow regression, see run_full.py's GAME_MAX_MODEL_LEN_DEFAULTS
# comment; concurrency headroom on H200 tp2 drops from ~21 to ~12 sequences
# at the new value, still feasible, just lower throughput -- VLLM_MAX_NUM_SEQS
# is the knob to use if that tier needs dialing down further).
_DEFAULT_OFFLINE_MAX_NUM_SEQS = 512


class VLLMOfflineClient:
    """In-process vLLM engine, constructed ONCE and reused across every
    `complete_conversation_batch` call (Herrmann calls it ~20x/run) -- the
    OFFLINE counterpart to `VLLMServerClient`: eliminates the `vllm serve`
    subprocess, `wait_ready`'s readiness timeout, port allocation, and the
    ~422K localhost POSTs per game for the multi-turn games' transport seam.

    Wraps `VLLMBatchClient` (`probe/vllm_backend.py`) for the actual engine
    construction (tensor-parallel/dtype/max-model-len/guided-decoding knobs
    all already live there -- reuse, not a second `vllm.LLM(...)` builder),
    and applies the SAME RUN-CONFIG transforms `VLLMServerClient` applies
    (`system_fold` / `thinking_off` / `reasoning_effort` / `output_channel`)
    so a `--backend offline` run is behaviorally equivalent to `--backend
    server` for any roster model -- this is an ENGINEERING optimization, not
    a science change (build brief: additive, flag-gated, default unchanged).

    `output_channel` parity (mirrors `VLLMServerClient._parse` exactly):
      * "content" (default)                    -- never fall back to reasoning_content.
      * "content_with_reasoning_fallback"       -- gemma-4: empty content folds in
                                                   reasoning_content (same fold-in as
                                                   `llm.vllm_backend._map_outputs`).
      * "final"                                 -- gpt-oss harmony: NEVER fall back,
                                                   an empty final answer is a real
                                                   failure to surface.

    `reasoning_effort` (gpt-oss) is threaded as a `chat_template_kwargs` key on the
    offline `llm.chat(...)` call -- the offline-API equivalent of the server's
    top-level `extra_body={"reasoning_effort": ...}` (vLLM's OpenAI-compatible server
    and its offline `LLM.chat` both resolve per-request chat-template knobs through
    the model's chat template; `chat_template_kwargs` is the offline entry point for
    every such knob, `enable_thinking` included). This mapping is UNVERIFIED against
    a live gpt-oss offline run (gpt-oss is Group-C risky and out of this task's
    scope) -- flagged here for whoever first runs gpt-oss offline to confirm.

    Usage-token convention (pre-existing, established by `llm.vllm_backend.
    _map_outputs`): offline reports `len(prompt_token_ids)`/`len(output token_ids)`
    (locally counted), NOT the server's API-reported `prompt_tokens`/
    `completion_tokens` -- the two conventions can differ by a few tokens (special
    tokens/chat-template overhead) but neither `records.py` nor `sanity_check.py`
    compares usage across transports (only `transport_status_c`, i.e. raw
    `finish_reason`, is sanity-checked) -- see games/records.py, runner/
    sanity_check.py.
    """

    def __init__(self, model: str, *, tensor_parallel_size: int = 1,
                max_model_len: "int | None" = None, seed: int = 0,
                gpu_memory_utilization: "float | None" = None,
                max_num_seqs: "int | None" = None,
                run_config: "RunConfig | None" = None,
                batch_client: Any = None):
        self.model = model
        self.run_config = run_config or _NEUTRAL_RUN_CONFIG
        if batch_client is not None:
            # Injection seam for tests -- skips real vLLM engine construction
            # entirely (mirrors VLLMBatchClient's own `llm=` seam one level up).
            self._batch = batch_client
        else:
            # Resolution order (2026-07-19 spec refinement): explicit constructor
            # arg -> VLLM_MAX_NUM_SEQS env var (same var VLLMBatchClient itself
            # reads) -> _DEFAULT_OFFLINE_MAX_NUM_SEQS (512, NOT vLLM's own 256
            # default -- see the constant's docstring for the concurrency
            # rationale). Resolved HERE (not left to VLLMBatchClient's own
            # env-read) so the 512 default is specific to the offline GAMES
            # path -- VLLMBatchClient's other callers (probe/single-shot,
            # mini-game) keep their existing None-falls-through-to-vLLM-default
            # behavior unchanged.
            resolved_max_num_seqs = max_num_seqs
            if resolved_max_num_seqs is None:
                env_val = _env("VLLM_MAX_NUM_SEQS")
                resolved_max_num_seqs = (int(env_val) if env_val
                                         else _DEFAULT_OFFLINE_MAX_NUM_SEQS)
            self._batch = VLLMBatchClient(
                model=model,
                tensor_parallel_size=tensor_parallel_size,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                max_num_seqs=resolved_max_num_seqs,
                seed=seed,
                system_handling="fold" if self.run_config.system_fold else "passthrough",
                enable_thinking=(False if self.run_config.thinking_off else None),
                reasoning_parser=_reasoning_parser_from_serve_flags(self.run_config),
                reasoning_parser_plugin=_reasoning_parser_plugin_from_serve_flags(
                    self.run_config),
                max_num_batched_tokens=_max_num_batched_tokens_from_serve_flags(
                    self.run_config),
            )

    def _chat_template_kwargs(self) -> dict:
        kw: dict[str, Any] = {}
        if self.run_config.thinking_off:
            kw["enable_thinking"] = False
        if self.run_config.reasoning_effort:
            kw["reasoning_effort"] = self.run_config.reasoning_effort
        return kw

    def _map_one(self, o: Any, *, chat_template_kwargs: "dict | None" = None) -> ModelResponse:
        """Exact mirror of `VLLMServerClient._parse`'s field mapping + output_channel
        logic, applied to a vLLM `RequestOutput` instead of an OpenAI `ChatCompletion`.

        Reasoning-model split (2026-07-20, offline nemotron fix -- same root
        cause as `llm.vllm_backend._map_outputs`, see its docstring):
        `complete_conversation_batch` below calls `self._batch.llm.chat(...)`
        DIRECTLY rather than through `VLLMBatchClient.complete_batch` (a
        second, independent consumer of the offline engine's raw output), so
        it needs its OWN reasoning-parser split -- reusing the SAME reasoner
        instance `VLLMBatchClient` already built (`self._batch._reasoner`),
        not a second one. Applied FIRST, before the pre-existing
        `output_channel`-driven `reasoning_content` fallback below (kept as
        the same defensive no-op it always was -- `CompletionOutput` never
        actually carries that attribute for the offline engine).

        gpt-oss special-case (2026-07-21, D-088 root-cause fix -- same root
        cause as `llm.vllm_backend._map_outputs`, see `_extract_gptoss_
        content`'s docstring): `GptOssReasoningParser.extract_reasoning`
        unconditionally raises `NotImplementedError` -- calling it the same
        way as every other reasoning-parser family (as this method did)
        crashed on EVERY gpt-oss completion, which is the actual cause of the
        rich sweep's observed 100% transport-error rate for this model. This
        family is detected via its resolved `serve_flags` name (independent
        of `self._batch._reasoner`/`self._batch.reasoning_parser`, so this
        works whether the batch client was built normally or injected via
        `batch_client=` in tests) and NEVER reaches the generic
        `reasoner.extract_reasoning` branch below."""
        comp = o.outputs[0]
        text = getattr(comp, "text", "") or ""
        if _reasoning_parser_from_serve_flags(self.run_config) == _GPTOSS_PARSER_NAME:
            token_ids = list(getattr(comp, "token_ids", []) or [])
            reasoning_text, content_text = _extract_gptoss_content(token_ids)
            text = content_text or reasoning_text or text
        else:
            reasoner = getattr(self._batch, "_reasoner", None)
            if reasoner is not None and text:
                request_stub = _ReasoningRequestStub(chat_template_kwargs)
                _, content = reasoner.extract_reasoning(text, request_stub)
                if content:
                    text = content
            if not text and self.run_config.output_channel == "content_with_reasoning_fallback":
                reasoning = getattr(comp, "reasoning_content", None)
                if reasoning:
                    text = reasoning
        usage = {
            "input_tokens": len(getattr(o, "prompt_token_ids", []) or []),
            "output_tokens": len(getattr(comp, "token_ids", []) or []),
        }
        return ModelResponse(text=text, stop_reason=getattr(comp, "finish_reason", None),
                             usage=usage, raw=o)

    # ---- conversation-mode (the multi-turn seam) --------------------------- #
    def complete_conversation_batch(self, items: list[tuple[str, Conversation]], *,
                                    temperature: float = 0.0,
                                    max_tokens: int = 1024) -> dict[str, ModelResponse]:
        """ONE `llm.chat(...)` call over every live conversation (vLLM's own
        continuous batching does the GPU-side batching -- no per-item HTTP call,
        no thread pool needed the way the server client uses one).

        Per-item failure isolation (build brief item 3): `llm.chat(...)` is a
        BATCH-level call (unlike the server client's per-conversation HTTP
        request), so a single malformed item can't be isolated by construction
        the way `ThreadPoolExecutor` futures are. Isolate at the two points a
        per-item failure can actually occur: (a) building this item's message
        list (a bug in `conversation_to_openai_messages`/`fold_system_messages`)
        -- caught before it ever reaches `llm.chat`, so the item is simply
        dropped from THIS batch and the rest still go through; (b) mapping a
        malformed `RequestOutput` back to a `ModelResponse` (`_map_one`) -- caught
        per-cid so one bad output shape can't take the other already-decoded
        results down with it. A whole-batch-level exception from `llm.chat`
        itself (e.g. an OOM) has no partial result to salvage -- every cid in
        that call gets the same error `ModelResponse`, mirroring the server
        client's final catch-all."""
        if not items:
            return {}

        cids: list[str] = []
        convos: list[list[dict]] = []
        results: dict[str, ModelResponse] = {}
        for cid, convo in items:
            try:
                msgs = conversation_to_openai_messages(convo)
                if self.run_config.system_fold:
                    msgs = fold_system_messages(msgs)
                cids.append(cid)
                convos.append(msgs)
            except Exception as exc:
                results[cid] = ModelResponse(text="", stop_reason="error", usage=None, raw=exc)

        if not convos:
            return results

        # min_max_tokens floor (2026-07-22, falcon-h1r-7b dry-run fix, D-090) -- see
        # VLLMServerClient._call's identical comment; no-op unless the family sets it.
        max_tokens = effective_max_tokens(self.run_config, max_tokens)
        sp = self._batch._make_params(temperature, max_tokens)
        extra: dict[str, Any] = {}
        chat_kwargs = self._chat_template_kwargs()
        if chat_kwargs:
            extra["chat_template_kwargs"] = chat_kwargs

        try:
            outs = self._batch.llm.chat(convos, sampling_params=sp,
                                        use_tqdm=len(convos) > 8, **extra)
        except Exception as exc:
            for cid in cids:
                results[cid] = ModelResponse(text="", stop_reason="error", usage=None, raw=exc)
            return results

        for cid, o in zip(cids, outs):
            try:
                results[cid] = self._map_one(o, chat_template_kwargs=chat_kwargs or None)
            except Exception as exc:
                results[cid] = ModelResponse(text="", stop_reason="error", usage=None, raw=exc)
        return results

    # ---- bundle-mode (single-shot drop-in) -- delegate straight to the wrapped
    # VLLMBatchClient; it already implements this path with the same engine. --- #
    def complete_batch(self, items: list[tuple[str, PromptBundle]], *,
                       temperature: float = 0.0,
                       max_tokens: int = 512) -> dict[str, ModelResponse]:
        max_tokens = effective_max_tokens(self.run_config, max_tokens)
        return self._batch.complete_batch(items, temperature=temperature, max_tokens=max_tokens)

    def complete(self, bundle: PromptBundle, *, temperature: float = 0.0,
                max_tokens: int = 512) -> ModelResponse:
        max_tokens = effective_max_tokens(self.run_config, max_tokens)
        return self._batch.complete(bundle, temperature=temperature, max_tokens=max_tokens)

    def close(self) -> None:
        self._batch.close()
