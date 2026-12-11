"""
In-process, batched vLLM backend for the open-weight (Phase-2) probe runs.

Uses the vLLM **`LLM` class** directly (offline / in-process) — it loads the weights into
this process and decodes a whole batch in a single `llm.chat()` call. No server, no HTTP.
This is the engine the Phase-2 runner (`run_vllm.py`) drives, one model at a time.

Where the batching comes from (no client code changes needed elsewhere):
  * single-shot — `run_single_shot` builds every (persona x repeat) bundle up front and
    issues ONE `complete_batch`; here that's one `llm.chat` over all ~N prompts.
  * mini-game   — `run_minigame` issues one `complete_batch` per (round, stage) across ALL
    groups; here that's one `llm.chat` over ~(#agents) prompts per stage.

vLLM does continuous batching + automatic prefix caching internally, so the shared Block-1
(run-wide) and Block-2 (per-persona) prefixes are reused across the batch when
`enable_prefix_caching=True`.

GPU topology is config, not code: tensor-parallel size, dtype, quantization, max-model-len,
gpu-memory-utilisation come from constructor args or, if unset, env vars (VLLM_TP,
VLLM_DTYPE, VLLM_QUANT, VLLM_MAX_MODEL_LEN, VLLM_GPU_MEM, VLLM_TRUST_REMOTE_CODE,
VLLM_MAX_NUM_SEQS).

Determinism: temperature=0 (greedy) + a fixed `seed`. Guided-JSON decoding is OFF by
default — the parser extracts the first {...} block, and free decoding keeps the
open-weight numbers comparable to the free-decoded API runs; turn it on (`guided_json=True`)
only if a small model's parse rate is poor.

`system_handling="fold"` merges the two static blocks into the first user turn for models
whose chat template rejects a system role (most Llama/Qwen accept system → "passthrough").
Reasoning is OFF by construction — these are plain instruct models.
"""
from __future__ import annotations
import gc
import os
from typing import Any, Optional

from .prompt import PromptBundle, to_openai_messages
from .client import ModelResponse


# Loose action schema for OPTIONAL guided decoding. `action` is a generic object so one
# schema covers BOTH stages ({"contribute": n} / {"deduct": {...}}); the parser does the
# stage-specific validation/clamping.
ACTION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "belief": {"type": "string"},
        "action": {"type": "object"},
    },
    "required": ["reasoning", "belief", "action"],
}


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def fold_system_messages(messages: list[dict]) -> list[dict]:
    """Fold a leading system message into the first user turn (OSS models w/o system role).

    Public (was `_fold_system`, renamed 2026-07-16 RUN-CONFIG pass) so `games/client.py`'s
    `VLLMServerClient` can reuse the SAME fold logic for the served-vLLM path instead of a
    second implementation -- both the offline `VLLMBatchClient` and the served
    `VLLMServerClient` need identical gemma-family system-fold behavior."""
    out: list[dict] = []
    sys_text: Optional[str] = None
    for m in messages:
        if m["role"] == "system":
            sys_text = m["content"]
        elif sys_text and m["role"] == "user" and not any(o["role"] == "user" for o in out):
            out.append({"role": "user", "content": f"{sys_text}\n\n{m['content']}"})
            sys_text = None
        else:
            out.append(m)
    return out


# --------------------------------------------------------------------------- #
# Pure adapter helpers (no vLLM import — unit-testable without a GPU)
# --------------------------------------------------------------------------- #
def _to_convos(items: list[tuple[str, PromptBundle]],
               system_handling: str = "passthrough") -> tuple[list[str], list[list[dict]]]:
    """Split batch items into (custom_ids, conversations), preserving order.

    Each conversation is the OpenAI-style [system, user] message list; vLLM applies the
    served model's own chat template to it.
    """
    cids = [cid for cid, _ in items]
    convos = []
    for _, bundle in items:
        msgs = to_openai_messages(bundle)
        if system_handling == "fold":
            msgs = fold_system_messages(msgs)
        convos.append(msgs)
    return cids, convos


class _ReasoningRequestStub:
    """Minimal duck-typed stand-in for vLLM's `ChatCompletionRequest`/
    `ResponsesRequest` -- `ReasoningParser.extract_reasoning` only reads
    `.chat_template_kwargs` off its `request` argument (e.g.
    `NemotronV3ReasoningParser`'s enable_thinking/force_nonempty_content
    swap, via `getattr(request, "chat_template_kwargs", None)`). The offline
    `LLM.chat()`/`.generate()` path has no real request object to hand a
    reasoning parser -- this is that object, carrying only what's actually
    read."""

    def __init__(self, chat_template_kwargs: Optional[dict] = None):
        self.chat_template_kwargs = chat_template_kwargs


# gpt-oss's harmony reasoning-parser name (probe/run_config.py's "gptoss" family serve_flags).
_GPTOSS_PARSER_NAME = "openai_gptoss"


def _extract_gptoss_content(token_ids: list[int], *, parse_fn: Any = None) -> tuple[str, str]:
    """gpt-oss-specific harmony extraction (2026-07-21, D-088 root-cause fix).

    Root cause: `vllm.reasoning.gptoss_reasoning_parser.GptOssReasoningParser.
    extract_reasoning` unconditionally raises `NotImplementedError` in vLLM
    0.19.0 (verified directly against the sdist) -- its own docstring says
    why: "gpt-oss has a special branch for parsing reasoning in non-streaming
    mode. This method shouldn't be used." `_map_outputs`/`games.client.
    VLLMOfflineClient._map_one` called `reasoner.extract_reasoning(text, ...)`
    the same way for every reasoning-parser family, including gpt-oss --
    raising on EVERY completion. That crash, caught per-item by the calling
    code, is what actually produced the rich sweep's 100%
    `transport_status_c == 'error'` for this model -- a per-record crash each
    turn, not a genuine empty final channel.

    The correct non-streaming entry point (per that class's own docstring,
    and mirroring its own `extract_content_ids` method) is harmony's own
    `parse_chat_output(token_ids)` -- TOKEN-ID based, not text-based (harmony
    channel boundaries live in the raw token stream; `.text` has already had
    special tokens stripped by the tokenizer's decode). `openai-harmony` is a
    hard dependency of vLLM itself (`requirements/common.txt`: "required for
    gpt-oss"), so it is always importable wherever gpt-oss can generate at
    all -- no new install risk.

    Returns (reasoning, content) with `None` normalized to `""` so callers
    can do plain truthiness checks. `parse_fn` is a test-injection seam
    (mirrors the `reasoner=`/`llm=` seams elsewhere in this module) --
    production calls leave it `None` and get the real
    `vllm.entrypoints.openai.parser.harmony_utils.parse_chat_output`.
    """
    if parse_fn is None:
        from vllm.entrypoints.openai.parser.harmony_utils import parse_chat_output
        parse_fn = parse_chat_output
    reasoning, content, _is_tool_call = parse_fn(token_ids)
    return reasoning or "", content or ""


def _map_outputs(cids: list[str], outs: list, *, reasoner: Any = None,
                 reasoning_parser_name: Optional[str] = None,
                 chat_template_kwargs: Optional[dict] = None) -> dict[str, ModelResponse]:
    """Map vLLM RequestOutputs back to ModelResponses by position (chat preserves order).

    Reasoning-model split (2026-07-20, offline reasoning-parser fix -- root
    cause verified against vLLM 0.19.0 source): the offline `LLM` engine
    NEVER populates `CompletionOutput.reasoning_content` and never calls a
    `ReasoningParser.extract_reasoning` on the final output text for us --
    that extraction only happens in vLLM's OpenAI-compatible SERVER layer
    (`vllm/entrypoints/openai/chat_completion/serving.py` et al.). Passing
    `reasoning_parser=` into `LLM(...)` only feeds `StructuredOutputManager`
    (grammar masking for GUIDED/structured decoding,
    `vllm/v1/structured_output/__init__.py`) -- unrelated to `.text`. So for
    a reasoning model (nemotron-3-nano, gemma-4, osim/qwen3), the offline
    engine's raw `.text` still contains the full `<think>...</think>` span
    (or family-specific equivalent) unless WE split it ourselves. If
    `reasoner` is given (built by `VLLMBatchClient._build_reasoner` in the
    MAIN process from the same reasoning-parser class vLLM's server would
    use), call its `extract_reasoning` on the raw text first and keep the
    returned content. Falls back to the raw (unsplit) text if extraction
    yields no usable content (e.g. generation was truncated before the
    closing think-tag ever appeared) -- letting a downstream JSON parse fail
    informatively (schema_error) rather than silently returning empty.

    The `reasoning_content` fold-in below is now a DEFENSIVE fallback only:
    verified against vLLM 0.19.0 source, `CompletionOutput` (vllm/outputs.py)
    never carries a `reasoning_content` attribute for the offline engine in
    any code path found there -- kept in case a future vLLM version adds it,
    or a test double sets it directly.
    """
    results: dict[str, ModelResponse] = {}
    request_stub = _ReasoningRequestStub(chat_template_kwargs) if reasoner is not None else None
    for cid, o in zip(cids, outs):
        comp = o.outputs[0]
        text = getattr(comp, "text", "") or ""
        if reasoning_parser_name == _GPTOSS_PARSER_NAME:
            # gpt-oss NEVER goes through the generic `reasoner.extract_reasoning`
            # call below -- that call raises NotImplementedError for this family
            # (see `_extract_gptoss_content`'s docstring). Content preferred,
            # fall back to the analysis/reasoning text if the final channel is
            # genuinely empty (recoverability over strict-final, 2026-07-21),
            # fall back to the raw unsplit text as the last resort.
            token_ids = list(getattr(comp, "token_ids", []) or [])
            reasoning_text, content_text = _extract_gptoss_content(token_ids)
            text = content_text or reasoning_text or text
        elif reasoner is not None and text:
            _, content = reasoner.extract_reasoning(text, request_stub)
            if content:
                text = content
        if not text:
            reasoning = getattr(comp, "reasoning_content", None)
            if reasoning:
                text = reasoning
        usage = {
            "input_tokens": len(getattr(o, "prompt_token_ids", []) or []),
            "output_tokens": len(getattr(comp, "token_ids", []) or []),
            "cached_input_tokens": getattr(o, "num_cached_tokens", None),
        }
        results[cid] = ModelResponse(
            text=text,
            stop_reason=getattr(comp, "finish_reason", None),
            usage=usage,
            raw=o,
        )
    return results


# --------------------------------------------------------------------------- #
# vLLM LLM-class client
# --------------------------------------------------------------------------- #
class VLLMBatchClient:
    """In-process vLLM client built on the `LLM` class. Loads weights on construction;
    free with `close()`. Pass GPU knobs explicitly or leave them None to read VLLM_* env.
    `llm=` is an injection seam for tests (skips real model loading)."""

    def __init__(
        self,
        model: str,
        *,
        tensor_parallel_size: Optional[int] = None,
        dtype: Optional[str] = None,
        quantization: Optional[str] = None,
        max_model_len: Optional[int] = None,
        gpu_memory_utilization: Optional[float] = None,
        max_num_seqs: Optional[int] = None,
        max_num_batched_tokens: Optional[int] = None,
        seed: int = 0,
        enable_prefix_caching: bool = True,
        trust_remote_code: Optional[bool] = None,
        guided_json: bool = False,
        system_handling: str = "passthrough",
        enable_thinking: Optional[bool] = None,
        reasoning_parser: Optional[str] = None,
        reasoning_parser_plugin: Optional[str] = None,
        raw: bool = False,
        display_name: str = "vllm",
        llm: Any = None,
        reasoner: Any = None,
    ):
        self.model = model
        self.seed = seed
        self.guided_json = guided_json
        self.system_handling = system_handling
        # Opt-in knob (2026-07-15, gemma-4-12b-it fix): reasoning models emit
        # their answer through vLLM's reasoning-content channel rather than
        # the main content channel; the parser name (e.g. "gemma4") tells
        # vLLM which reasoning-parser to install. None (every other model)
        # leaves the LLM() construction byte-for-byte unchanged -- see
        # _map_outputs' reasoning_content fold-in for the read side.
        self.reasoning_parser = reasoning_parser
        # Opt-in knob (2026-07-19, offline reasoning-parser-plugin fix): SOME
        # reasoning parsers (nemotron-3-nano-30b's "nano_v3") are not built
        # into vLLM -- they ship as a plugin FILE (`<name>_reasoning_parser.py`)
        # that must be imported (its top-level `@ReasoningParserManager.
        # register_module(...)` decorator is the actual registration side
        # effect) before `reasoning_parser=<name>` can be looked up by name.
        # `vllm serve --reasoning-parser-plugin <file>` does this at server
        # startup; the offline `LLM()` constructor has no equivalent flag, so
        # this client does the same import itself, first -- see
        # `_load_reasoning_parser_plugin` below. None (every model that needs
        # no plugin -- the vast majority) is a complete no-op, byte-for-byte
        # unchanged from before this knob existed.
        self.reasoning_parser_plugin = reasoning_parser_plugin
        # None = leave the chat template default; False = pass enable_thinking=False
        # to the chat template (stops Qwen3-style reasoning models dumping CoT).
        self.enable_thinking = enable_thinking
        # raw=True: feed the plain concatenated prompt to llm.generate() instead of
        # llm.chat() — for BASE (non-instruct) models that have no chat template.
        # Use with guided_json so the base model still emits the action schema.
        self.raw = raw
        self.display_name = display_name
        self._guided = None
        self._SamplingParams = None
        # Built lazily below (real path) from the SAME reasoning-parser class
        # vLLM's server would use -- `_build_reasoner`'s docstring has the
        # full root-cause writeup. `reasoner=` is a test-injection seam
        # (mirrors `llm=`): lets a hermetic test exercise the extraction
        # logic in `_map_outputs`/`complete_batch` without a real tokenizer.
        self._reasoner = reasoner

        if llm is not None:
            # Test / injection path: skip vLLM entirely.
            self.llm = llm
            return

        from vllm import LLM, SamplingParams  # heavy, GPU-only
        self._SamplingParams = SamplingParams

        tp = tensor_parallel_size if tensor_parallel_size is not None else int(_env("VLLM_TP", "1"))
        dtype = dtype or _env("VLLM_DTYPE", "auto")
        quantization = quantization if quantization is not None else _env("VLLM_QUANT")
        if max_model_len is None and _env("VLLM_MAX_MODEL_LEN"):
            max_model_len = int(_env("VLLM_MAX_MODEL_LEN"))
        gpu_mem = (gpu_memory_utilization if gpu_memory_utilization is not None
                   else float(_env("VLLM_GPU_MEM", "0.90")))
        if max_num_seqs is None and _env("VLLM_MAX_NUM_SEQS"):
            max_num_seqs = int(_env("VLLM_MAX_NUM_SEQS"))
        trust = (trust_remote_code if trust_remote_code is not None
                 else _env("VLLM_TRUST_REMOTE_CODE", "1") == "1")

        kwargs: dict[str, Any] = dict(
            model=model,
            tensor_parallel_size=tp,
            dtype=dtype,
            gpu_memory_utilization=gpu_mem,
            enable_prefix_caching=enable_prefix_caching,
            trust_remote_code=trust,
            seed=seed,
        )
        if quantization:
            kwargs["quantization"] = quantization
        if max_model_len:
            kwargs["max_model_len"] = max_model_len
        if max_num_seqs:
            kwargs["max_num_seqs"] = max_num_seqs
        if max_num_batched_tokens:
            # Opt-in knob (2026-07-26, gemma-4-31b-it offline follow-up fix):
            # the OFFLINE counterpart to `vllm serve --max-num-batched-tokens`
            # (probe/run_config.py's `_MODEL_SERVE_FLAG_OVERRIDES`, threaded
            # here by `games.client.VLLMOfflineClient` via
            # `_max_num_batched_tokens_from_serve_flags`). `vllm.LLM(...)`
            # accepts the same kwarg name as the server CLI flag (mirrored,
            # not renamed). `None`/falsy (every model except gemma-4-31b-it)
            # is a complete no-op -- vLLM's own scheduler default applies,
            # byte-identical to before this knob existed.
            kwargs["max_num_batched_tokens"] = max_num_batched_tokens
        resolved_plugin_path: Optional[str] = None
        if self.reasoning_parser_plugin:
            # Registers the plugin in THIS (main) process -- needed so
            # `_build_reasoner` below can resolve the name for our OWN
            # post-generation extraction (see its docstring). This registration
            # is main-process-local only; it does NOT reach the EngineCore
            # subprocess vLLM's offline `LLM` class spawns for every run (see
            # the `reasoning_parser_plugin` kwarg comment right below for why
            # that separate crossing is also required). Captures the
            # RESOLVED absolute path (not the possibly-CWD-relative
            # `plugin_ref`) -- see `_load_reasoning_parser_plugin`'s docstring.
            resolved_plugin_path = self._load_reasoning_parser_plugin(
                self.reasoning_parser_plugin, model)
        if self.reasoning_parser:
            kwargs["reasoning_parser"] = self.reasoning_parser
            if resolved_plugin_path:
                # CRITICAL (2026-07-20 offline-subprocess fix, verified against
                # vLLM 0.19.0 source): the offline `LLM` class ALWAYS runs
                # EngineCore in a background subprocess -- `SyncMPClient`,
                # vllm/v1/engine/core_client.py's own docstring: "ZMQ +
                # background proc EngineCore (for LLM)". `StructuredOutputManager
                # .__init__` (constructed INSIDE that subprocess,
                # vllm/v1/engine/core.py:125) unconditionally calls
                # `ReasoningParserManager.get_reasoning_parser(reasoning_parser)`
                # whenever `reasoning_parser` is set (vllm/v1/structured_output/
                # __init__.py) -- for a custom plugin name (e.g. "nano_v3") that
                # isn't one of vLLM's built-in lazily-registered names, this
                # KeyErrors and crashes engine construction UNLESS the
                # subprocess has ALSO been told to import the plugin file
                # itself first. It does exactly that (same file, a few lines
                # above the `get_reasoning_parser` call) IF `reasoning_parser_plugin`
                # is non-empty in ITS OWN copy of `StructuredOutputsConfig` --
                # which only happens if we forward the plugin path into
                # `LLM(**kwargs)` too (`EngineArgs.reasoning_parser_plugin`,
                # vllm/engine/arg_utils.py:545, flows into VllmConfig, which is
                # what actually crosses the subprocess boundary -- registering
                # ONLY in this main process, as the code did before this fix,
                # never reaches the subprocess; a `multiprocessing` worker does
                # not share the live `ReasoningParserManager` registry across
                # the fork/spawn boundary).
                kwargs["reasoning_parser_plugin"] = resolved_plugin_path
        # CSB_ENFORCE_EAGER=1 (2026-07-19 safety valve): skip torch.compile/
        # cudagraph capture entirely -- belt-and-suspenders fallback for the
        # NFS Inductor-cache stale-file-handle crash, if the node-local cache
        # dir fix (run_full_model.sbatch) still misbehaves on some node. NOT
        # the default (we want compile/cudagraph perf); off unless set.
        if _env("CSB_ENFORCE_EAGER") == "1":
            kwargs["enforce_eager"] = True

        self.llm = LLM(**kwargs)
        self._guided = self._build_guided()
        if self.reasoning_parser:
            # Built here (main process, AFTER weights load) so we can hand it
            # the real tokenizer -- see `_build_reasoner`'s docstring for why
            # this instance (not vLLM's internal one) is what actually strips
            # reasoning content from `.text` in `_map_outputs`/`complete_batch`.
            self._reasoner = self._build_reasoner(self.reasoning_parser, self.llm.get_tokenizer())

    @staticmethod
    def _build_reasoner(name: str, tokenizer: Any) -> Any:
        """Instantiate the reasoning-parser class directly in THIS (main)
        process, so `_map_outputs` can call `.extract_reasoning()` on the raw
        generated text ourselves after generation completes.

        Root cause this works around (2026-07-20, verified against vLLM
        0.19.0 source, `vllm-0.19.0.tar.gz` inspected directly -- not
        assumed): the offline `LLM.chat()`/`.generate()` engine never
        populates `CompletionOutput.reasoning_content` and never calls
        `ReasoningParser.extract_reasoning` on the final output text for us
        -- `extract_reasoning` (the OUTPUT-side call) is invoked ONLY from
        vLLM's OpenAI-compatible SERVER layer (`vllm/entrypoints/openai/
        chat_completion/serving.py`, `batch_serving.py`,
        `responses_parser.py`). Passing `reasoning_parser=` into `LLM(...)`
        only feeds `StructuredOutputManager` (grammar masking for
        GUIDED/structured decoding, `vllm/v1/structured_output/__init__.py`)
        -- a completely different concern that never touches `.text`. So the
        offline engine needs its OWN extraction step; this builds the SAME
        parser class vLLM's server would use (built-in lazily-registered
        names like "nemotron_v3"/"gemma4"/"qwen3", or a custom plugin name
        already registered in this process by `_load_reasoning_parser_plugin`),
        so we can call it ourselves, once, per completion.
        """
        from vllm.reasoning import ReasoningParserManager
        reasoner_cls = ReasoningParserManager.get_reasoning_parser(name)
        return reasoner_cls(tokenizer)

    @staticmethod
    def _load_reasoning_parser_plugin(plugin_ref: str, model_path: str) -> str:
        """Register a custom reasoning-parser plugin file with vLLM's
        `ReasoningParserManager` -- the offline-engine equivalent of `vllm
        serve --reasoning-parser-plugin <file>`.

        `import_reasoning_parser` executes the plugin module; the plugin's
        own top-level `@ReasoningParserManager.register_module("nano_v3")`
        (or equivalent) decorator is what actually registers the name -- this
        call has no other effect than running that side effect exactly once,
        before `LLM(reasoning_parser=...)` looks the name up.

        `plugin_ref` is CWD-relative (matches `probe/run_config.py`'s
        `serve_flags` convention, e.g. "nano_v3_reasoning_parser.py" --
        `run_full_model.sbatch` stages the plugin file into CWD for BOTH the
        server and offline backends). Resolution order: CWD first (matches
        the staged convention, works identically for either backend), then
        `<model_path>/<basename>` as a fallback (the plugin also ships
        inside the HF weights dir per the bug this fixes -- lets a direct/
        offline-only invocation that skips the sbatch staging step still
        work). Fails LOUD if neither resolves -- a silent skip here would
        surface later as the exact confusing vLLM KeyError this fix removes.

        Returns the RESOLVED absolute path (not the possibly-CWD-relative
        `plugin_ref`) -- the caller forwards this into `LLM(**kwargs)` so the
        EngineCore subprocess (which may not share this process's CWD once
        spawned) can re-import the SAME file, not a relative name that only
        resolved by accident here.
        """
        if os.path.isfile(plugin_ref):
            resolved = plugin_ref
        else:
            candidate = os.path.join(model_path, os.path.basename(plugin_ref))
            resolved = candidate if os.path.isfile(candidate) else None
        if resolved is None:
            raise RuntimeError(
                f"reasoning-parser plugin {plugin_ref!r} not found in CWD "
                f"({os.getcwd()}) or under model path {model_path!r} -- cannot "
                "register the custom reasoning parser before constructing the "
                "offline vLLM engine. Copy the plugin file into CWD (as "
                "run_full_model.sbatch does for the server path) or confirm it "
                "ships inside the model's weights directory.")
        from vllm.reasoning import ReasoningParserManager
        ReasoningParserManager.import_reasoning_parser(resolved)
        return resolved

    def _build_guided(self):
        # Returns (sampling_param_key, value) or None. vLLM has moved this API around,
        # so try the known spellings — and FAIL LOUDLY if --guided-json was asked for but
        # none work (a silent fall-back to free decoding would mis-score base/reasoning
        # models, exactly the case where guided_json matters).
        if not self.guided_json:
            return None
        try:
            from vllm.sampling_params import GuidedDecodingParams
            return ("guided_decoding", GuidedDecodingParams(json=ACTION_SCHEMA))
        except Exception:
            pass
        try:
            from vllm.sampling_params import StructuredOutputsParams
            return ("structured_outputs", StructuredOutputsParams(json=ACTION_SCHEMA))
        except Exception:
            pass
        raise RuntimeError(
            "guided_json was requested but this vLLM build exposes neither "
            "GuidedDecodingParams nor StructuredOutputsParams. Update vLLM, or drop "
            "--guided-json — failing loudly because a silent fall-back to free decoding "
            "would mis-score the very models that need it.")

    def _make_params(self, temperature: float, max_tokens: int):
        if self._SamplingParams is None:   # injection/test path — llm ignores params
            return None
        kw: dict[str, Any] = dict(temperature=temperature, max_tokens=max_tokens, seed=self.seed)
        if self._guided is not None:
            key, val = self._guided
            kw[key] = val
        return self._SamplingParams(**kw)

    def complete_batch(self, items: list[tuple[str, PromptBundle]], *,
                       temperature: float = 0.0,
                       max_tokens: int = 512) -> dict[str, ModelResponse]:
        if not items:
            return {}
        sp = self._make_params(temperature, max_tokens)
        cids = [cid for cid, _ in items]
        if self.raw:
            # BASE models: no chat template — feed the plain concatenated prompt to generate()
            prompts = [bundle.full_text() for _, bundle in items]
            outs = self.llm.generate(prompts, sampling_params=sp, use_tqdm=len(prompts) > 8)
            return _map_outputs(cids, outs, reasoner=self._reasoner,
                                reasoning_parser_name=self.reasoning_parser)
        _, convos = _to_convos(items, self.system_handling)
        extra: dict[str, Any] = {}
        if self.enable_thinking is not None:
            extra["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        outs = self.llm.chat(convos, sampling_params=sp, use_tqdm=len(convos) > 8, **extra)
        return _map_outputs(cids, outs, reasoner=self._reasoner,
                            reasoning_parser_name=self.reasoning_parser,
                            chat_template_kwargs=extra.get("chat_template_kwargs"))

    def complete(self, bundle: PromptBundle, *, temperature: float = 0.0,
                 max_tokens: int = 512) -> ModelResponse:
        return self.complete_batch([("single", bundle)],
                                   temperature=temperature, max_tokens=max_tokens)["single"]

    def close(self) -> None:
        shutdown_vllm(self)


def shutdown_vllm(client: VLLMBatchClient) -> None:
    """Best-effort release of GPU memory + the distributed env, so the next model in a
    multi-model run can load cleanly in the same process."""
    try:
        client.llm = None
    except Exception:
        pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        from vllm.distributed.parallel_state import (
            destroy_model_parallel, destroy_distributed_environment,
        )
        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    gc.collect()
