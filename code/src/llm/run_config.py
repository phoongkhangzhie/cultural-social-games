"""
Per-family RUN-CONFIG registry for the corrected 3-game served-vLLM open-weight
re-run (`methodology/thinking-mode-policy.md` is the source of truth this module
encodes -- read that file first if a mapping below looks surprising).

Lives in `probe/`, not `games/`, on purpose: both `probe/vllm_server_launch.py` (the
`vllm serve` command, this same layer) and `games/client.py` (message-prep, one layer up)
need it -- `probe/` has no dependency on `games/`, so this keeps the registry a shared,
dependency-direction-neutral single source of truth instead of inverting the existing
games-depends-on-probe layering.

One place mapping each of the 48-model roster to its serving + message-prep policy:

  * `serve_flags`       -- extra `vllm serve` args for reasoning-parser / tool-call-parser /
                           plugin loading. Deliberately does NOT include `--tp`/`--dtype`/
                           `--quant`/`--max-model-len` -- those are hardware-sizing knobs
                           (`run_open_weights.sh`'s MODELS array, `vllm_server_launch.py`'s
                           other kwargs), a separate concern from reasoning-mode policy.
  * `thinking_off`      -- True -> the client must send
                           `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`
                           on every request (Group B, 13 models).
  * `system_fold`       -- True -> fold the system block into the first user turn (gemma
                           families -- no native system role).
  * `output_channel`    -- "content" (default) | "content_with_reasoning_fallback" (Group-C
                           gemma-4 risk: the answer may land in `reasoning_content` instead of
                           `content`; mirror `probe/vllm_backend.py::_map_outputs`'s existing
                           fold-in) | "final" (gpt-oss harmony: `content` IS the final channel
                           once `--reasoning-parser openai_gptoss` is set at launch -- NEVER
                           fall back to `reasoning_content`, an empty final answer is a real
                           failure to surface, not something to paper over with analysis text).
  * `reasoning_effort`  -- gpt-oss only: the per-request "low" (NOT a chat_template_kwarg).
  * `min_max_tokens`    -- (2026-07-22, falcon-h1r-7b dry-run fix, D-090) a FLOOR on the
                           per-request generation token budget for families whose reasoning
                           trace cannot be disabled/minimized any other way. `None` (every
                           other family) is a complete no-op -- `games.client.effective_max_
                           tokens` only ever RAISES a caller's requested `max_tokens`, never
                           lowers one, so a family that doesn't set this is byte-identical to
                           before this field existed. Contrast with gpt-oss/qwen3/nemotron,
                           which all bound their reasoning length through a DIFFERENT lever
                           (`reasoning_effort="low"` / `enable_thinking=False`) that leaves the
                           existing per-call `max_tokens` untouched -- falcon-h1r-7b has no such
                           lever (see the "falconh1r" entry below), so the generation budget
                           itself is the only remaining knob.
  * `risky`             -- Group C (methodology doc): needs a 5-10 completion dry-run before
                           the real sweep. This registry cannot enforce that step -- it only
                           flags it (`.risky` + `.notes`) for the human/cluster-launch runbook.

FAIL LOUD on an unmapped model name: `get_run_config`/`resolve_family` raise `ValueError`. An
unmapped model in an expensive sweep is a forgotten config, not a "use defaults" case.
`gemma-4-12b-it` gets its own explicit rejection (not a generic "unmapped") -- it was tried and
DROPPED for a documented failure mode, so a future accidental re-add sees the reason why.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class RunConfig:
    family: str
    serve_flags: tuple[str, ...] = ()
    thinking_off: bool = False
    system_fold: bool = False
    output_channel: str = "content"      # "content" | "content_with_reasoning_fallback" | "final"
    reasoning_effort: Optional[str] = None
    min_max_tokens: Optional[int] = None
    risky: bool = False
    notes: str = ""


# ---- the 48-model roster (ground truth: methodology/thinking-mode-policy.md's Group A/B/C
# tables + the ROSTER list in commit f4a04ac's code/src/build_runs_registry.py -- that file
# itself is NOT brought onto main here, out of scope for this pass). gemma-4-12b-it is
# DELIBERATELY absent: DROPPED 2026-07-15 (encoder-free Gemma4Unified generates token IDs
# outside the tokenizer vocab under no-think -> empty output; can't run the controlled task)
# -- see `_EXPLICITLY_DROPPED` below for the loud rejection if anyone re-adds it here.
# qwen2.5 family top-up (2026-07-17): the whole general-instruct Qwen2.5 size ladder
# (0.5/1.5/3/7/14/32B) joins qwen2.5-72b-instruct, which was already in. Deliberately
# EXCLUDES Coder/Math/VL/Omni specialized variants -- not appropriate for cultural-value
# personas. All six resolve via the existing `^qwen2\.5-` family pattern (already
# generic, not pinned to "72b") to the SAME "qwen25" RunConfig as the 72B peer.
ROSTER: tuple[str, ...] = (
    "gemma-2-2b-it", "gemma-2-9b-it", "gemma-2-27b-it",
    "gemma-3-270m-it", "gemma-3-1b-it", "gemma-3-4b-it", "gemma-3-12b-it", "gemma-3-27b-it",
    "gemma-4-e4b-it", "gemma-4-31b-it",
    "qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct", "qwen2.5-3b-instruct",
    "qwen2.5-7b-instruct", "qwen2.5-14b-instruct", "qwen2.5-32b-instruct", "qwen2.5-72b-instruct",
    "qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-4b-instruct-2507", "qwen3-8b", "qwen3-14b",
    "qwen3-30b-a3b-instruct-2507", "qwen3-32b",
    "qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b",
    "llama-3.2-3b-instruct", "llama-3.1-8b-instruct", "llama-3.1-70b-instruct", "llama-3.3-70b-instruct",
    "ministral-3-3b-instruct-2512", "ministral-3-8b-instruct-2512", "ministral-3-14b-instruct-2512",
    "phi-4", "phi-4-mini-instruct",
    "osim-4b", "osim-4b-mid", "osim-8b", "osim-8b-mid",
    "olmo-3-7b-instruct", "olmo-3.1-32b-instruct",
    "nemotron-3-nano-4b", "nemotron-3-nano-30b-a3b",
    "gpt-oss-20b",
    "falcon3-7b-instruct", "falcon3-10b-instruct", "falcon-h1r-7b",
)
assert len(ROSTER) == 51, f"ROSTER drifted: {len(ROSTER)} entries, expected 51"


_EXPLICITLY_DROPPED: dict[str, str] = {
    "gemma-4-12b-it": (
        "DROPPED 2026-07-15: encoder-free Gemma4Unified generates token IDs outside the "
        "tokenizer vocab under no-think (empty output) -- can't run the controlled task. "
        "Do not re-add without a re-validated fix."
    ),
}


# ---- family resolution: ordered (pattern, family_name) list, first match wins. Order
# matters -- more specific patterns (e.g. the *-instruct-2507 Qwen3 variants) are checked
# before the generic prefix they would otherwise also match.
_FAMILY_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^gemma-2-"), "gemma2"),
    (re.compile(r"^gemma-3-"), "gemma3"),
    (re.compile(r"^gemma-4-"), "gemma4"),
    (re.compile(r"^qwen2\.5-"), "qwen25"),
    (re.compile(r"^qwen3-.*-instruct-2507$"), "qwen3_instruct2507"),
    (re.compile(r"^qwen3-"), "qwen3_base"),
    (re.compile(r"^qwen3\.5-"), "qwen35"),
    (re.compile(r"^llama-"), "llama"),
    (re.compile(r"^ministral-3-.*-instruct-\d+$"), "ministral3"),
    (re.compile(r"^phi-4"), "phi4"),
    (re.compile(r"^osim-"), "osim"),
    (re.compile(r"^olmo-3"), "olmo3"),
    (re.compile(r"^nemotron-3-nano-"), "nemotron3nano"),
    (re.compile(r"^gpt-oss-"), "gptoss"),
    (re.compile(r"^falcon-h1r-"), "falconh1r"),   # checked BEFORE ^falcon3- has no overlap
    (re.compile(r"^falcon3-"), "falcon3"),
]


# ---- family -> policy (methodology/thinking-mode-policy.md Groups A/B/C + the gpt-oss row) ----
_FAMILY_CONFIGS: dict[str, RunConfig] = {
    "gemma2": RunConfig(
        family="gemma2", system_fold=True,
        notes="Group A: no thinking mode exists (not a reasoning model)."),
    "gemma3": RunConfig(
        family="gemma3", system_fold=True,
        notes="Group A: no thinking mode (only Gemma-4 has the thought/answer channel)."),
    "gemma4": RunConfig(
        family="gemma4", system_fold=True, risky=True,
        serve_flags=("--reasoning-parser", "gemma4"),
        output_channel="content_with_reasoning_fallback",
        notes=("Group C RISKY: off by default but routes through a thought/answer channel; "
               "gemma-4-12b-it was DROPPED for exactly this failure mode (empty content, "
               "answer stuck in reasoning_content). Do NOT pass enable_thinking=false. A "
               "5-10 completion dry-run is required before the sweep (not enforced by this "
               "registry).")),
    "qwen25": RunConfig(
        family="qwen25",
        notes="Group A: predates hybrid thinking; no reasoning parser."),
    "qwen3_instruct2507": RunConfig(
        family="qwen3_instruct2507",
        notes=("Group A: this Instruct-2507 variant only supports non-thinking mode -- the "
               "HF card says enable_thinking=False 'is no longer required'. We send nothing "
               "(thinking_off=False) rather than a harmless-but-unnecessary no-op flag.")),
    "qwen3_base": RunConfig(
        family="qwen3_base", thinking_off=True,
        serve_flags=("--reasoning-parser", "qwen3"),
        notes=("Group B: hybrid thinking, ON by default. extra_body="
               "{'chat_template_kwargs': {'enable_thinking': False}} per request; "
               "--reasoning-parser qwen3 at launch routes any residual CoT to "
               "reasoning_content instead of content.")),
    "qwen35": RunConfig(
        family="qwen35", thinking_off=True,
        serve_flags=("--reasoning-parser", "qwen3"),
        notes="Group B: same mechanism as qwen3_base (qwen3 chat-template family)."),
    "llama": RunConfig(family="llama", notes="Group A: not a reasoning model."),
    "ministral3": RunConfig(
        family="ministral3",
        notes=("Group A: we serve the -Instruct-2512 variant, NOT -Reasoning-2512 -- the "
               "vLLM recipe page covers Reasoning only; Instruct's non-thinking behavior is "
               "inferred from the model card, not a dedicated recipe. Do not conflate the "
               "two checkpoints.")),
    "phi4": RunConfig(
        family="phi4",
        notes="Group A: base phi-4/-mini-instruct, not the separate -reasoning variants."),
    "osim": RunConfig(
        family="osim", thinking_off=True, risky=True,
        serve_flags=("--reasoning-parser", "qwen3"),
        notes=("Group C RISKY: Qwen3-base social-sim finetune; enable_thinking SHOULD apply "
               "(treated as qwen3) but this is UNVERIFIED -- no vLLM recipe page, and a "
               "behavior-sim finetune may drop or ignore the <think> machinery. Same 5-10 "
               "completion dry-run requirement as gemma4/gpt-oss (not enforced here); the "
               "roster separately flags --guided-json PROVISIONAL for these models too (a "
               "hardware/decoding-layer concern, not this registry's).")),
    "olmo3": RunConfig(
        family="olmo3",
        notes=("Group A: Instruct line only (olmo-3-7b-instruct, olmo-3.1-32b-instruct) -- "
               "the separate -Think line is out of roster. No vLLM recipe page; "
               "model-card-confirmed non-thinking.")),
    "nemotron3nano": RunConfig(
        family="nemotron3nano", thinking_off=True, risky=True,
        serve_flags=("--reasoning-parser", "nemotron_v3"),
        notes=("Group B (thinking ON by default), ALSO flagged risky pending a live dry-run "
               "of this fix. FIXED 2026-07-21 (D-088, root-caused from the rich sweep's "
               "100%-empty-output failure): the prior config used a custom \"nano_v3\" name "
               "requiring a reasoning-parser PLUGIN FILE fetched from the HF repo before "
               "`vllm serve`/offline `LLM()` construction -- an external precondition this "
               "registry could not verify and the actual cluster runs could not satisfy "
               "(cause of the 100% transport error). vLLM 0.19.0 ships nvidia's parser BUILT "
               "IN under the name \"nemotron_v3\" (vllm/reasoning/__init__.py's "
               "_REASONING_PARSERS_TO_REGISTER) -- switching to it removes the plugin-fetch "
               "dependency entirely for BOTH the server and offline paths (this was flagged "
               "as a recommendation, not yet applied, in D-082; now applied). "
               "enable_thinking=False per request is the same qwen3-style mechanism.")),
    "gptoss": RunConfig(
        family="gptoss", risky=True,
        serve_flags=("--reasoning-parser", "openai_gptoss"),
        output_channel="final", reasoning_effort="low",
        notes=("INHERENT reasoner -- cannot disable, only minimize (reasoning_effort='low', "
               "a per-request param, NOT enable_thinking/chat_template_kwargs). harmony "
               "format: analysis channel -> reasoning_content, final channel -> content, once "
               "--reasoning-parser openai_gptoss is set at launch. output_channel='final' "
               "documents the intended SERVER-path semantic (vLLM's OpenAI-compatible server "
               "has its own harmony-aware serving branch for this parser and is left as-is) "
               "-- it does NOT govern the OFFLINE engine path any more (FIXED 2026-07-21, "
               "D-088): `vllm.reasoning.gptoss_reasoning_parser.GptOssReasoningParser."
               "extract_reasoning` unconditionally raises NotImplementedError ('gpt-oss has "
               "a special branch for parsing reasoning in non-streaming mode') -- calling it "
               "the same way every other reasoning-parser family is called (as the offline "
               "path did) raised on EVERY completion, which is the actual root cause of the "
               "rich sweep's 100% transport-error rate for this model (a per-record crash "
               "each turn, not a genuine empty final channel). The offline path now special-"
               "cases this family: token-id-based harmony extraction "
               "(`vllm.entrypoints.openai.parser.harmony_utils.parse_chat_output`, the "
               "correct non-streaming entry point per that class's own docstring), with "
               "content preferred and a fallback to the analysis/reasoning text if the final "
               "channel is genuinely empty -- recoverability chosen over the previous "
               "strict-final policy for this decision-extraction task (Khang's call, "
               "2026-07-21). MXFP4 kernel path + harmony extraction are both NEW to this "
               "pipeline -- a 5-10 completion dry-run is required before the sweep (not "
               "enforced by this registry).")),
    "falcon3": RunConfig(
        family="falcon3",
        notes=("Group A: falcon3-7b-instruct / falcon3-10b-instruct, model_type=llama "
               "(standard LlamaForCausalLM arch per the live HF config, verified "
               "2026-07-22), 32K native context. Plain instruct, not a reasoning model -- "
               "drop-in on the same path as any other Llama-family Group-A model.")),
    "falconh1r": RunConfig(
        family="falconh1r", risky=True,
        serve_flags=("--reasoning-parser", "deepseek_r1"),
        min_max_tokens=8192,
        notes=("Group C RISKY (2026-07-22): falcon-h1r-7b (tiiuae/Falcon-H1R-7B) is TWO "
               "compounding firsts for this roster -- (1) architecture: FalconH1ForCausalLM "
               "(model_type=falcon_h1), a genuine Transformer+Mamba2 HYBRID -- verified "
               "against the vendored vllm-0.19.0 sdist directly (not assumed): "
               "vllm/model_executor/models/falcon_h1.py registers `FalconH1ForCausalLM` in "
               "the model registry, built from `MambaMixer2` (vllm/model_executor/layers/"
               "mamba/mamba_mixer2.py) fused with standard `Attention` decoder layers in "
               "`FalconH1ParallelHybrid`, tagged `IsHybrid`/`HasInnerState` -- this is native "
               "engine support, not a Transformers-backend fallback (the exact distinction "
               "that broke gemma-4-12b-it). CLEARED. (2) reasoning: an INHERENT reasoner "
               "like gpt-oss, NOT a toggleable Group-B qwen3-style model -- the model's own "
               "chat template (verified live via the HF API 2026-07-22) hard-codes a system "
               "prompt instructing `<think>...</think>` before every answer and exposes NO "
               "enable_thinking/no_think template kwarg to turn it off, so thinking_off stays "
               "False (there is nothing to toggle, same as gpt-oss). Reasoning-parser choice: "
               "vLLM 0.19.0 ships no falcon-h1-specific parser, but the `<think>...</think>` "
               "convention is BYTE-IDENTICAL to DeepSeek-R1's -- `deepseek_r1` "
               "(DeepSeekR1ReasoningParser, vllm/reasoning/deepseek_r1_reasoning_parser.py, "
               "a lazily-registered BUILT-IN name, no plugin file needed) is a generic "
               "start/end-tag `BaseThinkingReasoningParser` keyed only on the literal tag "
               "strings, so it applies directly. `output_channel` stays the default "
               "'content' -- this reuses the SAME generic offline-engine extraction path "
               "(`VLLMBatchClient._build_reasoner` + `_map_outputs`'s `reasoner."
               "extract_reasoning` call, `games.client._reasoning_parser_from_serve_flags`) "
               "already built for qwen3/qwen3.5/nemotron-3-nano -- no new code needed, only "
               "this registry entry. TEMP-POLICY TENSION (flagged, not resolved here): the "
               "model card recommends temperature=0.6/top_p=0.95 for reasoning quality; the "
               "sweep runs temp=0 greedy for reproducibility across all models -- this is the "
               "SAME tension every other reasoning model in this roster already carries "
               "(gpt-oss, nemotron-3-nano, qwen3/qwen3.5), not a new problem, but surfaced "
               "again per Khang's directive not to change the sweep's temp policy "
               "unilaterally. A 5-10 completion dry-run (runner/dryrun_group_c_reasoners.py) "
               "is required before the sweep, same as every other Group-C family. "
               "DRY-RUN RESULT (2026-07-22, cluster job 16305709, CSB_ENFORCE_EAGER=1 + "
               "VLLM_MAX_NUM_SEQS=32 already applied -- see submit_model_chain.sh/"
               "run_full_model.sbatch's falconh1r-family env-pin, added the same session): "
               "FAIL -- all completions were `outcome='parse_error'` with a giant unterminated "
               "`<think>...` block as `raw_c`/`raw_d` (no closing `</think>`, no JSON), cut off "
               "mid-sentence. Root cause: the model's `<think>` trace is genuinely far more "
               "verbose than this roster's other reasoners and blew straight through "
               "`HerrmannGame`'s 1024-token generation budget (`run_full.py`'s herrmann call "
               "site never overrides `HerrmannGame.__init__`'s `max_tokens: int = 1024` "
               "default) before ever reaching a closing tag or the JSON answer -- confirmed by "
               "inspecting the raw truncated text directly (not inferred from a bare exit code), "
               "one multi-paragraph step-by-step derivation per completion, none of which even "
               "reached its concluding \"therefore I contribute/deduct N\" sentence. "
               "`min_max_tokens=8192` (this field) is the fix: `games.client.effective_max_"
               "tokens` bumps ANY caller's requested `max_tokens` up to this floor for this "
               "family only (every other family's `min_max_tokens` stays `None`, a no-op -- "
               "zero regression). 8192 is a GENEROUS, NOT closed-form-derived, estimate (~8x "
               "the 1024 budget that produced the truncation, chosen the same way the herrmann "
               "context-overflow fix's ROUND 2 deliberately over-provisioned after a tight "
               "analytical estimate was falsified once already, see run_full.py's "
               "GAME_MAX_MODEL_LEN_DEFAULTS docstring) -- it has NOT been validated against a "
               "real completion that actually reaches a closing `</think>` tag before hitting "
               "it. Re-run `dryrun_group_c_reasoners.py` after this fix lands: if it STILL "
               "truncates at 8192, that is evidence the reasoning length is genuinely "
               "unbounded at temp=0 for this task (not just under-budgeted), and the "
               "TEMP-POLICY TENSION note above (temp=0.6/top_p=0.95 per the model card) "
               "stops being a background tension and becomes the live fallback decision -- "
               "reserved for Khang, not applied unilaterally here.")),
}


# ---- per-MODEL serve-flag overrides, applied ON TOP of the family config -- keyed by exact
# model_name (never a family), so a fix for one member never silently perturbs a sibling that
# is already banked/working. First (and so far only) use (2026-07-26): gemma-4-31b-it's `vllm
# serve` refused to start on ALL games/shards, both sphinx (80GB) and jagupard (48GB) nodes --
# NOT a memory issue -- with:
#   ValueError: Chunked MM input disabled but max_tokens_per_mm_item (2496) is larger than
#   max_num_batched_tokens (2048). Please increase max_num_batched_tokens.
# gemma-4-31b-it is the DENSE 31B checkpoint and is genuinely multimodal at the vision-tower
# level; the working gemma4 siblings (gemma-4-e4b-it, gemma-4-26b-a4b-it) never hit this wall
# at the vLLM default (2048), so the fix is scoped to gemma-4-31b-it BY NAME, not the shared
# "gemma4" family entry -- widening the family's serve_flags would touch two already-banked,
# working configs for no reason. 4096 is a generous (not closed-form-derived) value safely
# above the observed 2496 floor -- same margin-over-observed-minimum pattern as falconh1r's
# min_max_tokens=8192 fix (D-090).
_MODEL_SERVE_FLAG_OVERRIDES: dict[str, tuple[str, ...]] = {
    "gemma-4-31b-it": ("--max-num-batched-tokens", "4096"),
}


def resolve_family(model_name: str) -> str:
    """Family key for a roster model name. Raises ValueError if nothing matches -- fail loud,
    never silently default (an unmapped model in an expensive sweep is a forgotten config)."""
    if model_name in _EXPLICITLY_DROPPED:
        raise ValueError(
            f"{model_name!r} is explicitly DROPPED, not merely unmapped: "
            f"{_EXPLICITLY_DROPPED[model_name]}")
    for pattern, family in _FAMILY_PATTERNS:
        if pattern.match(model_name):
            return family
    raise ValueError(
        f"no RUN-CONFIG family pattern matches model {model_name!r} -- add it to "
        f"probe/run_config.py (_FAMILY_PATTERNS + ROSTER + _FAMILY_CONFIGS) before running "
        f"it. Refusing to silently default (methodology/thinking-mode-policy.md has no entry "
        f"to fall back on).")


def get_run_config(model_name: str) -> RunConfig:
    """The RunConfig for a roster model name. Raises ValueError (via `resolve_family`) if the
    model is unmapped or was explicitly dropped.

    Applies `_MODEL_SERVE_FLAG_OVERRIDES` (if any) for this EXACT model_name on top of the
    family config's own `serve_flags` -- appended, never replacing, and never touched for any
    other model that happens to share the same family."""
    family = resolve_family(model_name)
    cfg = _FAMILY_CONFIGS[family]
    extra_flags = _MODEL_SERVE_FLAG_OVERRIDES.get(model_name)
    if extra_flags:
        cfg = replace(cfg, serve_flags=cfg.serve_flags + extra_flags)
    return cfg


def validate_roster_coverage() -> None:
    """Every ROSTER entry must resolve to a RunConfig -- the exhaustiveness check the brief
    asks for. Raises on the first gap. Call from a test; import time stays side-effect-free."""
    for m in ROSTER:
        get_run_config(m)


def extra_body_for(cfg: RunConfig) -> dict:
    """The per-request `extra_body` payload for the OpenAI-SDK chat-completions call."""
    body: dict = {}
    if cfg.thinking_off:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if cfg.reasoning_effort:
        body["reasoning_effort"] = cfg.reasoning_effort
    return body


def effective_max_tokens(cfg: RunConfig, requested: int) -> int:
    """The per-request generation `max_tokens` budget, floored by `cfg.min_max_tokens`
    when set (2026-07-22, falcon-h1r-7b dry-run fix, D-090).

    ONLY ever raises `requested` -- never lowers it, and is a complete no-op
    (`requested` returned unchanged) for every family whose `min_max_tokens` is
    `None` (every family except falconh1r as of this writing) -- so every other
    caller's existing `max_tokens` behavior is byte-identical to before this
    function existed. `games.client.VLLMOfflineClient`/`VLLMServerClient` call
    this at the top of every generation method (`complete_conversation_batch`/
    `complete_batch`/`complete`) so the floor applies regardless of which game
    (herrmann/parochialism/stereotype_recall) or call-site default (1024/512)
    invoked it -- a family-level policy lives in ONE place (the registry), not
    duplicated per call site."""
    if cfg.min_max_tokens is not None and requested < cfg.min_max_tokens:
        return cfg.min_max_tokens
    return requested
