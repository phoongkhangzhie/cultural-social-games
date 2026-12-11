"""Hermetic tests for the RUN-CONFIG registry (games/run_config.py) --
methodology/thinking-mode-policy.md is the source of truth this encodes.
No GPU, no network, no subprocess."""
from __future__ import annotations

import pytest

from llm.run_config import (
    ROSTER,
    RunConfig,
    effective_max_tokens,
    extra_body_for,
    get_run_config,
    resolve_family,
    validate_roster_coverage,
)


def test_roster_has_exactly_51_models():
    assert len(ROSTER) == 51
    assert len(set(ROSTER)) == 51, "ROSTER must not contain duplicates"


def test_every_roster_model_resolves_a_run_config():
    """The exhaustiveness check the brief asks for: raises loudly on the first gap."""
    validate_roster_coverage()  # must not raise
    for m in ROSTER:
        cfg = get_run_config(m)
        assert isinstance(cfg, RunConfig)


def test_unmapped_model_raises_value_error():
    with pytest.raises(ValueError, match="no RUN-CONFIG family pattern matches"):
        resolve_family("totally-unknown-model-9000")


def test_dropped_gemma_4_12b_raises_with_drop_reason_not_a_generic_unmapped_error():
    """gemma-4-12b-it isn't merely 'unmapped' -- it was explicitly dropped for a documented
    failure mode. The error must say so, not just 'no pattern matches', so a future re-add
    attempt sees the reason instead of assuming it's simply a new/forgotten model."""
    with pytest.raises(ValueError, match="DROPPED"):
        resolve_family("gemma-4-12b-it")


# ---- Group A: no-change families ------------------------------------------------------- #

@pytest.mark.parametrize("model", [
    "gemma-2-2b-it", "gemma-2-9b-it", "gemma-2-27b-it",
    "gemma-3-270m-it", "gemma-3-1b-it", "gemma-3-4b-it", "gemma-3-12b-it", "gemma-3-27b-it",
])
def test_gemma_2_and_3_no_thinking_but_system_fold(model):
    cfg = get_run_config(model)
    assert cfg.thinking_off is False
    assert cfg.system_fold is True
    assert cfg.risky is False


@pytest.mark.parametrize("model", [
    "qwen2.5-72b-instruct", "qwen3-4b-instruct-2507", "qwen3-30b-a3b-instruct-2507",
    "llama-3.2-3b-instruct", "llama-3.1-8b-instruct", "llama-3.1-70b-instruct",
    "llama-3.3-70b-instruct", "phi-4", "phi-4-mini-instruct",
    "olmo-3-7b-instruct", "olmo-3.1-32b-instruct",
])
def test_group_a_native_system_role_no_thinking_no_fold(model):
    cfg = get_run_config(model)
    assert cfg.thinking_off is False
    assert cfg.system_fold is False
    assert cfg.risky is False


@pytest.mark.parametrize("model", [
    "qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct", "qwen2.5-3b-instruct",
    "qwen2.5-7b-instruct", "qwen2.5-14b-instruct", "qwen2.5-32b-instruct",
])
def test_qwen25_family_topup_resolves_same_family_as_72b_peer(model):
    """The whole general-instruct Qwen2.5 size ladder must resolve to the SAME family +
    RunConfig as qwen2.5-72b-instruct (already in the roster) -- confirms the existing
    `^qwen2\\.5-` pattern was never pinned to the 72B size specifically."""
    assert resolve_family(model) == "qwen25"
    cfg = get_run_config(model)
    assert cfg == get_run_config("qwen2.5-72b-instruct")
    assert cfg.thinking_off is False
    assert cfg.system_fold is False
    assert cfg.risky is False


# ---- Group B: must disable thinking ----------------------------------------------------- #

@pytest.mark.parametrize("model", [
    "qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b",
    "qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b",
])
def test_qwen3_and_qwen35_thinking_off_via_chat_template_kwargs(model):
    cfg = get_run_config(model)
    assert cfg.thinking_off is True
    assert cfg.system_fold is False
    assert "--reasoning-parser" in cfg.serve_flags
    assert "qwen3" in cfg.serve_flags
    body = extra_body_for(cfg)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in body


@pytest.mark.parametrize("model", ["nemotron-3-nano-4b", "nemotron-3-nano-30b-a3b"])
def test_nemotron_thinking_off_uses_builtin_parser_no_plugin(model):
    # D-088 root-cause fix (2026-07-21): the prior custom "nano_v3" name +
    # external plugin-fetch precondition was the actual cause of the rich
    # sweep's 100%-empty-output failure for nemotron-3-nano-4b -- switched to
    # vLLM's BUILT-IN "nemotron_v3" parser name (no plugin file needed).
    cfg = get_run_config(model)
    assert cfg.thinking_off is True
    assert cfg.risky is True  # still pending a live cluster dry-run of this fix
    assert cfg.serve_flags == ("--reasoning-parser", "nemotron_v3")
    assert "--reasoning-parser-plugin" not in cfg.serve_flags
    body = extra_body_for(cfg)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


# ---- Group C: risky -- validate before the sweep ---------------------------------------- #

@pytest.mark.parametrize("model", ["gemma-4-e4b-it", "gemma-4-31b-it"])
def test_gemma4_risky_system_fold_and_reasoning_fallback_no_blind_thinking_off(model):
    cfg = get_run_config(model)
    assert cfg.risky is True
    assert cfg.system_fold is True
    # per policy: do NOT blindly send enable_thinking=false for gemma-4
    assert cfg.thinking_off is False
    assert cfg.output_channel == "content_with_reasoning_fallback"
    assert "gemma4" in cfg.serve_flags


# ---- gemma-4-31b-it multimodal max_num_batched_tokens fix (2026-07-26) ------------------- #
#
# Grounded in the live cluster log
# (/juice2/scr2/phoongkz/csb_sweep_out/gemma-4-31b-it/vllm_server_herrmann_shard0of8.log):
#   ValueError: Chunked MM input disabled but max_tokens_per_mm_item (2496) is larger than
#   max_num_batched_tokens (2048). Please increase max_num_batched_tokens.
# gemma-4-31b-it is the DENSE 31B checkpoint and is genuinely multimodal at the vision-tower
# level (unlike -e4b-it/-26b-a4b-it, which run fine at the family default and must NOT be
# perturbed by this fix -- see the "unaffected" test below).

def test_gemma_4_31b_it_gets_max_num_batched_tokens_override():
    cfg = get_run_config("gemma-4-31b-it")
    # inherits the family's own reasoning-parser flags...
    assert cfg.serve_flags[:2] == ("--reasoning-parser", "gemma4")
    # ...PLUS the model-specific fix, safely above the observed 2496 floor.
    assert "--max-num-batched-tokens" in cfg.serve_flags
    idx = cfg.serve_flags.index("--max-num-batched-tokens")
    assert int(cfg.serve_flags[idx + 1]) >= 2496


def test_gemma_4_31b_it_override_does_not_leak_to_other_gemma4_family_members():
    """The fix is gated to gemma-4-31b-it BY NAME, not the whole gemma4 family --
    gemma-4-e4b-it (and any other ^gemma-4- match, e.g. gemma-4-26b-a4b-it) must keep the
    EXACT pre-fix serve_flags (already banked/working; must not be touched)."""
    for model in ("gemma-4-e4b-it", "gemma-4-26b-a4b-it"):
        cfg = get_run_config(model)
        assert cfg.serve_flags == ("--reasoning-parser", "gemma4")
        assert "--max-num-batched-tokens" not in cfg.serve_flags


@pytest.mark.parametrize("model", ["osim-4b", "osim-4b-mid", "osim-8b", "osim-8b-mid"])
def test_osim_treated_as_qwen3_but_flagged_risky_unverified(model):
    cfg = get_run_config(model)
    assert cfg.risky is True
    assert cfg.thinking_off is True
    assert cfg.system_fold is False
    body = extra_body_for(cfg)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_gpt_oss_is_an_inherent_reasoner_final_channel_low_effort():
    cfg = get_run_config("gpt-oss-20b")
    assert cfg.risky is True
    assert cfg.thinking_off is False          # can't disable, only minimize
    assert cfg.output_channel == "final"
    assert cfg.reasoning_effort == "low"
    assert "openai_gptoss" in cfg.serve_flags
    body = extra_body_for(cfg)
    assert body["reasoning_effort"] == "low"
    assert "chat_template_kwargs" not in body


# ---- Mistral/Ministral quirk ------------------------------------------------------------- #

@pytest.mark.parametrize("model", [
    "ministral-3-3b-instruct-2512", "ministral-3-8b-instruct-2512",
    "ministral-3-14b-instruct-2512",
])
def test_ministral_instruct_variant_no_thinking_no_fold(model):
    cfg = get_run_config(model)
    assert cfg.thinking_off is False
    assert cfg.system_fold is False
    assert "Instruct" in cfg.notes and "Reasoning" in cfg.notes  # the quirk is documented


def test_ministral_reasoning_variant_is_not_in_roster_and_is_unmapped():
    """We only ever serve -Instruct-2512; a -Reasoning-2512 name is NOT a supported family
    member and must fail loud, not silently fall through to the Instruct policy."""
    with pytest.raises(ValueError, match="no RUN-CONFIG family pattern matches"):
        resolve_family("ministral-3-14b-reasoning-2512")


# ---- extra_body_for defaults -------------------------------------------------------------- #

def test_extra_body_for_group_a_is_empty():
    cfg = get_run_config("llama-3.1-8b-instruct")
    assert extra_body_for(cfg) == {}


# ---- Falcon3 / Falcon-H1R top-up (2026-07-22) --------------------------------------------- #

@pytest.mark.parametrize("model", ["falcon3-7b-instruct", "falcon3-10b-instruct"])
def test_falcon3_is_standard_non_reasoner_path(model):
    """falcon3-* is plain Llama-arch instruct -- Group A, no thinking, no system fold,
    not risky. Same standard path as any other Llama-family drop-in."""
    cfg = get_run_config(model)
    assert cfg.risky is False
    assert cfg.thinking_off is False
    assert cfg.system_fold is False
    assert cfg.serve_flags == ()
    assert cfg.output_channel == "content"
    assert extra_body_for(cfg) == {}


def test_falcon_h1r_uses_the_reasoning_path_not_falcon3s():
    """falcon-h1r-7b must resolve to its OWN family, distinct from falcon3 -- it's an
    inherent reasoner (hybrid Transformer+Mamba2, always-on <think> chain-of-thought),
    not a drop-in instruct model."""
    assert resolve_family("falcon-h1r-7b") != resolve_family("falcon3-7b-instruct")
    cfg = get_run_config("falcon-h1r-7b")
    assert cfg.risky is True
    # inherent reasoner like gpt-oss: no enable_thinking toggle exists for this model,
    # so thinking_off stays False (there's nothing to disable via chat_template_kwargs).
    assert cfg.thinking_off is False
    assert cfg.system_fold is False
    assert cfg.serve_flags == ("--reasoning-parser", "deepseek_r1")
    # reuses the generic offline reasoner.extract_reasoning path (qwen3/nemotron-style),
    # NOT the gpt-oss harmony "final"-channel special case or gemma-4's fallback channel.
    assert cfg.output_channel == "content"
    body = extra_body_for(cfg)
    assert body == {}  # no chat_template_kwargs, no reasoning_effort -- pure serve-side parser


def test_falcon3_and_falcon_h1r_do_not_collide_with_each_other_or_other_families():
    assert resolve_family("falcon3-7b-instruct") == "falcon3"
    assert resolve_family("falcon3-10b-instruct") == "falcon3"
    assert resolve_family("falcon-h1r-7b") == "falconh1r"


# ---- min_max_tokens / effective_max_tokens (2026-07-22, falcon-h1r-7b dry-run fix, D-090) - #

def test_falcon_h1r_min_max_tokens_floor_is_8192():
    """The dry-run (cluster job 16305709) truncated every completion at the
    generic 1024-token herrmann default before the <think> trace ever closed --
    this floor is the fix. 8192 is a generous, non-closed-form estimate (see
    the registry's notes for the full writeup), not yet re-validated live."""
    cfg = get_run_config("falcon-h1r-7b")
    assert cfg.min_max_tokens == 8192


@pytest.mark.parametrize("model", [
    "llama-3.1-8b-instruct", "qwen3.5-4b", "gpt-oss-20b", "gemma-4-e4b-it",
    "nemotron-3-nano-4b", "osim-4b", "falcon3-7b-instruct",
])
def test_min_max_tokens_defaults_to_none_for_every_other_family(model):
    """Every family except falconh1r must leave min_max_tokens unset -- a
    generation-budget floor is a NEW, opt-in knob; it must not silently start
    affecting any other model's existing max_tokens behavior."""
    cfg = get_run_config(model)
    assert cfg.min_max_tokens is None


def test_effective_max_tokens_raises_requested_up_to_the_floor():
    cfg = RunConfig(family="synthetic", min_max_tokens=8192)
    assert effective_max_tokens(cfg, 1024) == 8192
    assert effective_max_tokens(cfg, 512) == 8192


def test_effective_max_tokens_never_lowers_a_caller_request_above_the_floor():
    cfg = RunConfig(family="synthetic", min_max_tokens=8192)
    assert effective_max_tokens(cfg, 16384) == 16384
    assert effective_max_tokens(cfg, 8192) == 8192  # exactly at the floor: unchanged


def test_effective_max_tokens_is_a_no_op_when_floor_unset():
    cfg = RunConfig(family="synthetic")  # min_max_tokens defaults to None
    assert effective_max_tokens(cfg, 512) == 512
    assert effective_max_tokens(cfg, 1024) == 1024
