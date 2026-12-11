"""Hermetic tests for vllm_server_launch.py -- no real subprocess/network.
Regression test for a live bug caught in the 2026-07-16 smoke run: without
`--served-model-name`, vLLM registers the model under a name derived from
`model_path` and 404s on any client request naming a DIFFERENT `model=`
string ("The model `X` does not exist"), even though the server is healthy.

`launch_server_for_model` tests below cover the RUN-CONFIG wiring (2026-07-16):
`vllm serve` gets the per-family reasoning-parser/plugin flags from
`probe/run_config.py`, so the cluster launch and the client's message-prep
policy share ONE source of truth (methodology/thinking-mode-policy.md)."""
from __future__ import annotations
import pytest
from unittest.mock import patch

from llm.vllm_server_launch import launch_server, launch_server_for_model


def test_launch_server_passes_served_model_name_matching_client_convention():
    with patch("subprocess.Popen") as mock_popen:
        launch_server("/nlp/scr/phoongkz/models/qwen3-0.6b", port=8123,
                     served_model_name="qwen3-0.6b")
        args = mock_popen.call_args[0][0]
        assert "--served-model-name" in args
        idx = args.index("--served-model-name")
        assert args[idx + 1] == "qwen3-0.6b"


def test_launch_server_without_served_model_name_omits_the_flag():
    """Documents the DANGEROUS default (back-compat) -- callers MUST pass
    served_model_name explicitly, matching whatever the client's `model=`
    field will send."""
    with patch("subprocess.Popen") as mock_popen:
        launch_server("/nlp/scr/phoongkz/models/qwen3-0.6b", port=8123)
        args = mock_popen.call_args[0][0]
        assert "--served-model-name" not in args


def test_launch_server_includes_enable_prefix_caching_by_default():
    with patch("subprocess.Popen") as mock_popen:
        launch_server("/some/model", port=8000, served_model_name="m")
        args = mock_popen.call_args[0][0]
        assert "--enable-prefix-caching" in args


def test_launch_server_includes_trust_remote_code_by_default():
    """Regression: live dry-run bug (2026-07-16) -- nemotron-3-nano-4b's `vllm serve`
    crashed with 'contains custom code which must be executed ... pass
    trust_remote_code=True', because this SERVER launch path had no such default at
    all -- unlike `probe/vllm_backend.py`'s offline `VLLMBatchClient`, which already
    defaults trust_remote_code=True (VLLM_TRUST_REMOTE_CODE env, default "1"). Mirror
    that existing, already-relied-upon default here so the two vLLM entry points
    don't silently diverge on a family (nemotron-3-nano, Nemotron-H arch) that
    NEEDS it to load at all."""
    with patch("subprocess.Popen") as mock_popen:
        launch_server("/some/model", port=8000, served_model_name="m")
        args = mock_popen.call_args[0][0]
        assert "--trust-remote-code" in args


def test_launch_server_trust_remote_code_false_omits_the_flag():
    with patch("subprocess.Popen") as mock_popen:
        launch_server("/some/model", port=8000, served_model_name="m",
                     trust_remote_code=False)
        args = mock_popen.call_args[0][0]
        assert "--trust-remote-code" not in args


# --------------------------------------------------------------------------- #
# launch_server_for_model -- single source of truth with games/client.py's policy
# --------------------------------------------------------------------------- #

def test_launch_server_for_model_always_sets_served_model_name():
    with patch("subprocess.Popen") as mock_popen:
        launch_server_for_model("/models/qwen3.5-4b", "qwen3.5-4b", port=8123)
        args = mock_popen.call_args[0][0]
        idx = args.index("--served-model-name")
        assert args[idx + 1] == "qwen3.5-4b"


def test_launch_server_for_model_qwen35_emits_reasoning_parser_qwen3():
    with patch("subprocess.Popen") as mock_popen:
        launch_server_for_model("/models/qwen3.5-4b", "qwen3.5-4b", port=8123)
        args = mock_popen.call_args[0][0]
        idx = args.index("--reasoning-parser")
        assert args[idx + 1] == "qwen3"


def test_launch_server_for_model_gemma4_emits_reasoning_parser_gemma4():
    with patch("subprocess.Popen") as mock_popen:
        launch_server_for_model("/models/gemma-4-e4b-it", "gemma-4-e4b-it", port=8123)
        args = mock_popen.call_args[0][0]
        idx = args.index("--reasoning-parser")
        assert args[idx + 1] == "gemma4"


def test_launch_server_for_model_gpt_oss_emits_reasoning_parser_openai_gptoss():
    with patch("subprocess.Popen") as mock_popen:
        launch_server_for_model("/models/gpt-oss-20b", "gpt-oss-20b", port=8123)
        args = mock_popen.call_args[0][0]
        idx = args.index("--reasoning-parser")
        assert args[idx + 1] == "openai_gptoss"


def test_launch_server_for_model_nemotron_emits_builtin_parser_no_plugin():
    # D-088 root-cause fix (2026-07-21): switched to vLLM's BUILT-IN
    # "nemotron_v3" reasoning-parser name -- no plugin file/flag needed
    # (probe/run_config.py's nemotron3nano notes have the full writeup).
    with patch("subprocess.Popen") as mock_popen:
        launch_server_for_model("/models/nemotron-3-nano-4b", "nemotron-3-nano-4b", port=8123)
        args = mock_popen.call_args[0][0]
        assert args[args.index("--reasoning-parser") + 1] == "nemotron_v3"
        assert "--reasoning-parser-plugin" not in args


def test_launch_server_for_model_group_a_family_emits_no_reasoning_flags():
    """gemma-3 (Group A, no thinking mode) must not pick up any reasoning-parser flag --
    serve_flags for this family is empty; system_fold is a message-prep concern, not a
    `vllm serve` flag."""
    with patch("subprocess.Popen") as mock_popen:
        launch_server_for_model("/models/gemma-3-4b-it", "gemma-3-4b-it", port=8123)
        args = mock_popen.call_args[0][0]
        assert "--reasoning-parser" not in args


def test_launch_server_for_model_merges_caller_extra_args_after_family_flags():
    with patch("subprocess.Popen") as mock_popen:
        launch_server_for_model("/models/qwen3.5-4b", "qwen3.5-4b", port=8123,
                                extra_args=["--guided-json"])
        args = mock_popen.call_args[0][0]
        assert "--reasoning-parser" in args
        assert "--guided-json" in args


def test_launch_server_for_model_raises_on_unmapped_model():
    with pytest.raises(ValueError, match="no RUN-CONFIG family pattern matches"):
        launch_server_for_model("/models/whatever", "totally-unknown-model-9000", port=8123)


def test_launch_server_for_model_raises_on_explicitly_dropped_gemma_4_12b():
    with pytest.raises(ValueError, match="DROPPED"):
        launch_server_for_model("/models/gemma-4-12b-it", "gemma-4-12b-it", port=8123)


# --------------------------------------------------------------------------- #
# NO data-parallel fan-out (2026-07-18, DROPPED -- Khang's design pivot):
# `--data-parallel-size` never reached readiness within a 1800s ceiling on the
# cluster's pinned vLLM 0.19.0 (a single-node, unresolved readiness bug) --
# REPLACED by application-level sharding (N independent plain tp-only jobs,
# `games/herrmann.py`'s `dispatch_gids` + `runner/run_full.py`'s
# `--shard-index`/`--shard-count`). These regression tests prove the flag can
# NEVER be emitted by this launcher anymore -- `launch_server`/
# `launch_server_for_model` don't even accept a `data_parallel_size` kwarg.
# --------------------------------------------------------------------------- #

def test_launch_server_never_emits_data_parallel_flag():
    with patch("subprocess.Popen") as mock_popen:
        launch_server("/some/model", port=8000, served_model_name="m")
        args = mock_popen.call_args[0][0]
        assert "--data-parallel-size" not in args


def test_launch_server_rejects_data_parallel_size_kwarg():
    with pytest.raises(TypeError):
        launch_server("/some/model", port=8000, served_model_name="m",
                     data_parallel_size=4)


def test_launch_server_for_model_rejects_data_parallel_size_kwarg():
    with pytest.raises(TypeError):
        launch_server_for_model("/models/qwen3.5-4b", "qwen3.5-4b", port=8123,
                                data_parallel_size=2)
