"""Hermetic tests for VLLMOfflineClient (games/client.py) -- the in-process
vLLM engine counterpart to VLLMServerClient. No network, no real vLLM/GPU:
a FakeLLM (same convention as probe/tests/test_vllm.py) stands in for
`vllm.LLM.chat`, and `VLLMOfflineClient` is constructed through its
`batch_client=` injection seam (wraps a `VLLMBatchClient` built with
`llm=FakeLLM()` -- probe/tests/test_vllm.py's own injection seam) so no real
model ever loads.

The parity claim under test: for the SAME RunConfig, VLLMOfflineClient's
`ModelResponse` mapping (text / stop_reason / usage) must match what
VLLMServerClient (games/client.py, HTTP-server path) would have produced for
the same finish_reason / content / reasoning_content shape -- this is the
core "must get this identical" requirement (offline is additive, not a
science change).
"""
from __future__ import annotations
import types

import pytest

from games.engine import Conversation
from llm.run_config import get_run_config, RunConfig
from llm.vllm_backend import VLLMBatchClient


class _FakeComp:
    def __init__(self, text, reasoning_content=None, finish_reason="stop"):
        self.text = text
        self.token_ids = [1, 2, 3]
        self.finish_reason = finish_reason
        if reasoning_content is not None:
            self.reasoning_content = reasoning_content


class _FakeOut:
    def __init__(self, text, reasoning_content=None, finish_reason="stop"):
        self.outputs = [_FakeComp(text, reasoning_content=reasoning_content,
                                  finish_reason=finish_reason)]
        self.prompt_token_ids = list(range(10))
        self.num_cached_tokens = 4


class FakeLLM:
    """Mirrors probe/tests/test_vllm.py's FakeLLM -- records batch sizes,
    echoes a canned reply (or a per-call override) for every conversation."""

    def __init__(self, reply="reply", finish_reason="stop", reasoning_content=None,
                per_call=None):
        self.reply = reply
        self.finish_reason = finish_reason
        self.reasoning_content = reasoning_content
        self.per_call = per_call   # optional list[_FakeOut] to return verbatim
        self.calls: list[list] = []       # each call's convos (for message-shape asserts)

    def chat(self, convos, sampling_params=None, use_tqdm=False, chat_template_kwargs=None):
        self.calls.append(convos)
        if self.per_call is not None:
            return self.per_call
        return [_FakeOut(self.reply, reasoning_content=self.reasoning_content,
                         finish_reason=self.finish_reason) for _ in convos]


def _convo(cid, system=("RULES",), user="Round 1."):
    c = Conversation(convo_id=cid, system=list(system))
    c.append_user(user)
    return c


def _offline_client(llm, run_config=None):
    from games.client import VLLMOfflineClient
    batch = VLLMBatchClient(model="fake", llm=llm)
    return VLLMOfflineClient("fake", run_config=run_config, batch_client=batch)


# ---- basic conversation-mode wiring --------------------------------------- #

def test_complete_conversation_batch_one_call_per_batch():
    llm = FakeLLM(reply="hello")
    client = _offline_client(llm)
    convo = _convo("c1")
    out = client.complete_conversation_batch([("c1", convo)])
    assert out["c1"].text == "hello"
    assert len(llm.calls) == 1
    assert len(llm.calls[0]) == 1


def test_multiple_conversations_batch_in_one_llm_chat_call():
    llm = FakeLLM(reply="ok")
    client = _offline_client(llm)
    convos = [_convo(f"c{i}") for i in range(5)]
    out = client.complete_conversation_batch([(c.convo_id, c) for c in convos])
    assert len(out) == 5
    assert all(r.text == "ok" for r in out.values())
    assert len(llm.calls) == 1                 # ONE batched llm.chat, not 5
    assert len(llm.calls[0]) == 5


def test_default_run_config_keeps_system_role_unfolded():
    llm = FakeLLM(reply="ok")
    client = _offline_client(llm)
    convo = _convo("c1", system=("RULES",))
    client.complete_conversation_batch([("c1", convo)])
    msgs = llm.calls[0][0]
    assert msgs[0] == {"role": "system", "content": "RULES"}


# ---- RunConfig parity: system_fold (gemma) -------------------------------- #

def test_gemma_run_config_folds_system_into_first_user_turn():
    llm = FakeLLM(reply="ok")
    cfg = get_run_config("gemma-3-4b-it")
    client = _offline_client(llm, run_config=cfg)
    convo = _convo("c1", system=("RULES", "PERSONA"))
    client.complete_conversation_batch([("c1", convo)])
    msgs = llm.calls[0][0]
    roles = [m["role"] for m in msgs]
    assert "system" not in roles
    assert msgs[0] == {"role": "user", "content": "RULES\n\nPERSONA\n\nRound 1."}


def test_non_gemma_run_config_keeps_system_role():
    llm = FakeLLM(reply="ok")
    cfg = get_run_config("llama-3.1-8b-instruct")
    client = _offline_client(llm, run_config=cfg)
    convo = _convo("c1")
    client.complete_conversation_batch([("c1", convo)])
    msgs = llm.calls[0][0]
    assert msgs[0] == {"role": "system", "content": "RULES"}


# ---- RunConfig parity: output_channel ------------------------------------- #

def test_content_with_reasoning_fallback_folds_when_text_empty():
    # gemma-4 family: content_with_reasoning_fallback -- empty text falls back
    # to reasoning_content (mirrors probe/vllm_backend.py::_map_outputs and
    # VLLMServerClient._parse's identical fold-in).
    llm = FakeLLM(reply="", reasoning_content='{"action": {"deduct": 1}}')
    cfg = RunConfig(family="gemma4", system_fold=True,
                    output_channel="content_with_reasoning_fallback")
    client = _offline_client(llm, run_config=cfg)
    out = client.complete_conversation_batch([("c1", _convo("c1"))])
    assert out["c1"].text == '{"action": {"deduct": 1}}'


def test_final_channel_never_falls_back_even_when_empty():
    # gpt-oss family: output_channel="final" must NOT paper over an empty
    # final answer with the analysis/reasoning text -- exact mirror of
    # VLLMServerClient's test_gpt_oss_never_falls_back_to_reasoning_content_
    # even_if_final_is_empty (games/tests/test_client_run_config.py).
    llm = FakeLLM(reply="", reasoning_content="scratch reasoning, not the answer")
    cfg = RunConfig(family="gptoss", output_channel="final", reasoning_effort="low")
    client = _offline_client(llm, run_config=cfg)
    out = client.complete_conversation_batch([("c1", _convo("c1"))])
    assert out["c1"].text == ""


def test_default_content_channel_never_falls_back():
    llm = FakeLLM(reply="", reasoning_content="should never surface")
    client = _offline_client(llm)   # default RunConfig: output_channel="content"
    out = client.complete_conversation_batch([("c1", _convo("c1"))])
    assert out["c1"].text == ""


def test_content_channel_prefers_text_when_both_present():
    llm = FakeLLM(reply="main answer", reasoning_content="scratch work")
    cfg = RunConfig(family="gemma4", output_channel="content_with_reasoning_fallback")
    client = _offline_client(llm, run_config=cfg)
    out = client.complete_conversation_batch([("c1", _convo("c1"))])
    assert out["c1"].text == "main answer"


# ---- reasoner-based extraction in conversation-mode (2026-07-20 nemotron
# offline fix) ---------------------------------------------------------- #
# `complete_conversation_batch` calls `self._batch.llm.chat(...)` DIRECTLY --
# it does NOT go through `VLLMBatchClient.complete_batch`/`_map_outputs` --
# so it needs its OWN reasoning-parser split, reusing `self._batch._reasoner`
# (built by `VLLMBatchClient`). This is the actual live path Herrmann
# (multi-turn) runs through; `test_bundle_mode_delegates_to_wrapped_batch_client`
# above covers the OTHER (bundle-mode / Romano-Dorrough) path, which already
# goes through `VLLMBatchClient.complete_batch` and picks up the fix there.

class _FakeReasonerForOffline:
    def __init__(self, tokenizer, split=(None, None)):
        self.tokenizer = tokenizer
        self._split = split

    def extract_reasoning(self, model_output, request):
        return self._split


def _offline_client_with_reasoner(llm, reasoner, run_config=None):
    from games.client import VLLMOfflineClient
    batch = VLLMBatchClient(model="fake", llm=llm, reasoner=reasoner)
    return VLLMOfflineClient("fake", run_config=run_config, batch_client=batch)


def test_conversation_batch_strips_reasoning_via_reasoner():
    reasoner = _FakeReasonerForOffline("tok", split=("cot", '{"deduct":{"Player B":2}}'))
    llm = FakeLLM(reply='<think>cot</think>{"deduct":{"Player B":2}}')
    client = _offline_client_with_reasoner(llm, reasoner)
    out = client.complete_conversation_batch([("c1", _convo("c1"))])
    assert out["c1"].text == '{"deduct":{"Player B":2}}'


def test_conversation_batch_reasoner_falls_back_to_raw_text_when_truncated():
    # No closing think-tag yet -- extract_reasoning yields no content; keep
    # the raw text so a downstream JSON parse fails informatively.
    reasoner = _FakeReasonerForOffline("tok", split=("still thinking", None))
    llm = FakeLLM(reply="<think>still thinking")
    client = _offline_client_with_reasoner(llm, reasoner)
    out = client.complete_conversation_batch([("c1", _convo("c1"))])
    assert out["c1"].text == "<think>still thinking"


def test_conversation_batch_no_reasoner_is_byte_identical():
    # Default (every non-reasoning model, `self._batch._reasoner is None`):
    # behavior must stay byte-for-byte unchanged.
    llm = FakeLLM(reply="plain answer")
    client = _offline_client(llm)
    out = client.complete_conversation_batch([("c1", _convo("c1"))])
    assert out["c1"].text == "plain answer"


# ---- gpt-oss harmony extraction in conversation-mode (2026-07-21, D-088) --- #
# `complete_conversation_batch` calls `self._map_one` directly (NOT
# `llm.vllm_backend._map_outputs`) -- it needs its OWN gpt-oss special-case,
# mirroring the one in `probe/vllm_backend.py`. `GptOssReasoningParser.
# extract_reasoning` unconditionally raises `NotImplementedError` in real
# vLLM 0.19.0; a fake reasoner that does the same proves `_map_one` never
# calls it for this family (it crashed on EVERY completion before this fix --
# the actual cause of the rich sweep's 100% transport-error rate).

class _RaisingGptOssReasonerOffline:
    def extract_reasoning(self, model_output, request):
        raise NotImplementedError(
            "gpt-oss has a special branch for parsing reasoning in "
            "non-streaming mode. This method shouldn't be used.")


def test_conversation_batch_gptoss_never_calls_extract_reasoning(monkeypatch):
    import games.client as gc

    monkeypatch.setattr(gc, "_extract_gptoss_content",
                        lambda token_ids: ("some analysis", "final answer"))
    llm = FakeLLM(reply="raw harmony text")
    cfg = get_run_config("gpt-oss-20b")
    client = _offline_client_with_reasoner(llm, _RaisingGptOssReasonerOffline(), run_config=cfg)
    out = client.complete_conversation_batch([("c1", _convo("c1"))])
    assert out["c1"].text == "final answer"   # would have raised if extract_reasoning fired


def test_conversation_batch_gptoss_falls_back_to_reasoning_when_final_empty(monkeypatch):
    import games.client as gc

    monkeypatch.setattr(gc, "_extract_gptoss_content",
                        lambda token_ids: ("I will transfer 80 points", ""))
    llm = FakeLLM(reply="raw")
    cfg = get_run_config("gpt-oss-20b")
    client = _offline_client(llm, run_config=cfg)
    out = client.complete_conversation_batch([("c1", _convo("c1"))])
    assert out["c1"].text == "I will transfer 80 points"


def test_conversation_batch_gptoss_falls_back_to_raw_text_when_both_empty(monkeypatch):
    import games.client as gc

    monkeypatch.setattr(gc, "_extract_gptoss_content", lambda token_ids: ("", ""))
    llm = FakeLLM(reply="raw fallback text")
    cfg = get_run_config("gpt-oss-20b")
    client = _offline_client(llm, run_config=cfg)
    out = client.complete_conversation_batch([("c1", _convo("c1"))])
    assert out["c1"].text == "raw fallback text"


def test_conversation_batch_threads_chat_template_kwargs_to_reasoner():
    # nemotron3nano's thinking_off=True -> enable_thinking=False -- the
    # reasoner needs this on its request stub too (NemotronV3's own
    # enable_thinking swap logic reads `request.chat_template_kwargs`).
    seen: dict = {}

    class _RecordingReasoner:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def extract_reasoning(self, model_output, request):
            seen["chat_template_kwargs"] = request.chat_template_kwargs
            return None, model_output

    llm = FakeLLM(reply="answer")
    cfg = RunConfig(family="nemotron3nano", thinking_off=True)
    client = _offline_client_with_reasoner(llm, _RecordingReasoner("tok"), run_config=cfg)
    client.complete_conversation_batch([("c1", _convo("c1"))])
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}


# ---- finish_reason -> transport_status_c parity --------------------------- #

@pytest.mark.parametrize("finish_reason", ["stop", "length", "abort"])
def test_finish_reason_passed_through_unmodified(finish_reason):
    llm = FakeLLM(reply="x", finish_reason=finish_reason)
    client = _offline_client(llm)
    out = client.complete_conversation_batch([("c1", _convo("c1"))])
    assert out["c1"].stop_reason == finish_reason


# ---- usage extraction ------------------------------------------------------ #

def test_usage_input_output_tokens_extracted():
    llm = FakeLLM(reply="x")
    client = _offline_client(llm)
    out = client.complete_conversation_batch([("c1", _convo("c1"))])
    assert out["c1"].usage == {"input_tokens": 10, "output_tokens": 3}


# ---- per-item exception isolation ----------------------------------------- #

def test_one_bad_output_does_not_sink_the_whole_batch():
    """A malformed vLLM output for ONE item (e.g. missing `.outputs`) must not
    prevent the other items' already-decoded results from coming back --
    mirrors VLLMServerClient.complete_conversation_batch's per-item isolation
    (games/client.py, `fut.result()` try/except)."""

    class _BrokenOut:
        outputs = []   # empty -- indexing [0] raises IndexError in _map_one

    class _BrokenPerCallLLM(FakeLLM):
        def chat(self, convos, sampling_params=None, use_tqdm=False,
                 chat_template_kwargs=None):
            self.calls.append(convos)
            return [_FakeOut("good"), _BrokenOut()]

    llm = _BrokenPerCallLLM()
    client = _offline_client(llm)
    convo_a, convo_b = _convo("good"), _convo("bad")
    out = client.complete_conversation_batch([("good", convo_a), ("bad", convo_b)])
    assert out["good"].text == "good"
    assert out["bad"].stop_reason == "error"


def test_conversation_message_build_failure_isolated_per_item(monkeypatch):
    """If building ONE conversation's messages raises (a bug upstream, not a
    vLLM-level failure), the other items must still batch through llm.chat
    normally -- the failing item gets an error ModelResponse instead of
    killing the whole call."""
    import games.client as client_mod

    real_fn = client_mod.conversation_to_openai_messages

    def _flaky(convo):
        if convo.convo_id == "bad":
            raise ValueError("boom")
        return real_fn(convo)

    monkeypatch.setattr(client_mod, "conversation_to_openai_messages", _flaky)

    llm = FakeLLM(reply="good")
    client = _offline_client(llm)
    out = client.complete_conversation_batch(
        [("good", _convo("good")), ("bad", _convo("bad"))])
    assert out["good"].text == "good"
    assert out["bad"].stop_reason == "error"
    assert len(llm.calls[0]) == 1   # only the good item reached llm.chat


def test_empty_items_returns_empty_dict_no_llm_call():
    llm = FakeLLM()
    client = _offline_client(llm)
    assert client.complete_conversation_batch([]) == {}
    assert llm.calls == []


# ---- reasoning_effort threading (gpt-oss) ---------------------------------- #

def test_reasoning_effort_threads_to_chat_template_kwargs():
    captured = {}

    class _CapturingLLM(FakeLLM):
        def chat(self, convos, sampling_params=None, use_tqdm=False,
                 chat_template_kwargs=None):
            captured["chat_template_kwargs"] = chat_template_kwargs
            self.calls.append(convos)
            return [_FakeOut("x") for _ in convos]

    llm = _CapturingLLM()
    cfg = RunConfig(family="gptoss", output_channel="final", reasoning_effort="low")
    client = _offline_client(llm, run_config=cfg)
    client.complete_conversation_batch([("c1", _convo("c1"))])
    assert captured["chat_template_kwargs"] == {"reasoning_effort": "low"}


def test_thinking_off_threads_enable_thinking_false():
    captured = {}

    class _CapturingLLM(FakeLLM):
        def chat(self, convos, sampling_params=None, use_tqdm=False,
                 chat_template_kwargs=None):
            captured["chat_template_kwargs"] = chat_template_kwargs
            self.calls.append(convos)
            return [_FakeOut("x") for _ in convos]

    llm = _CapturingLLM()
    cfg = get_run_config("qwen3.5-4b")
    client = _offline_client(llm, run_config=cfg)
    client.complete_conversation_batch([("c1", _convo("c1"))])
    assert captured["chat_template_kwargs"] == {"enable_thinking": False}


# ---- max_num_seqs resolution (2026-07-19 spec refinement) ----------------- #
# NOTE: these tests exercise REAL VLLMOfflineClient/VLLMBatchClient construction
# (no batch_client= injection) against a FAKE `vllm` module in sys.modules --
# same pattern as probe/tests/test_vllm.py's test_reasoning_parser_threads_to_
# llm_kwargs -- because the resolution order (arg > env > default) is decided
# INSIDE __init__, before the batch_client injection seam would even apply.

def _install_fake_vllm(monkeypatch):
    import sys
    import types

    captured: dict = {}

    class _FakeRealLLM:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def get_tokenizer(self):
            # Only reached when a real (non-injected) VLLMOfflineClient is
            # constructed with `reasoning_parser` set (2026-07-20 fix) --
            # `_build_reasoner` needs SOME tokenizer to hand the reasoner
            # class; the max_num_seqs tests never set reasoning_parser so
            # never call this.
            return "fake-tokenizer"

    class _FakeSamplingParams:
        def __init__(self, **kwargs):
            pass

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = _FakeRealLLM
    fake_vllm.SamplingParams = _FakeSamplingParams
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    return captured


def test_max_num_seqs_defaults_to_512_when_unset(monkeypatch):
    monkeypatch.delenv("VLLM_MAX_NUM_SEQS", raising=False)
    captured = _install_fake_vllm(monkeypatch)
    from games.client import VLLMOfflineClient
    VLLMOfflineClient("fake-model")
    assert captured["max_num_seqs"] == 512


def test_max_num_seqs_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("VLLM_MAX_NUM_SEQS", "256")
    captured = _install_fake_vllm(monkeypatch)
    from games.client import VLLMOfflineClient
    VLLMOfflineClient("fake-model")
    assert captured["max_num_seqs"] == 256


def test_max_num_seqs_explicit_arg_overrides_env_var(monkeypatch):
    monkeypatch.setenv("VLLM_MAX_NUM_SEQS", "256")
    captured = _install_fake_vllm(monkeypatch)
    from games.client import VLLMOfflineClient
    VLLMOfflineClient("fake-model", max_num_seqs=128)
    assert captured["max_num_seqs"] == 128


def test_max_num_seqs_explicit_arg_used_when_no_env_var(monkeypatch):
    monkeypatch.delenv("VLLM_MAX_NUM_SEQS", raising=False)
    captured = _install_fake_vllm(monkeypatch)
    from games.client import VLLMOfflineClient
    VLLMOfflineClient("fake-model", max_num_seqs=64)
    assert captured["max_num_seqs"] == 64


# ---- bundle-mode / single-shot drop-in delegate to the wrapped batch client - #

def test_bundle_mode_delegates_to_wrapped_batch_client():
    from llm.prompt import PromptBundle
    llm = FakeLLM(reply="bundle-reply")
    client = _offline_client(llm)
    bundle = PromptBundle(block1="RULES", block2="PERSONA", block3="Decide.")
    out = client.complete_batch([("x", bundle)])
    assert out["x"].text == "bundle-reply"


# ---- min_max_tokens floor (2026-07-22, falcon-h1r-7b dry-run fix, D-090) ------------------ #
# The herrmann call site's own default (1024) is exactly what truncated the real dry-run's
# <think> trace mid-sentence -- the family floor must raise the EFFECTIVE max_tokens the
# offline engine is asked for, regardless of which of the three public methods was called.

def _make_params_spy(monkeypatch):
    """Captures the `max_tokens` VLLMBatchClient._make_params was actually invoked with,
    without needing a real SamplingParams/vllm import."""
    captured: dict = {}
    import llm.vllm_backend as vb
    real_make_params = vb.VLLMBatchClient._make_params

    def _spy(self, temperature, max_tokens):
        captured["max_tokens"] = max_tokens
        return real_make_params(self, temperature, max_tokens)
    monkeypatch.setattr(vb.VLLMBatchClient, "_make_params", _spy)
    return captured


def test_falcon_h1r_bumps_max_tokens_up_to_the_floor_conversation_mode(monkeypatch):
    captured = _make_params_spy(monkeypatch)
    llm = FakeLLM(reply="x")
    cfg = get_run_config("falcon-h1r-7b")
    client = _offline_client(llm, run_config=cfg)
    client.complete_conversation_batch([("c1", _convo("c1"))], max_tokens=1024)
    assert captured["max_tokens"] == 8192


def test_falcon_h1r_never_lowers_a_caller_request_already_above_the_floor(monkeypatch):
    captured = _make_params_spy(monkeypatch)
    llm = FakeLLM(reply="x")
    cfg = get_run_config("falcon-h1r-7b")
    client = _offline_client(llm, run_config=cfg)
    client.complete_conversation_batch([("c1", _convo("c1"))], max_tokens=16384)
    assert captured["max_tokens"] == 16384


def test_non_falconh1r_model_conversation_mode_max_tokens_unaffected(monkeypatch):
    captured = _make_params_spy(monkeypatch)
    llm = FakeLLM(reply="x")
    cfg = get_run_config("qwen3.5-4b")
    client = _offline_client(llm, run_config=cfg)
    client.complete_conversation_batch([("c1", _convo("c1"))], max_tokens=1024)
    assert captured["max_tokens"] == 1024


def test_falcon_h1r_bumps_max_tokens_in_bundle_mode():
    from llm.prompt import PromptBundle
    captured = {}

    class _CapturingBatchClient:
        def complete_batch(self, items, *, temperature, max_tokens):
            captured["max_tokens"] = max_tokens
            return {cid: None for cid, _ in items}

    from games.client import VLLMOfflineClient
    cfg = get_run_config("falcon-h1r-7b")
    client = VLLMOfflineClient("fake", run_config=cfg, batch_client=_CapturingBatchClient())
    bundle = PromptBundle(block1="RULES", block2="PERSONA", block3="Decide.")
    client.complete_batch([("x", bundle)], max_tokens=512)
    assert captured["max_tokens"] == 8192


def test_falcon_h1r_bumps_max_tokens_in_complete_single():
    from llm.prompt import PromptBundle
    captured = {}

    class _CapturingBatchClient:
        def complete(self, bundle, *, temperature, max_tokens):
            captured["max_tokens"] = max_tokens
            return None

    from games.client import VLLMOfflineClient
    cfg = get_run_config("falcon-h1r-7b")
    client = VLLMOfflineClient("fake", run_config=cfg, batch_client=_CapturingBatchClient())
    bundle = PromptBundle(block1="RULES", block2="PERSONA", block3="Decide.")
    client.complete(bundle, max_tokens=512)
    assert captured["max_tokens"] == 8192


# ---- reasoning-parser PLUGIN extraction + threading (2026-07-19; nemotron3nano
# no longer uses this mechanism as of 2026-07-21/D-088 -- switched to vLLM's
# BUILT-IN "nemotron_v3" name, see probe/run_config.py's nemotron3nano notes)
# ---------------------------------------------------------------------------- #
# The plugin-file mechanism itself (`_reasoning_parser_plugin_from_serve_flags`
# + `VLLMOfflineClient` threading it into `VLLMBatchClient`) stays generically
# available/tested -- see probe/tests/test_vllm.py's plugin-loading tests for
# the registration-order coverage -- these two tests exercise it via a
# SYNTHETIC RunConfig (not tied to any current roster family) so they keep
# covering the mechanism even though no roster model currently needs it.

def test_reasoning_parser_plugin_from_serve_flags_extracts_configured_plugin():
    from games.client import _reasoning_parser_plugin_from_serve_flags
    cfg = RunConfig(
        family="synthetic_plugin_family", thinking_off=True,
        serve_flags=("--reasoning-parser", "synthetic_v1",
                    "--reasoning-parser-plugin", "synthetic_v1_reasoning_parser.py"))
    assert (_reasoning_parser_plugin_from_serve_flags(cfg)
            == "synthetic_v1_reasoning_parser.py")


def test_reasoning_parser_plugin_from_serve_flags_none_for_non_reasoning_family():
    from games.client import _reasoning_parser_plugin_from_serve_flags
    cfg = get_run_config("llama-3.1-8b-instruct")
    assert _reasoning_parser_plugin_from_serve_flags(cfg) is None


def test_nemotron3nano_no_longer_needs_a_reasoning_parser_plugin():
    # D-088 root-cause fix: the custom "nano_v3" name + external plugin-fetch
    # precondition was the actual cause of the rich sweep's 100% empty output
    # for nemotron-3-nano-4b -- switched to vLLM's BUILT-IN "nemotron_v3" name,
    # which needs no plugin file at all.
    from games.client import (
        _reasoning_parser_from_serve_flags, _reasoning_parser_plugin_from_serve_flags,
    )
    for model in ("nemotron-3-nano-4b", "nemotron-3-nano-30b-a3b"):
        cfg = get_run_config(model)
        assert cfg.family == "nemotron3nano"
        assert _reasoning_parser_from_serve_flags(cfg) == "nemotron_v3"
        assert _reasoning_parser_plugin_from_serve_flags(cfg) is None


def test_offline_client_threads_reasoning_parser_plugin_to_batch_client(monkeypatch, tmp_path):
    # Real VLLMOfflineClient/VLLMBatchClient construction (no batch_client=
    # injection) against a fake `vllm` + `vllm.reasoning`, same pattern as
    # test_max_num_seqs_*'s `_install_fake_vllm` -- the plugin-loading path
    # runs INSIDE __init__, before the injection seam would apply. Uses a
    # SYNTHETIC RunConfig (see the module comment above) since no current
    # roster family needs the plugin mechanism any more.
    import sys

    manager_calls: list[str] = []

    class _FakeReasoner:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def extract_reasoning(self, model_output, request):
            return None, model_output

    class _FakeReasoningParserManager:
        @classmethod
        def import_reasoning_parser(cls, plugin_path):
            manager_calls.append(plugin_path)

        @classmethod
        def get_reasoning_parser(cls, name):
            return _FakeReasoner

    fake_reasoning = types.ModuleType("vllm.reasoning")
    fake_reasoning.ReasoningParserManager = _FakeReasoningParserManager
    monkeypatch.setitem(sys.modules, "vllm.reasoning", fake_reasoning)
    captured = _install_fake_vllm(monkeypatch)

    model_dir = tmp_path / "synthetic-plugin-model"
    model_dir.mkdir()
    plugin_file = model_dir / "synthetic_v1_reasoning_parser.py"
    plugin_file.write_text("# fake plugin\n")

    from games.client import VLLMOfflineClient
    cfg = RunConfig(
        family="synthetic_plugin_family", thinking_off=True,
        serve_flags=("--reasoning-parser", "synthetic_v1",
                    "--reasoning-parser-plugin", "synthetic_v1_reasoning_parser.py"))
    client = VLLMOfflineClient(str(model_dir), run_config=cfg)

    assert manager_calls == [str(plugin_file)]
    assert captured.get("reasoning_parser") == "synthetic_v1"
    # THE crash-preventing fix (2026-07-20, same root cause as
    # probe/tests/test_vllm.py::test_reasoning_parser_plugin_forwarded_to_llm_kwargs):
    # the RESOLVED plugin path must also reach `LLM(**kwargs)` so vLLM's own
    # EngineCore subprocess can re-import it in its own copy of
    # StructuredOutputsConfig -- registering only in this process never
    # crosses the multiprocessing boundary.
    assert captured.get("reasoning_parser_plugin") == str(plugin_file)
    assert isinstance(client._batch._reasoner, _FakeReasoner)


# ---- max_num_batched_tokens (2026-07-26, gemma-4-31b-it OFFLINE follow-up fix) --------- #
# The SERVER fix (9eea4e7) added `--max-num-batched-tokens 4096` to gemma-4-31b-it's
# `serve_flags` ONLY (probe/run_config.py's `_MODEL_SERVE_FLAG_OVERRIDES`); the offline
# `vllm.LLM(...)` engine never received the equivalent constructor kwarg, so gemma-4-31b-it
# on `--backend offline` still hit the SAME `max_tokens_per_mm_item (2496) >
# max_num_batched_tokens (2048)` scheduler-config wall. `_max_num_batched_tokens_from_serve_
# flags` is the single-source-of-truth extraction (mirrors `_reasoning_parser_from_serve_
# flags`) and `VLLMOfflineClient` threads it into `VLLMBatchClient` construction.

def test_max_num_batched_tokens_from_serve_flags_extracts_gemma_4_31b_it_override():
    from games.client import _max_num_batched_tokens_from_serve_flags
    cfg = get_run_config("gemma-4-31b-it")
    assert _max_num_batched_tokens_from_serve_flags(cfg) == 4096


def test_max_num_batched_tokens_from_serve_flags_none_for_untouched_models():
    from games.client import _max_num_batched_tokens_from_serve_flags
    for model in ("gemma-4-e4b-it", "llama-3.1-8b-instruct", "qwen3.5-4b"):
        cfg = get_run_config(model)
        assert _max_num_batched_tokens_from_serve_flags(cfg) is None


def test_offline_client_threads_max_num_batched_tokens_for_gemma_4_31b_it(monkeypatch):
    # Real VLLMOfflineClient/VLLMBatchClient construction (no batch_client=
    # injection) against a fake `vllm` + `vllm.reasoning` -- same pattern as
    # test_max_num_seqs_*'s `_install_fake_vllm` -- the knob is resolved and
    # threaded INSIDE __init__, before the injection seam would even apply.
    import sys

    class _FakeReasoner:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def extract_reasoning(self, model_output, request):
            return None, model_output

    class _FakeReasoningParserManager:
        @classmethod
        def import_reasoning_parser(cls, plugin_path):
            pass

        @classmethod
        def get_reasoning_parser(cls, name):
            return _FakeReasoner

    fake_reasoning = types.ModuleType("vllm.reasoning")
    fake_reasoning.ReasoningParserManager = _FakeReasoningParserManager
    monkeypatch.setitem(sys.modules, "vllm.reasoning", fake_reasoning)
    captured = _install_fake_vllm(monkeypatch)

    from games.client import VLLMOfflineClient
    cfg = get_run_config("gemma-4-31b-it")
    VLLMOfflineClient("fake-model", run_config=cfg)
    assert captured.get("max_num_batched_tokens") == 4096


def test_offline_client_omits_max_num_batched_tokens_for_other_gemma4_family_members(monkeypatch):
    # gemma-4-e4b-it shares the "gemma4" family's reasoning_parser -- needs the
    # same fake `vllm.reasoning` seam as the gemma-4-31b-it test above (the
    # family's own reasoning-parser wiring, unrelated to this task's fix).
    import sys

    class _FakeReasoner:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def extract_reasoning(self, model_output, request):
            return None, model_output

    class _FakeReasoningParserManager:
        @classmethod
        def import_reasoning_parser(cls, plugin_path):
            pass

        @classmethod
        def get_reasoning_parser(cls, name):
            return _FakeReasoner

    fake_reasoning = types.ModuleType("vllm.reasoning")
    fake_reasoning.ReasoningParserManager = _FakeReasoningParserManager
    monkeypatch.setitem(sys.modules, "vllm.reasoning", fake_reasoning)
    captured = _install_fake_vllm(monkeypatch)

    from games.client import VLLMOfflineClient
    cfg = get_run_config("gemma-4-e4b-it")
    VLLMOfflineClient("fake-model", run_config=cfg)
    assert "max_num_batched_tokens" not in captured


def test_offline_client_omits_max_num_batched_tokens_for_non_gemma_model(monkeypatch):
    captured = _install_fake_vllm(monkeypatch)

    from games.client import VLLMOfflineClient
    cfg = get_run_config("llama-3.1-8b-instruct")
    VLLMOfflineClient("fake-model", run_config=cfg)
    assert "max_num_batched_tokens" not in captured


def test_offline_client_omits_plugin_for_non_reasoning_family(monkeypatch):
    # Default path (every non-nemotron family): no plugin import attempted at
    # all -- must not require `vllm.reasoning` to even be importable.
    import sys

    monkeypatch.delitem(sys.modules, "vllm.reasoning", raising=False)
    captured = _install_fake_vllm(monkeypatch)

    from games.client import VLLMOfflineClient
    cfg = get_run_config("llama-3.1-8b-instruct")
    VLLMOfflineClient("fake-model", run_config=cfg)   # would raise if it imported vllm.reasoning
    assert "reasoning_parser" not in captured
