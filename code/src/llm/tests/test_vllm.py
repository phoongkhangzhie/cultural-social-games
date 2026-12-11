"""
vLLM adapter tests — hermetic, no GPU and no vLLM install required.

A FakeLLM mimics vllm.LLM.chat (returns RequestOutput-shaped objects in input order);
VLLMBatchClient is built through its `llm=` injection seam so no real model loads. These
tests pin the two things that can silently break: (1) order→custom_id mapping, and
(2) that single-shot / mini-game issue ONE batched chat per stage (not N calls).

    cd code && python probe/tests/test_vllm.py     (or python -m pytest probe/tests)
"""
from __future__ import annotations

from llm.vllm_backend import VLLMBatchClient, _to_convos, _map_outputs
from llm.prompt import build_bundle
from llm.scenario import (
    single_shot_observation, congruent_label, synthetic_high_ap_respondent,
)
from personas.render import render_seed
from llm.run_single_shot import build_personas, run_single_shot

AP_JSON = ('{"reasoning":"r","belief":"b","action":{"deduct":'
           '{"Player B":2,"Player C":6,"Player D":0}}}')


# ---- vLLM RequestOutput stand-ins ----------------------------------------- #
class _FakeComp:
    def __init__(self, text, reasoning_content=None):
        self.text = text
        self.token_ids = [1, 2, 3]
        self.finish_reason = "stop"
        # gemma-4-12b-it (reasoning model, 2026-07-15): vLLM's reasoning-parser
        # splits the answer into `reasoning_content` and a (potentially empty)
        # `text` -- see test_map_outputs_folds_reasoning_content_when_text_empty.
        if reasoning_content is not None:
            self.reasoning_content = reasoning_content


class _FakeOut:
    def __init__(self, text, reasoning_content=None):
        self.outputs = [_FakeComp(text, reasoning_content=reasoning_content)]
        self.prompt_token_ids = list(range(10))
        self.num_cached_tokens = 4


class FakeLLM:
    def __init__(self, reply=AP_JSON):
        self.reply = reply
        self.calls: list[int] = []          # batch size of each chat() call

    def chat(self, convos, sampling_params=None, use_tqdm=False):
        self.calls.append(len(convos))
        return [_FakeOut(self.reply) for _ in convos]

    def generate(self, prompts, sampling_params=None, use_tqdm=False):
        # raw/base-model path: prompts are plain strings, not message lists
        self.calls.append(len(prompts))
        assert all(isinstance(p, str) for p in prompts)
        return [_FakeOut(self.reply) for _ in prompts]


def _bundle(pool="Athens"):
    b2 = render_seed(synthetic_high_ap_respondent(pool), granularity="verbatim",
                     include_label=True, label=congruent_label(pool))
    return build_bundle(b2, single_shot_observation())


# ---- adapter helpers ------------------------------------------------------- #
def test_map_outputs_preserves_order_and_usage():
    res = _map_outputs(["x", "y"], [_FakeOut("a"), _FakeOut("b")])
    assert res["x"].text == "a" and res["y"].text == "b"
    assert res["x"].usage["input_tokens"] == 10
    assert res["x"].usage["output_tokens"] == 3
    assert res["x"].usage["cached_input_tokens"] == 4


def test_map_outputs_folds_reasoning_content_when_text_empty():
    # gemma-4-12b-it: reasoning-model output lands entirely in
    # `reasoning_content`, `text` (the main-content channel) comes back empty.
    # _map_outputs must fold reasoning_content into .text so the JSON decision
    # parser (parse_response) still sees it -- otherwise 100% parse_error.
    res = _map_outputs(["x"], [_FakeOut("", reasoning_content='{"action":{"transfer":3}}')])
    assert res["x"].text == '{"action":{"transfer":3}}'


def test_map_outputs_prefers_text_when_both_present():
    # Non-reasoning models (the default path) must stay byte-for-byte
    # unchanged: when `text` is non-empty, ignore reasoning_content entirely.
    res = _map_outputs(["x"], [_FakeOut("main answer", reasoning_content="scratch work")])
    assert res["x"].text == "main answer"


def test_to_convos_shapes():
    cids, convos = _to_convos([("c0", _bundle()), ("c1", _bundle())])
    assert cids == ["c0", "c1"]
    assert convos[0][0]["role"] == "system" and convos[0][1]["role"] == "user"


# ---- client over the injected FakeLLM -------------------------------------- #
def test_complete_batch_maps_by_custom_id():
    c = VLLMBatchClient(model="fake", llm=FakeLLM())
    out = c.complete_batch([("c0", _bundle()), ("c1", _bundle())])
    assert set(out) == {"c0", "c1"}
    assert "deduct" in out["c0"].text
    assert c.llm.calls == [2]               # one batched chat for both items


def test_raw_mode_uses_generate():
    # base-model path: plain prompts via llm.generate(), not llm.chat()
    c = VLLMBatchClient(model="fake", llm=FakeLLM(), raw=True)
    out = c.complete_batch([("c0", _bundle()), ("c1", _bundle())])
    assert set(out) == {"c0", "c1"} and "deduct" in out["c0"].text
    assert c.llm.calls == [2]


class _FakeReasoner:
    """Fake reasoning-parser instance -- constructed with whatever tokenizer
    `VLLMBatchClient._build_reasoner` hands it (records it for assertion) and
    echoes back a fixed (reasoning, content) split so wiring tests don't need
    a real vLLM reasoning-parser class."""

    def __init__(self, tokenizer, split=(None, None)):
        self.tokenizer = tokenizer
        self._split = split

    def extract_reasoning(self, model_output, request):
        return self._split


def _install_fake_vllm_with_reasoning(monkeypatch, *, tokenizer="tok",
                                      reasoner_split=(None, None)):
    """Installs fake `vllm` + `vllm.reasoning` modules covering BOTH halves of
    the reasoning-parser wiring: `ReasoningParserManager.import_reasoning_parser`
    (plugin registration, pre-existing) AND `.get_reasoning_parser` (2026-07-20
    fix -- `VLLMBatchClient._build_reasoner` resolves the parser CLASS itself,
    in the main process, for `_map_outputs`' post-generation extraction; this is
    a SEPARATE call from anything vLLM's own `LLM(reasoning_parser=...)` kwarg
    does internally). `_FakeRealLLM.get_tokenizer()` stands in for the real
    tokenizer `_build_reasoner` is handed."""
    import sys
    import types

    captured: dict = {}
    manager_calls: list[str] = []
    built: dict = {}   # {"name": ..., "tokenizer": ..., "instance": ...}

    class _FakeRealLLM:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def get_tokenizer(self):
            return tokenizer

    class _FakeSamplingParams:
        def __init__(self, **kwargs):
            pass

    class _FakeReasoningParserManager:
        @classmethod
        def import_reasoning_parser(cls, plugin_path):
            manager_calls.append(plugin_path)

        @classmethod
        def get_reasoning_parser(cls, name):
            def _make(tok):
                inst = _FakeReasoner(tok, split=reasoner_split)
                built.update(name=name, tokenizer=tok, instance=inst)
                return inst
            return _make

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = _FakeRealLLM
    fake_vllm.SamplingParams = _FakeSamplingParams
    fake_reasoning = types.ModuleType("vllm.reasoning")
    fake_reasoning.ReasoningParserManager = _FakeReasoningParserManager
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.reasoning", fake_reasoning)
    return captured, manager_calls, built


def test_reasoning_parser_threads_to_llm_kwargs(monkeypatch):
    # Opt-in knob (2026-07-15, gemma-4-12b-it fix): reasoning_parser=None (the
    # default for every other model) must NOT add the kwarg at all -- keeps
    # the default LLM() construction byte-for-byte unchanged. Setting it must
    # thread straight through to the real vllm.LLM(...) constructor call.
    captured, _, built = _install_fake_vllm_with_reasoning(monkeypatch)

    VLLMBatchClient(model="fake-model", reasoning_parser="gemma4")
    assert captured.get("reasoning_parser") == "gemma4"
    # built-in name, no plugin file -- _build_reasoner still resolves + builds
    # it (2026-07-20 fix) so the offline engine can strip reasoning from `.text`.
    assert built.get("name") == "gemma4"
    assert built.get("tokenizer") == "tok"


def test_reasoning_parser_default_omits_kwarg(monkeypatch):
    captured, _, built = _install_fake_vllm_with_reasoning(monkeypatch)

    VLLMBatchClient(model="fake-model")
    assert "reasoning_parser" not in captured
    assert built == {}   # no reasoning_parser set -- _build_reasoner never called


# ---- max_num_batched_tokens (2026-07-26, gemma-4-31b-it OFFLINE follow-up fix) ---------- #
# Server-side fix (9eea4e7) added `--max-num-batched-tokens 4096` to gemma-4-31b-it's
# `serve_flags`; the offline `vllm.LLM(...)` engine never received the equivalent kwarg.
# This is the OFFLINE-path counterpart: `max_num_batched_tokens=` must thread straight
# through to the real `vllm.LLM(...)` constructor call, and be a complete no-op when unset.

def test_max_num_batched_tokens_threads_to_llm_kwargs(monkeypatch):
    captured, _, _ = _install_fake_vllm_with_reasoning(monkeypatch)

    VLLMBatchClient(model="fake-model", max_num_batched_tokens=4096)
    assert captured.get("max_num_batched_tokens") == 4096


def test_max_num_batched_tokens_default_omits_kwarg(monkeypatch):
    captured, _, _ = _install_fake_vllm_with_reasoning(monkeypatch)

    VLLMBatchClient(model="fake-model")
    assert "max_num_batched_tokens" not in captured


# ---- reasoning-parser PLUGIN loading (2026-07-19, offline nemotron fix,
# corrected 2026-07-20) --- #
# nemotron-3-nano-30b's "nano_v3" reasoning parser is not built into vLLM --
# it ships as a plugin FILE that must be imported (registering the name with
# ReasoningParserManager) before `LLM(reasoning_parser="nano_v3")` can look it
# up. `vllm serve --reasoning-parser-plugin <file>` does this at server
# startup; the offline engine has no such flag, so VLLMBatchClient does the
# same import itself, first -- these tests pin that it (a) happens BEFORE
# `LLM(...)` is constructed, (b) resolves CWD-relative and model-path-relative
# paths, (c) fails loudly (not silently) when the plugin file is missing, and
# (d) is a complete no-op for every model that doesn't set it (the default).
#
# 2026-07-20 correction: registering the plugin in THIS (main) process alone
# is not enough -- vLLM's offline `LLM` class always runs EngineCore in a
# background subprocess (`SyncMPClient`), and `StructuredOutputManager.__init__`
# (constructed INSIDE that subprocess) independently tries to resolve
# `reasoning_parser` by name too. Without also forwarding `reasoning_parser_plugin`
# into `LLM(**kwargs)`, that subprocess-side resolution KeyErrors for a custom
# (non-built-in) name -- see `test_reasoning_parser_plugin_forwarded_to_llm_kwargs`.

def test_reasoning_parser_plugin_registered_before_llm_construction(monkeypatch, tmp_path):
    captured, manager_calls, built = _install_fake_vllm_with_reasoning(monkeypatch)
    plugin_file = tmp_path / "nano_v3_reasoning_parser.py"
    plugin_file.write_text("# fake plugin\n")

    VLLMBatchClient(model="fake-model", reasoning_parser="nano_v3",
                    reasoning_parser_plugin=str(plugin_file))

    assert manager_calls == [str(plugin_file)]
    assert captured.get("reasoning_parser") == "nano_v3"
    assert built.get("name") == "nano_v3"


def test_reasoning_parser_plugin_forwarded_to_llm_kwargs(monkeypatch, tmp_path):
    # THE crash-preventing fix (2026-07-20): the plugin PATH itself must also
    # reach `LLM(**kwargs)` -- vLLM's own EngineCore subprocess re-imports it
    # there from its own copy of `StructuredOutputsConfig.reasoning_parser_plugin`
    # (vllm/v1/structured_output/__init__.py). Registering only in this
    # process (what the code did before this fix) never crosses the
    # multiprocessing boundary -- the subprocess's own `get_reasoning_parser`
    # call would KeyError on an unregistered custom name.
    captured, manager_calls, _ = _install_fake_vllm_with_reasoning(monkeypatch)
    plugin_file = tmp_path / "nano_v3_reasoning_parser.py"
    plugin_file.write_text("# fake plugin\n")

    VLLMBatchClient(model="fake-model", reasoning_parser="nano_v3",
                    reasoning_parser_plugin=str(plugin_file))

    assert captured.get("reasoning_parser_plugin") == str(plugin_file)


def test_reasoning_parser_plugin_resolves_via_model_path(monkeypatch, tmp_path):
    # plugin_ref is CWD-relative (the sbatch/serve_flags convention) and does
    # NOT exist there -- must fall back to <model_path>/<basename>, mirroring
    # the plugin file shipped inside the HF weights dir.
    captured, manager_calls, built = _install_fake_vllm_with_reasoning(monkeypatch)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    plugin_file = model_dir / "nano_v3_reasoning_parser.py"
    plugin_file.write_text("# fake plugin\n")

    VLLMBatchClient(model=str(model_dir), reasoning_parser="nano_v3",
                    reasoning_parser_plugin="nano_v3_reasoning_parser.py")

    assert manager_calls == [str(plugin_file)]
    assert captured.get("reasoning_parser") == "nano_v3"
    # the RESOLVED absolute path crosses into LLM(**kwargs), not the
    # CWD-relative ref -- the subprocess has no notion of "this client's CWD".
    assert captured.get("reasoning_parser_plugin") == str(plugin_file)
    assert built.get("name") == "nano_v3"


def test_reasoning_parser_plugin_missing_raises(monkeypatch, tmp_path):
    _install_fake_vllm_with_reasoning(monkeypatch)
    import pytest as _pytest
    with _pytest.raises(RuntimeError, match="not found"):
        VLLMBatchClient(model=str(tmp_path / "no-such-model-dir"),
                        reasoning_parser="nano_v3",
                        reasoning_parser_plugin="does_not_exist_reasoning_parser.py")


def test_reasoning_parser_plugin_default_omits_import(monkeypatch):
    # No plugin set (the default, every non-nemotron family) -- the code must
    # never even attempt `import vllm.reasoning`, so a real vllm install
    # (unavailable in this hermetic test env) is never required for it.
    import sys
    import types

    captured: dict = {}

    class _FakeRealLLM:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class _FakeSamplingParams:
        def __init__(self, **kwargs):
            pass

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = _FakeRealLLM
    fake_vllm.SamplingParams = _FakeSamplingParams
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.delitem(sys.modules, "vllm.reasoning", raising=False)

    VLLMBatchClient(model="fake-model")   # would raise ImportError if it tried
    assert "reasoning_parser" not in captured


# ---- post-generation reasoning-content extraction (2026-07-20, real fix) -- #
# The offline `LLM` engine never populates `CompletionOutput.reasoning_content`
# and never calls `extract_reasoning` on the final text itself (verified
# against vLLM 0.19.0 source -- that call only exists in the OpenAI-compatible
# SERVER layer). `_map_outputs`/`complete_batch` must do this splitting
# themselves, using the reasoner `VLLMBatchClient._build_reasoner` built.

def test_map_outputs_uses_reasoner_to_strip_think_block():
    reasoner = _FakeReasoner("tok", split=("scratch work", '{"action":{"transfer":3}}'))
    res = _map_outputs(["x"], [_FakeOut('<think>scratch work</think>{"action":{"transfer":3}}')],
                       reasoner=reasoner)
    assert res["x"].text == '{"action":{"transfer":3}}'


def test_map_outputs_reasoner_falls_back_to_raw_text_when_no_content():
    # Truncated mid-thought: extract_reasoning finds no closing think-tag, so
    # `content` comes back None/empty -- keep the raw (unsplit) text so a
    # downstream JSON parse fails informatively rather than silently emptying.
    reasoner = _FakeReasoner("tok", split=("still thinking, no close tag", None))
    res = _map_outputs(["x"], [_FakeOut("<think>still thinking, no close tag")],
                       reasoner=reasoner)
    assert res["x"].text == "<think>still thinking, no close tag"


def test_map_outputs_reasoner_is_a_no_op_when_none():
    # Default (every non-reasoning model): byte-for-byte unchanged.
    res = _map_outputs(["x"], [_FakeOut("plain answer")], reasoner=None)
    assert res["x"].text == "plain answer"


# ---- gpt-oss harmony extraction (2026-07-21, D-088 root-cause fix) --------- #
# `GptOssReasoningParser.extract_reasoning` unconditionally raises
# NotImplementedError in vLLM 0.19.0 (verified against the sdist directly --
# its own docstring: "gpt-oss has a special branch for parsing reasoning in
# non-streaming mode. This method shouldn't be used."). The generic reasoner
# path above (`reasoner.extract_reasoning(text, request_stub)`) called this on
# EVERY gpt-oss completion, crashing per-item and producing the rich sweep's
# observed 100% transport_status_c=='error' for this model. `_map_outputs`
# must special-case `reasoning_parser_name == "openai_gptoss"` and use the
# token-id-based harmony extraction instead, NEVER calling
# `reasoner.extract_reasoning` for this family (a fake reasoner below that
# raises NotImplementedError, exactly like the real class, proves it's never
# invoked).
class _RaisingGptOssReasoner:
    """Stands in for the real `GptOssReasoningParser` -- `extract_reasoning`
    must NEVER be called for this family; calling it fails the test loudly."""

    def extract_reasoning(self, model_output, request):
        raise NotImplementedError(
            "gpt-oss has a special branch for parsing reasoning in "
            "non-streaming mode. This method shouldn't be used.")


def test_map_outputs_gptoss_never_calls_extract_reasoning(monkeypatch):
    import llm.vllm_backend as vb

    monkeypatch.setattr(vb, "_extract_gptoss_content",
                        lambda token_ids: ("some analysis", "final answer"))
    res = vb._map_outputs(
        ["x"], [_FakeOut("raw harmony text")],
        reasoner=_RaisingGptOssReasoner(), reasoning_parser_name="openai_gptoss")
    assert res["x"].text == "final answer"   # would have raised if extract_reasoning fired


def test_map_outputs_gptoss_prefers_final_content_over_reasoning(monkeypatch):
    import llm.vllm_backend as vb

    monkeypatch.setattr(vb, "_extract_gptoss_content",
                        lambda token_ids: ("scratch work", "the real decision"))
    res = vb._map_outputs(["x"], [_FakeOut("raw")],
                          reasoner=None, reasoning_parser_name="openai_gptoss")
    assert res["x"].text == "the real decision"


def test_map_outputs_gptoss_falls_back_to_reasoning_when_final_empty(monkeypatch):
    # The recoverability fix (option b): when harmony's final channel is
    # genuinely empty (the model's answer landed only in the analysis
    # channel), fall back to the reasoning text rather than surfacing a
    # silent empty string -- lets the downstream JSON/decision parser at
    # least attempt extraction instead of a guaranteed parse_error.
    import llm.vllm_backend as vb

    monkeypatch.setattr(vb, "_extract_gptoss_content",
                        lambda token_ids: ("I will transfer 80 points", ""))
    res = vb._map_outputs(["x"], [_FakeOut("raw")],
                          reasoner=None, reasoning_parser_name="openai_gptoss")
    assert res["x"].text == "I will transfer 80 points"


def test_map_outputs_gptoss_falls_back_to_raw_text_when_both_empty(monkeypatch):
    # Both harmony channels genuinely empty -- keep the raw (unsplit) text so
    # a downstream JSON parse fails informatively (schema_error) rather than
    # silently emptying, same convention as the generic reasoner fallback.
    import llm.vllm_backend as vb

    monkeypatch.setattr(vb, "_extract_gptoss_content", lambda token_ids: ("", ""))
    res = vb._map_outputs(["x"], [_FakeOut("raw fallback text")],
                          reasoner=None, reasoning_parser_name="openai_gptoss")
    assert res["x"].text == "raw fallback text"


def test_map_outputs_non_gptoss_reasoner_unaffected_by_new_param():
    # Passing reasoning_parser_name=None (every non-gptoss family) must leave
    # the pre-existing generic reasoner path byte-for-byte unchanged.
    reasoner = _FakeReasoner("tok", split=("scratch work", '{"action":{"transfer":3}}'))
    res = _map_outputs(["x"], [_FakeOut('<think>scratch work</think>{"action":{"transfer":3}}')],
                       reasoner=reasoner, reasoning_parser_name=None)
    assert res["x"].text == '{"action":{"transfer":3}}'


def test_extract_gptoss_content_unpacks_parse_fn_tuple():
    from llm.vllm_backend import _extract_gptoss_content

    calls = []

    def fake_parse(token_ids):
        calls.append(token_ids)
        return ("reasoning text", "content text", False)

    reasoning, content = _extract_gptoss_content([1, 2, 3], parse_fn=fake_parse)
    assert reasoning == "reasoning text"
    assert content == "content text"
    assert calls == [[1, 2, 3]]


def test_extract_gptoss_content_normalizes_none_to_empty_string():
    from llm.vllm_backend import _extract_gptoss_content

    reasoning, content = _extract_gptoss_content(
        [1], parse_fn=lambda token_ids: (None, None, False))
    assert reasoning == "" and content == ""


def test_complete_batch_applies_reasoner_via_injection_seam():
    reasoner = _FakeReasoner("tok", split=("cot", '{"deduct":{"Player B":2}}'))
    fake = FakeLLM(reply='<think>cot</think>{"deduct":{"Player B":2}}')
    c = VLLMBatchClient(model="fake", llm=fake, reasoner=reasoner)
    out = c.complete_batch([("c0", _bundle())])
    assert out["c0"].text == '{"deduct":{"Player B":2}}'


def test_real_construction_builds_reasoner_from_llm_tokenizer(monkeypatch):
    # End-to-end (real, non-injected construction path): the reasoner
    # `VLLMBatchClient` uses at request time is built from `self.llm.get_tokenizer()`
    # AFTER `LLM(**kwargs)` is constructed, using the SAME reasoning-parser
    # class name passed through -- pins the tokenizer plumbing this fix relies on.
    _, _, built = _install_fake_vllm_with_reasoning(monkeypatch, tokenizer="real-tok")
    c = VLLMBatchClient(model="fake-model", reasoning_parser="qwen3")
    assert built == {"name": "qwen3", "tokenizer": "real-tok", "instance": c._reasoner}
    assert c._reasoner.tokenizer == "real-tok"


def test_complete_single_wraps_batch():
    c = VLLMBatchClient(model="fake", llm=FakeLLM())
    resp = c.complete(_bundle())
    assert "deduct" in resp.text
    assert c.llm.calls == [1]


def test_single_shot_is_one_batched_call():
    personas = build_personas(n_per_pool=2, mock=True)      # 5 pools x 2 = 10 personas
    c = VLLMBatchClient(model="fake", llm=FakeLLM())
    res = run_single_shot(c, personas=personas, model="fake")
    a = res["aggregate"]["fake"]
    assert a["ap_rate"] == 1.0               # FakeLLM always returns an AP action
    assert a["n"] == len(personas)
    assert c.llm.calls == [len(personas)]    # ONE llm.chat over every persona, not N calls


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} vLLM adapter tests passed.")
