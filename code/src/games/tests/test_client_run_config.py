"""Hermetic tests for RUN-CONFIG wiring into `VLLMServerClient` (games/client.py) --
message-prep TRANSFORMS only, canned inputs, no real server/network/GPU.

Covers the constraints from the RUN-CONFIG task brief:
  (a) a qwen model's request carries chat_template_kwargs enable_thinking:false
  (b) a gemma request has NO system message; the system text is folded into the
      first user turn
  (c) a gpt-oss canned harmony response yields the final-channel text (analysis
      stripped), and the request sets reasoning_effort="low"
  (d) a mistral/ministral quirk case (no transform, but the seam is exercised)
  (e) (registry-raises is covered in test_run_config.py; not duplicated here)
  (f) (vllm_server_launch flags are covered in test_vllm_server_launch.py)

Same monkeypatch pattern as `test_client.py` (`openai.OpenAI` faked), extended so
the fake `create()` accepts `extra_body` and the fake response can carry a
`reasoning_content` alongside `content` (the harmony-format shape).
"""
from __future__ import annotations
import types

import pytest

from games.engine import Conversation
from llm.prompt import PromptBundle
from llm.run_config import get_run_config


class _FakeMessage:
    def __init__(self, content, reasoning_content=None):
        self.content = content
        self.reasoning_content = reasoning_content


class _FakeChoice:
    def __init__(self, content, reasoning_content=None, finish_reason="stop"):
        self.message = _FakeMessage(content, reasoning_content)
        self.finish_reason = finish_reason


class _FakeCompletion:
    def __init__(self, content, reasoning_content=None):
        self.choices = [_FakeChoice(content, reasoning_content)]
        self.usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=5)


class _FakeChatCompletions:
    def __init__(self, *, reasoning_content_for_reply=None):
        self.calls: list[dict] = []
        self._reasoning_content_for_reply = reasoning_content_for_reply

    def create(self, *, model, messages, temperature, max_tokens, extra_body=None):
        self.calls.append(dict(model=model, messages=messages, temperature=temperature,
                              max_tokens=max_tokens, extra_body=extra_body))
        last_user = [m for m in messages if m["role"] == "user"][-1]["content"]
        return _FakeCompletion(f"reply-to::{last_user}",
                               reasoning_content=self._reasoning_content_for_reply)


class _FakeOpenAI:
    def __init__(self, *, api_key, base_url, _reasoning_content_for_reply=None):
        self.api_key = api_key
        self.base_url = base_url
        self.chat = types.SimpleNamespace(
            completions=_FakeChatCompletions(reasoning_content_for_reply=_reasoning_content_for_reply))


@pytest.fixture()
def patch_openai(monkeypatch):
    import openai

    def _install(reasoning_content_for_reply=None):
        def _ctor(*, api_key, base_url):
            return _FakeOpenAI(api_key=api_key, base_url=base_url,
                               _reasoning_content_for_reply=reasoning_content_for_reply)
        monkeypatch.setattr(openai, "OpenAI", _ctor)
    return _install


# ---- (a) qwen: enable_thinking:false on every request ------------------------------------ #

def test_qwen_request_carries_enable_thinking_false(patch_openai):
    patch_openai()
    from games.client import VLLMServerClient
    cfg = get_run_config("qwen3.5-4b")
    client = VLLMServerClient("qwen3.5-4b", base_url="http://localhost:8000/v1", run_config=cfg)
    convo = Conversation(convo_id="c1", system=["RULES"])
    convo.append_user("Round 1.")
    client.complete_conversation_batch([("c1", convo)])
    call = client.client.chat.completions.calls[0]
    assert call["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_group_a_model_sends_no_extra_body_at_all(patch_openai):
    """Default/no-policy construction (back-compat) sends no extra_body -- the existing
    request shape for models with no run_config supplied is byte-unaffected."""
    patch_openai()
    from games.client import VLLMServerClient
    client = VLLMServerClient("my-model", base_url="http://localhost:8000/v1")
    convo = Conversation(convo_id="c1", system=["RULES"])
    convo.append_user("Round 1.")
    client.complete_conversation_batch([("c1", convo)])
    call = client.client.chat.completions.calls[0]
    assert call["extra_body"] is None


# ---- (b) gemma: system folded into first user turn, no system message -------------------- #

def test_gemma_system_is_folded_into_first_user_turn_not_sent_as_system_role(patch_openai):
    patch_openai()
    from games.client import VLLMServerClient
    cfg = get_run_config("gemma-3-4b-it")
    client = VLLMServerClient("gemma-3-4b-it", base_url="http://localhost:8000/v1", run_config=cfg)
    convo = Conversation(convo_id="c1", system=["RULES", "PERSONA"])
    convo.append_user("Round 1.")
    client.complete_conversation_batch([("c1", convo)])
    call = client.client.chat.completions.calls[0]
    roles = [m["role"] for m in call["messages"]]
    assert "system" not in roles
    assert call["messages"][0]["role"] == "user"
    assert call["messages"][0]["content"] == "RULES\n\nPERSONA\n\nRound 1."


def test_gemma_bundle_mode_also_folds_system(patch_openai):
    """Bundle-mode (complete_batch) is the drop-in single-shot path -- must fold too, for
    parity with the conversation-mode path."""
    patch_openai()
    from games.client import VLLMServerClient
    cfg = get_run_config("gemma-2-9b-it")
    client = VLLMServerClient("gemma-2-9b-it", base_url="http://localhost:8000/v1", run_config=cfg)
    bundle = PromptBundle(block1="RULES", block2="PERSONA", block3="Decide.")
    client.complete_batch([("x", bundle)])
    call = client.client.chat.completions.calls[0]
    roles = [m["role"] for m in call["messages"]]
    assert "system" not in roles


def test_non_gemma_model_keeps_system_message_unfolded(patch_openai):
    patch_openai()
    from games.client import VLLMServerClient
    cfg = get_run_config("llama-3.1-8b-instruct")
    client = VLLMServerClient("llama-3.1-8b-instruct", base_url="http://localhost:8000/v1",
                              run_config=cfg)
    convo = Conversation(convo_id="c1", system=["RULES"])
    convo.append_user("Round 1.")
    client.complete_conversation_batch([("c1", convo)])
    call = client.client.chat.completions.calls[0]
    assert call["messages"][0] == {"role": "system", "content": "RULES"}


# ---- (c) gpt-oss: final channel extracted, analysis stripped, reasoning_effort=low ------- #

def test_gpt_oss_final_channel_extracted_analysis_stripped_and_low_effort_requested(monkeypatch):
    import openai

    def _ctor(*, api_key, base_url):
        return _FakeOpenAI(api_key=api_key, base_url=base_url,
                           _reasoning_content_for_reply="<analysis>lots of scratch reasoning</analysis>")
    monkeypatch.setattr(openai, "OpenAI", _ctor)

    from games.client import VLLMServerClient
    cfg = get_run_config("gpt-oss-20b")
    client = VLLMServerClient("gpt-oss-20b", base_url="http://localhost:8000/v1", run_config=cfg)
    convo = Conversation(convo_id="c1", system=["RULES"])
    convo.append_user("Round 1.")
    out = client.complete_conversation_batch([("c1", convo)])

    # the parsed text is the FINAL-channel content, not the analysis/reasoning text
    assert out["c1"].text == "reply-to::Round 1."
    assert "scratch reasoning" not in out["c1"].text

    call = client.client.chat.completions.calls[0]
    assert call["extra_body"] == {"reasoning_effort": "low"}


def test_gpt_oss_never_falls_back_to_reasoning_content_even_if_final_is_empty(monkeypatch):
    """output_channel='final' must NOT paper over an empty final answer with the analysis
    text -- an empty content is a real failure to surface, not a rescue opportunity."""
    import openai

    def _ctor(*, api_key, base_url):
        return _FakeOpenAI(api_key=api_key, base_url=base_url)
    monkeypatch.setattr(openai, "OpenAI", _ctor)

    class _EmptyFinalChatCompletions:
        def create(self, *, model, messages, temperature, max_tokens, extra_body=None):
            return _FakeCompletion("", reasoning_content="the model's private scratch-pad text")

    from games.client import VLLMServerClient
    cfg = get_run_config("gpt-oss-20b")
    client = VLLMServerClient("gpt-oss-20b", base_url="http://localhost:8000/v1", run_config=cfg)
    client.client.chat.completions = _EmptyFinalChatCompletions()

    convo = Conversation(convo_id="c1", system=["RULES"])
    convo.append_user("Round 1.")
    out = client.complete_conversation_batch([("c1", convo)])
    assert out["c1"].text == ""  # NOT the reasoning/analysis text


def test_gemma4_risky_falls_back_to_reasoning_content_when_final_is_empty(monkeypatch):
    """gemma-4's output_channel='content_with_reasoning_fallback' is the OPPOSITE of
    gpt-oss's 'final': mirrors probe/vllm_backend.py's existing fold-in for a reasoning
    model whose answer lands in reasoning_content instead of content."""
    import openai

    def _ctor(*, api_key, base_url):
        return _FakeOpenAI(api_key=api_key, base_url=base_url)
    monkeypatch.setattr(openai, "OpenAI", _ctor)

    class _FallbackChatCompletions:
        def create(self, *, model, messages, temperature, max_tokens, extra_body=None):
            return _FakeCompletion("", reasoning_content='{"contribution": 5}')

    from games.client import VLLMServerClient
    cfg = get_run_config("gemma-4-e4b-it")
    client = VLLMServerClient("gemma-4-e4b-it", base_url="http://localhost:8000/v1", run_config=cfg)
    client.client.chat.completions = _FallbackChatCompletions()

    convo = Conversation(convo_id="c1", system=["RULES"])
    convo.append_user("Round 1.")
    out = client.complete_conversation_batch([("c1", convo)])
    assert out["c1"].text == '{"contribution": 5}'


# ---- (d) mistral/ministral quirk: no transform, seam still exercised --------------------- #

def test_ministral_instruct_no_fold_no_thinking_off(patch_openai):
    patch_openai()
    from games.client import VLLMServerClient
    cfg = get_run_config("ministral-3-14b-instruct-2512")
    client = VLLMServerClient("ministral-3-14b-instruct-2512",
                              base_url="http://localhost:8000/v1", run_config=cfg)
    convo = Conversation(convo_id="c1", system=["RULES"])
    convo.append_user("Round 1.")
    client.complete_conversation_batch([("c1", convo)])
    call = client.client.chat.completions.calls[0]
    assert call["messages"][0] == {"role": "system", "content": "RULES"}
    assert call["extra_body"] is None


# ---- (e) falcon-h1r-7b min_max_tokens floor (2026-07-22, D-090) --------------------------- #

def test_falcon_h1r_bumps_max_tokens_up_to_the_family_floor_conversation_mode(patch_openai):
    """The herrmann call site's own default (1024) is exactly what truncated the
    real dry-run's <think> trace mid-sentence -- the family floor must raise it
    at the transport layer regardless of what max_tokens the caller passed."""
    patch_openai()
    from games.client import VLLMServerClient
    cfg = get_run_config("falcon-h1r-7b")
    client = VLLMServerClient("falcon-h1r-7b", base_url="http://localhost:8000/v1",
                              run_config=cfg)
    convo = Conversation(convo_id="c1", system=["RULES"])
    convo.append_user("Round 1.")
    client.complete_conversation_batch([("c1", convo)], max_tokens=1024)
    call = client.client.chat.completions.calls[0]
    assert call["max_tokens"] == 8192


def test_falcon_h1r_bumps_max_tokens_in_bundle_mode_too(patch_openai):
    patch_openai()
    from games.client import VLLMServerClient
    cfg = get_run_config("falcon-h1r-7b")
    client = VLLMServerClient("falcon-h1r-7b", base_url="http://localhost:8000/v1",
                              run_config=cfg)
    bundle = PromptBundle(block1="RULES", block2="PERSONA", block3="Decide.")
    client.complete_batch([("x", bundle)], max_tokens=512)
    call = client.client.chat.completions.calls[0]
    assert call["max_tokens"] == 8192


def test_falcon_h1r_never_lowers_a_caller_request_already_above_the_floor(patch_openai):
    patch_openai()
    from games.client import VLLMServerClient
    cfg = get_run_config("falcon-h1r-7b")
    client = VLLMServerClient("falcon-h1r-7b", base_url="http://localhost:8000/v1",
                              run_config=cfg)
    convo = Conversation(convo_id="c1", system=["RULES"])
    convo.append_user("Round 1.")
    client.complete_conversation_batch([("c1", convo)], max_tokens=16384)
    call = client.client.chat.completions.calls[0]
    assert call["max_tokens"] == 16384


def test_non_falconh1r_model_max_tokens_unaffected_by_the_floor_mechanism(patch_openai):
    """Zero-regression check: a family with no min_max_tokens set gets exactly the
    caller's own requested max_tokens, byte-identical to before this floor existed."""
    patch_openai()
    from games.client import VLLMServerClient
    cfg = get_run_config("qwen3.5-4b")
    client = VLLMServerClient("qwen3.5-4b", base_url="http://localhost:8000/v1",
                              run_config=cfg)
    convo = Conversation(convo_id="c1", system=["RULES"])
    convo.append_user("Round 1.")
    client.complete_conversation_batch([("c1", convo)], max_tokens=1024)
    call = client.client.chat.completions.calls[0]
    assert call["max_tokens"] == 1024
