"""
Prompt-structure invariants for the feasibility probe.

Run with pytest (`cd code && python -m pytest probe/tests -q`) or directly
(`cd code && python probe/tests/test_prompt.py`).
"""
from __future__ import annotations

from personas.render import render_seed

from llm.game import DEFAULT_GAME, antisocial_targets
from llm.prompt import (
    build_block1, build_block3, build_bundle, to_anthropic_messages, to_openai_messages,
)
from llm.client import MockClient
from llm.tests._fixtures import (
    synthetic_high_ap_respondent, congruent_label, single_shot_observation,
)

# loaded words the NEUTRAL Block 1 must never contain (anti-circularity + framing)
_FORBIDDEN = ("punish", "antisocial", "spite", "venge", "retaliat", "cooperat")


def _b2(pool: str) -> str:
    r = synthetic_high_ap_respondent(pool)
    return render_seed(r, granularity="verbatim",
                       include_label=True, label=congruent_label(pool))


def test_block1_byte_stable():
    # identical across rebuilds -> cache key is constant
    assert build_block1() == build_block1()
    # and constant across config-equal callers
    assert build_block1(DEFAULT_GAME) == build_block1()


def test_block1_is_neutral():
    low = build_block1().lower()
    hits = [w for w in _FORBIDDEN if w in low]
    assert not hits, f"Block 1 contains loaded/outcome words: {hits}"


def test_block1_states_the_parameters():
    b1 = build_block1()
    for token in ("20", "1.6", "Player B", "deduct", "JSON", "contribute"):
        assert token in b1, f"Block 1 missing {token!r}"


def test_shared_prefix_invariant():
    # two different agents: identical Block 1, different Block 2 (the cache-key contract)
    obs = single_shot_observation()
    a = build_bundle(_b2("Athens"), obs)
    b = build_bundle(_b2("Samara"), obs)
    assert a.block1 == b.block1
    assert a.block2 != b.block2
    # the country label is present in each persona
    assert "Greece" in a.block2 and "Russia" in b.block2


def test_message_structure_and_cache_breakpoints():
    bundle = build_bundle(_b2("Athens"), single_shot_observation())
    msg = to_anthropic_messages(bundle)
    assert len(msg["system"]) == 2
    assert all("cache_control" in blk for blk in msg["system"])
    assert msg["system"][0]["text"] == bundle.block1   # run-wide prefix outermost
    assert msg["system"][1]["text"] == bundle.block2
    assert len(msg["messages"]) == 1
    assert msg["messages"][0]["role"] == "user"
    assert msg["messages"][0]["content"] == bundle.block3
    # the dynamic suffix must NOT be in the cached system blocks
    assert bundle.block3 not in (msg["system"][0]["text"], msg["system"][1]["text"])


def test_openai_message_structure():
    bundle = build_bundle(_b2("Athens"), single_shot_observation())
    msgs = to_openai_messages(bundle)
    assert [m["role"] for m in msgs] == ["system", "user"]
    # static blocks merged into the system message, run-wide block first
    assert bundle.block1 in msgs[0]["content"]
    assert bundle.block2 in msgs[0]["content"]
    assert msgs[0]["content"].index(bundle.block1) < msgs[0]["content"].index(bundle.block2)
    assert msgs[1]["content"] == bundle.block3
    # OpenAI caches automatically: no cache_control markers anywhere
    assert all("cache_control" not in str(m) for m in msgs)
    # json_object response_format requires the literal "JSON" in the prompt
    assert "JSON" in msgs[0]["content"]


def test_mock_client_roundtrip_takes_bundle():
    import json
    bundle = build_bundle(_b2("Athens"), single_shot_observation())
    resp = MockClient().complete(bundle)          # provider-neutral: takes the bundle
    parsed = json.loads(resp.text)
    assert "action" in parsed and "deduct" in parsed["action"]


def test_block3_shows_state_and_revenge():
    obs = single_shot_observation()
    b3 = build_block3(obs)
    assert "Round 1 of 1" in b3
    assert "you contributed 5" in b3
    for piece in ("Player B contributed 20", "Player C contributed 18",
                  "Player D contributed 2"):
        assert piece in b3
    assert "Player C spent points to deduct 9 points from your earnings" in b3
    assert "deduction stage" in b3


def test_antisocial_targets_are_equal_or_higher_contributors():
    obs = single_shot_observation()           # my_contribution = 5
    targets = set(antisocial_targets(obs))
    assert targets == {"Player B", "Player C"}   # 20 and 18 (>= 5)
    assert "Player D" not in targets             # free-rider (2) is the prosocial target


def test_full_text_contains_all_blocks():
    bundle = build_bundle(_b2("Athens"), single_shot_observation())
    ft = bundle.full_text()
    assert bundle.block1 in ft and bundle.block2 in ft and bundle.block3 in ft


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} prompt-structure tests passed.")
