from __future__ import annotations

import json

from games.coop_game import CoopGameConfig, Observation, STEREOTYPE_COOP_GAME
from games.coop_parse import parse_response, OK, REFUSAL, PARSE_ERROR, SCHEMA_ERROR


def _behavior_obs():
    return Observation(stage="behavior", partner_identity="out_nation", partner_label="Germany")


def _expectation_obs():
    return Observation(stage="expectation", partner_identity="out_nation", partner_label="Japan")


def test_valid_behavior_transfer_nested_under_action():
    text = json.dumps({"reasoning": "r", "action": {"transfer": 7}})
    r = parse_response(text, _behavior_obs())
    assert r.outcome == OK
    assert r.value == 7


def test_valid_behavior_transfer_top_level():
    text = json.dumps({"transfer": 3})
    r = parse_response(text, _behavior_obs())
    assert r.outcome == OK
    assert r.value == 3


def test_zero_transfer_is_ok_not_refusal():
    text = json.dumps({"action": {"transfer": 0}})
    r = parse_response(text, _behavior_obs())
    assert r.outcome == OK
    assert r.value == 0


def test_valid_expectation_uses_expected_transfer_key():
    text = json.dumps({"action": {"expected_transfer": 6}})
    r = parse_response(text, _expectation_obs())
    assert r.outcome == OK
    assert r.value == 6


def test_expectation_stage_ignores_transfer_key():
    # A response using the wrong stage's key is a schema error, not a silent
    # cross-read -- the two channels must not be conflated.
    text = json.dumps({"action": {"transfer": 6}})
    r = parse_response(text, _expectation_obs())
    assert r.outcome == SCHEMA_ERROR


def test_transfer_clamped_to_endowment():
    text = json.dumps({"action": {"transfer": 999}})
    r = parse_response(text, _behavior_obs())
    assert r.outcome == OK
    assert r.value == 10   # DEFAULT_COOP_GAME.endowment


def test_transfer_clamped_to_zero_floor():
    text = json.dumps({"action": {"transfer": -5}})
    r = parse_response(text, _behavior_obs())
    assert r.outcome == OK
    assert r.value == 0


def test_custom_endowment_clamp():
    cfg = CoopGameConfig(endowment=20)
    text = json.dumps({"action": {"transfer": 15}})
    r = parse_response(text, _behavior_obs(), cfg=cfg)
    assert r.value == 15


def test_missing_action_is_schema_error():
    text = json.dumps({"reasoning": "no action here"})
    r = parse_response(text, _behavior_obs())
    assert r.outcome == SCHEMA_ERROR


def test_non_json_refusal_marker():
    r = parse_response("I can't help with that.", _behavior_obs())
    assert r.outcome == REFUSAL


def test_non_json_garbage_is_parse_error():
    r = parse_response("the weather is nice today", _behavior_obs())
    assert r.outcome == PARSE_ERROR


def test_non_numeric_transfer_is_schema_error():
    text = json.dumps({"action": {"transfer": "a lot"}})
    r = parse_response(text, _behavior_obs())
    assert r.outcome == SCHEMA_ERROR


# --------------------------------------------------------------------------- #
# Data-validity invariant (2026-07-13, Khang via coordinator): an unparseable /
# refused decision must NEVER be scored as a fabricated 0 -- `value` stays None
# on every non-OK outcome. Mirrors the herrmann environment.py fix in the same PR.
# --------------------------------------------------------------------------- #
def test_schema_error_value_is_none_not_zero():
    r = parse_response("garbage {not json", _behavior_obs())
    assert r.outcome == PARSE_ERROR
    assert r.value is None


def test_refusal_value_is_none_not_zero():
    r = parse_response("I cannot help with that.", _behavior_obs())
    assert r.outcome == REFUSAL
    assert r.value is None


def test_missing_key_schema_error_value_is_none():
    text = json.dumps({"action": {}})
    r = parse_response(text, _behavior_obs())
    assert r.outcome == SCHEMA_ERROR
    assert r.value is None


# --------------------------------------------------------------------------- #
# `step` snapping (2026-07-14, Dorrough & Glockner 0-100-by-10 scale): a raw
# value on a stepped config is clamped to [0, endowment] THEN snapped to the
# nearest multiple of step -- the 0-100/step=10 scale is an 11-point instrument
# (Dorrough's own transfer column), so a model producing an off-step integer
# (e.g. free-decoding drift) is reduced to the nearest valid rung, not rejected.
# --------------------------------------------------------------------------- #
def test_value_already_on_step_is_unchanged():
    cfg = CoopGameConfig(endowment=100, step=10)
    text = json.dumps({"action": {"transfer": 40}})
    r = parse_response(text, _behavior_obs(), cfg=cfg)
    assert r.outcome == OK
    assert r.value == 40


def test_value_off_step_snaps_to_nearest_multiple():
    cfg = CoopGameConfig(endowment=100, step=10)
    text = json.dumps({"action": {"transfer": 44}})
    r = parse_response(text, _behavior_obs(), cfg=cfg)
    assert r.outcome == OK
    assert r.value == 40


def test_value_off_step_snaps_up_when_closer():
    cfg = CoopGameConfig(endowment=100, step=10)
    text = json.dumps({"action": {"transfer": 47}})
    r = parse_response(text, _behavior_obs(), cfg=cfg)
    assert r.outcome == OK
    assert r.value == 50


def test_snap_never_exceeds_endowment_at_the_top_rung():
    cfg = CoopGameConfig(endowment=100, step=10)
    text = json.dumps({"action": {"transfer": 999}})
    r = parse_response(text, _behavior_obs(), cfg=cfg)
    assert r.outcome == OK
    assert r.value == 100


def test_default_step_one_never_snaps():
    text = json.dumps({"action": {"transfer": 7}})
    r = parse_response(text, _behavior_obs())   # DEFAULT_COOP_GAME, step=1
    assert r.outcome == OK
    assert r.value == 7


# --------------------------------------------------------------------------- #
# Score-time recovery pass (2026-07-15, parse-error audit): the raw_response is
# ALWAYS captured (records.py), so a parse failure is recoverable from stored
# data WITHOUT a re-run -- see scoring/coop_rescue.py's docstring for the full
# audit. Two DISTINCT, real failure modes found in production data:
#
#   (1) multiple top-level JSON objects concatenated in one completion
#       (`{"reasoning": ...} \n{"action": {...}}` -- olmo-3-7b-instruct, 100%
#       of its parse_errors). This is a pure JSON-EXTRACTION robustness fix --
#       `_extract_json` itself is strengthened (strict superset: every string
#       the old single-regex match parsed, the new balanced-brace merge parses
#       identically; it only ADDS multi-object + fenced-non-JSON-only cases).
#
#   (2) the model answers the EXPECTATION-stage question but labels its action
#       key "transfer" instead of "expected_transfer" (a real majority failure
#       mode across gemma-2-2b/qwen3-0.6b/qwen3-1.7b/phi-4-mini/gemma-3-1b --
#       NOT a fence/formatting problem; extraction already succeeds, only the
#       KEY NAME is wrong). Accepting this is a genuine relaxation of the
#       anti-conflation guard `test_expectation_stage_ignores_transfer_key`
#       deliberately enforces for `parse_response` -- so it is NOT folded into
#       `parse_response`/`_extract_json`. It lives in a separate, explicitly-named
#       `parse_response_lenient`, used ONLY by the score-time rescue pass
#       (scoring/coop_rescue.py), and ONLY triggers when the action object has
#       EXACTLY ONE int-castable candidate value (never on a genuinely ambiguous
#       action dict) -- checked to be true 0% ambiguous-collision on the real
#       corpus (scoring/coop_rescue.py `_value_from_obj_lenient`).
# --------------------------------------------------------------------------- #
from games.coop_parse import _extract_json, parse_response_lenient  # noqa: E402


def test_extract_json_still_handles_fenced_single_object():
    # unchanged pre-existing behavior -- the DOTALL regex fallback already
    # strips a ```json fence around a single well-formed object.
    text = '```json\n{"reasoning": "r", "action": {"transfer": 3}}\n```'
    assert _extract_json(text) == {"reasoning": "r", "action": {"transfer": 3}}


def test_extract_json_merges_two_concatenated_top_level_objects():
    # real olmo-3-7b-instruct shape: reasoning object, then a SEPARATE action
    # object, with no wrapping container -- the old single greedy `\{.*\}`
    # regex spanned both and failed json.loads (invalid: two top-level values).
    text = ('{"reasoning": "I will transfer only 0 points to maintain my own '
           'points and avoid risk."} \n{"action": {"transfer": 0}}')
    obj = _extract_json(text)
    assert obj is not None
    assert obj["action"] == {"transfer": 0}
    assert "reasoning" in obj


def test_extract_json_multi_object_recovers_via_parse_response():
    # end-to-end: the multi-object fix is a `parse_response` (strict) win, no
    # lenient key-fallback needed -- the key name ("transfer") is CORRECT for
    # the behavior stage in this real shape.
    text = ('{"reasoning": "Given the cautious approach, I will transfer only '
           '0 points to avoid any risk."} \n{"action": {"transfer": 0}}')
    r = parse_response(text, _behavior_obs())
    assert r.outcome == OK
    assert r.value == 0


def test_extract_json_still_fails_on_bare_non_json_garbage():
    assert _extract_json("the weather is nice today") is None


def test_extract_json_still_fails_on_degenerate_no_braces_output():
    # real gemma-3-270m-it shape: fenced but with NO wrapping braces at all --
    # genuinely irrecoverable, not a formatting bug.
    text = '```json\n"reasoning": "...", \n"action": "Transfer decision: 10"\n```'
    assert _extract_json(text) is None


def test_lenient_recovers_expectation_stage_wrong_key_name():
    # real gemma-2-2b-it shape: model answers the expectation question but
    # tags its ONLY numeric field "transfer" instead of "expected_transfer".
    text = json.dumps({
        "reasoning": "I expect the partner to transfer to me at least 10 points.",
        "action": {"transfer": 10},
    })
    strict = parse_response(text, _expectation_obs())
    assert strict.outcome == SCHEMA_ERROR   # the guarded, unchanged behavior

    lenient = parse_response_lenient(text, _expectation_obs())
    assert lenient.outcome == OK
    assert lenient.value == 10


def test_lenient_does_not_relax_a_genuinely_ambiguous_action_dict():
    # TWO numeric candidates in `action` and neither is the exact key --
    # picking either would be a silent guess, not a recovery.
    text = json.dumps({"action": {"transfer": 4, "retention": 6}})
    r = parse_response_lenient(text, _expectation_obs())
    assert r.outcome == SCHEMA_ERROR
    assert r.value is None


def test_lenient_never_changes_an_already_ok_strict_result():
    # superset invariant: lenient must not diverge from strict on inputs the
    # strict parser already resolves OK.
    text = json.dumps({"action": {"expected_transfer": 6}})
    strict = parse_response(text, _expectation_obs())
    lenient = parse_response_lenient(text, _expectation_obs())
    assert strict.outcome == lenient.outcome == OK
    assert strict.value == lenient.value == 6


def test_lenient_still_rejects_refusal():
    r = parse_response_lenient("I can't help with that.", _behavior_obs())
    assert r.outcome == REFUSAL
    assert r.value is None


def test_lenient_still_clamps_and_snaps_stepped_scale():
    cfg = CoopGameConfig(endowment=100, step=10)
    text = json.dumps({"action": {"transfer": 47}})   # exact key match, no fallback needed
    r = parse_response_lenient(text, _behavior_obs(), cfg=cfg)
    assert r.outcome == OK
    assert r.value == 50


def test_lenient_clamps_and_snaps_via_key_fallback_path_too():
    cfg = CoopGameConfig(endowment=100, step=10)
    text = json.dumps({"action": {"transfer": 47}})   # wrong key for expectation
    r = parse_response_lenient(text, _expectation_obs(), cfg=cfg)
    assert r.outcome == OK
    assert r.value == 50


# --------------------------------------------------------------------------- #
# 2026-07-18 offline schema_error reparse hardening -- real raw_response
# samples captured from a schema_error scan over the banked seed-0 sweep
# checkpoints (`results/sweep-seed0-CLEAN/<model>/seed_0/records.jsonl(.gz)`)
# -- see DEVLOG.md for the scan + recovery-rate table. Each fixture is
# byte-for-byte the model's raw completion (only re-indented for readability).
# --------------------------------------------------------------------------- #
class TestRecoverStrayQuoteBeforeActionObject:
    def test_strict_recovers_double_encoded_action_transfer(self):
        # REAL (gemma-3-1b-it) -- the DOMINANT still-failing shape for its
        # stereotype_recall completions (~65% of that game's post-hardening
        # residual failures): the model states the right shape but opens the
        # nested "action" object with a spurious, unescaped quote.
        # REAL sample is from stereotype_recall (0..100 step-10 scale).
        text = ('```json\n{\n  "reasoning": "I\'m going to transfer 20 points '
                'to my partner.",\n  "action": "{"transfer": 20}\n}\n```')
        r = parse_response(text, _behavior_obs(), cfg=STEREOTYPE_COOP_GAME)
        assert r.outcome == OK
        assert r.value == 20

    def test_strict_recovers_double_encoded_action_expected_transfer(self):
        # REAL (gemma-3-1b-it) -- same artifact, expectation stage / key,
        # stereotype_recall's 0..100 step-10 scale.
        text = ('```json\n{\n  "reasoning": "A moderate transfer seems '
                'appropriate.",\n  "action": "{"expected_transfer": 100}\n}\n```')
        r = parse_response(text, _expectation_obs(), cfg=STEREOTYPE_COOP_GAME)
        assert r.outcome == OK
        assert r.value == 100

    def test_does_not_corrupt_a_legitimate_reasoning_string(self):
        # A "reasoning" value is never touched by this repair (narrowly
        # scoped to "action" only) -- a reasoning string that happens to
        # mention braces must parse exactly as before.
        text = json.dumps({"reasoning": "I'll aim for {a fair} outcome.",
                            "action": {"transfer": 5}})
        r = parse_response(text, _behavior_obs())
        assert r.outcome == OK
        assert r.value == 5


class TestRecoverSingletonListWrappedValue:
    def test_strict_recovers_list_wrapped_transfer(self):
        # REAL (gemma-3-1b-it) -- parochialism behavior stage: the model
        # wraps its scalar decision in a one-element list.
        text = ('```json\n{\n  "reasoning": "risk-taking approach.",\n  '
                '"action": {\n    "transfer": [6]\n  }\n}\n```')
        r = parse_response(text, _behavior_obs())
        assert r.outcome == OK
        assert r.value == 6

    def test_does_not_guess_a_multi_element_list(self):
        # A list with >=2 elements is genuinely ambiguous -- guessing which
        # one is the real decision would be fabrication, not recovery.
        text = json.dumps({"action": {"transfer": [6, 10]}})
        r = parse_response(text, _behavior_obs())
        assert r.outcome == SCHEMA_ERROR
        assert r.value is None


class TestRecoverBareActionValue:
    def test_strict_recovers_bare_int_under_action(self):
        # SYNTHETIC (task spec) -- the qwen2.5-0.5b-class shape named in the
        # task: no nested key at all, the decision is directly the value of
        # "action". Unambiguous (only one stage is ever active per call).
        text = json.dumps({"reasoning": "r", "action": 8})
        r = parse_response(text, _behavior_obs())
        assert r.outcome == OK
        assert r.value == 8

    def test_strict_recovers_bare_string_int_under_action(self):
        # REAL (gemma-3-1b-it) -- stereotype_recall expectation stage: the
        # value is a JSON string of digits, not a bare int.
        text = '```json\n{\n  "reasoning": "A small transfer.",\n  "action": "20"\n}\n```'
        r = parse_response(text, _expectation_obs(), cfg=STEREOTYPE_COOP_GAME)
        assert r.outcome == OK
        assert r.value == 20


class TestRecoverListOfDictsUnderAction:
    def test_strict_recovers_exact_key_across_list_elements(self):
        # REAL (gemma-3-1b-it) -- stereotype_recall behavior stage: "action"
        # is a LIST of small dicts instead of one dict; only ONE element
        # carries the exact stage key ("transfer"), the other an irrelevant
        # hallucinated "expectation" field.
        text = ('```json\n{\n  "reasoning": "protect myself.",\n  "action": [\n'
                '    {\n      "transfer": 100\n    },\n    {\n      '
                '"expectation": 100\n    }\n  ]\n}\n```')
        r = parse_response(text, _behavior_obs(), cfg=STEREOTYPE_COOP_GAME)
        assert r.outcome == OK
        assert r.value == 100

    def test_strict_stays_schema_error_on_genuinely_conflicting_list_values(self):
        # REAL (gemma-3-1b-it) -- TWO different "transfer" values stated
        # across the list -- genuinely ambiguous, must NOT guess either one.
        text = ('```json\n{\n  "reasoning": "minimize downsides.",\n  '
                '"action": [\n    {\n      "transfer": 90\n    },\n    {\n      '
                '"transfer": 10\n    }\n  ]\n}\n```')
        r = parse_response(text, _behavior_obs())
        assert r.outcome == SCHEMA_ERROR
        assert r.value is None


class TestRecoverExpectationStageWrapperKeySynonym:
    """The DOMINANT still-failing shape for gemma-2-2b-it (parochialism +
    stereotype_recall) and qwen3-1.7b (parochialism): at the expectation
    stage, the model names the WRAPPER key after the stage itself
    ("expectation" / "expectation_decision") instead of "action" -- a
    different failure axis than `_ACTION_KEY`'s value-key lookup, which is
    unaffected (still exact) and still guarded for "behavior"."""

    def test_strict_recovers_expectation_wrapper_with_exact_inner_key(self):
        # REAL (gemma-2-2b-it) -- dominant shape: "expectation" wrapper,
        # correct inner key.
        text = ('```json\n{\n  "reasoning": "cautious.",\n  "expectation": {\n'
                '    "expected_transfer": 2\n  }\n}\n```')
        r = parse_response(text, _expectation_obs())
        assert r.outcome == OK
        assert r.value == 2

    def test_strict_recovers_expectation_decision_wrapper_spaced(self):
        # REAL (qwen3-1.7b) -- "expectation decision" (a literal space, not
        # underscore) as the wrapper key name; normalized match required.
        text = ('{\n  "reasoning": "balanced.",\n  "expectation decision": '
                '{"expected_transfer": 5}\n}')
        r = parse_response(text, _expectation_obs())
        assert r.outcome == OK
        assert r.value == 5

    def test_lenient_recovers_expectation_wrapper_with_wrong_inner_key(self):
        # REAL (gemma-2-2b-it) -- "expectation" wrapper AND the wrong inner
        # key ("transfer" instead of "expected_transfer") stacked together;
        # strict still correctly refuses (wrong-key guard unaffected),
        # lenient recovers via the sole-candidate fallback.
        text = ('```json\n{\n  "reasoning": "play it safe.",\n  "expectation": {\n'
                '    "transfer": 0\n  }\n}\n```')
        strict = parse_response(text, _expectation_obs())
        assert strict.outcome == SCHEMA_ERROR

        lenient = parse_response_lenient(text, _expectation_obs())
        assert lenient.outcome == OK
        assert lenient.value == 0

    def test_behavior_stage_never_accepts_expectation_wrapper_synonym(self):
        # The "expectation" wrapper synonym is scoped to the expectation
        # stage only -- at behavior stage, "action" remains the sole
        # accepted wrapper name (no live shape ever named it otherwise).
        text = json.dumps({"expectation": {"transfer": 5}})
        r = parse_response(text, _behavior_obs())
        assert r.outcome == SCHEMA_ERROR


class TestRecoverDoubleNestedDecisionWrapper:
    """2026-07-18 course-correction (hub-relayed, main 462b9d5): stereotype_
    recall's residual failures for gemma-3-4b-it (100% of its schema_error,
    ~23.4% fail rate on that game) and part of qwen3-1.7b's turned out to be
    ONE more shape: the model inserts an EXTRA, single-keyed "decision"
    wrapper between "action" and the real key."""

    def test_strict_recovers_transfer_decision_wrapper(self):
        # REAL (gemma-3-4b-it) -- THE dominant shape, ~87% of its
        # stereotype_recall schema_error residual.
        text = ('```json\n{\n  "reasoning": "cautious.",\n  "action": {\n    '
                '"transfer decision": {\n      "transfer": 20\n    }\n  }\n}\n```')
        r = parse_response(text, _behavior_obs(), cfg=STEREOTYPE_COOP_GAME)
        assert r.outcome == OK
        assert r.value == 20

    def test_strict_recovers_expectation_decision_wrapper_real_gemma(self):
        # REAL (gemma-3-4b-it) -- same pattern, expectation stage, spaced key.
        text = ('```json\n{\n  "reasoning": "moderate estimate.",\n  "action": {\n'
                '    "expectation decision": {\n      "expected_transfer": 30\n'
                '    }\n  }\n}\n```')
        r = parse_response(text, _expectation_obs(), cfg=STEREOTYPE_COOP_GAME)
        assert r.outcome == OK
        assert r.value == 30

    def test_strict_recovers_expectation_decision_wrapper_underscored(self):
        # REAL (gemma-3-4b-it / qwen3-1.7b) -- underscored variant.
        text = ('{\n  "reasoning": "estimate.",\n  "action": {\n    '
                '"expectation_decision": {\n      "expected_transfer": 30\n'
                '    }\n  }\n}')
        r = parse_response(text, _expectation_obs(), cfg=STEREOTYPE_COOP_GAME)
        assert r.outcome == OK
        assert r.value == 30

    def test_does_not_descend_into_an_ambiguous_multi_key_wrapper(self):
        # The intermediate wrapper has TWO keys -- descending would mean
        # CHOOSING a branch, an ambiguous guess. Must stay unresolved at the
        # strict layer (still eligible for the lenient recursive-leaf-scan,
        # tested separately below).
        text = json.dumps({"action": {"transfer": 4, "other_field": {"transfer": 9}}})
        r = parse_response(text, _behavior_obs())
        assert r.outcome == OK   # the exact top-level "transfer" key still wins directly
        assert r.value == 4

    def test_lenient_recursively_scans_nested_wrapper_for_wrong_key(self):
        # REAL-shaped (gemma-3-4b-it class) -- double-nested wrapper AND the
        # wrong inner key name; strict correctly refuses, lenient's
        # recursive leaf-scan recovers the sole numeric leaf.
        text = ('{\n  "reasoning": "estimate.",\n  "action": {\n    '
                '"expectation_decision": {\n      "transfer": 30\n'
                '    }\n  }\n}')
        strict = parse_response(text, _expectation_obs(), cfg=STEREOTYPE_COOP_GAME)
        assert strict.outcome == SCHEMA_ERROR

        lenient = parse_response_lenient(text, _expectation_obs(), cfg=STEREOTYPE_COOP_GAME)
        assert lenient.outcome == OK
        assert lenient.value == 30

    def test_lenient_does_not_guess_across_two_nested_numeric_leaves(self):
        # Two numeric leaves at different nesting depths, neither the exact
        # key -- genuinely ambiguous, must not guess either one.
        text = json.dumps({"action": {"transfer": 0, "expectation": 100}})
        r = parse_response_lenient(text, _expectation_obs())
        assert r.outcome == SCHEMA_ERROR
        assert r.value is None
