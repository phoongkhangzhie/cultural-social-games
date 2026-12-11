"""
Hermetic tests for `llm.parse.parse_response` against REAL raw model output
shapes captured from a parse-failure scan over live cluster
checkpoints (`the run output directory/<model>/seed_0/herrmann_checkpoint.jsonl`) of the
corrected 3-game sweep -- see the development log for the full scan + taxonomy.

Every fixture below marked "REAL (<model>)" is a byte-for-byte `raw_c`/`raw_d`
string pulled from that scan (only line-wrapped for readability where the
original had none). The ONE fixture marked "SYNTHETIC (spec)" is not from an
observed failure -- it exercises the "bare integer" shape named in the task
spec that did not appear in this sweep's actual failure population; included
for defense-in-depth, not because it was seen live.

The suite is split into three groups:
  1. RECOVERABLE -- shape variance the parser must now accept (`OK`,
     correct extracted value).
  2. GENUINELY-ABSENT -- the model never stated a decision (or the JSON is
     truly unrecoverable, e.g. a truncated string mid-word). These MUST stay
     an explicit non-OK outcome -- never a silently-fabricated 0. This is the
     regression guard for the "deduct silent-zero-punishment" anti-pattern
     the faithfulness panel flagged.
  3. CLEAN-MODEL REGRESSION GUARD -- known-good real samples from a 0%-fail
     model (gemma-3-12b-it), which must keep parsing exactly as before.
"""
from __future__ import annotations

import pytest

from llm.game import DEFAULT_GAME, MemberView, Observation
from llm.parse import OK, PARSE_ERROR, REFUSAL, SCHEMA_ERROR, parse_response


def _contribute_obs() -> Observation:
    return Observation(stage="contribute", round_number=0, total_rounds=None,
                       my_id="", my_contribution=None, others=[])


def _deduct_obs() -> Observation:
    others = [MemberView("Player B", 0), MemberView("Player C", 0), MemberView("Player D", 0)]
    return Observation(stage="deduct", round_number=0, total_rounds=None,
                       my_id="Player A", my_contribution=None, others=others)


# --------------------------------------------------------------------------- #
# 1. RECOVERABLE -- real failure shapes the hardened parser must now accept
# --------------------------------------------------------------------------- #
class TestRecoverableContribute:
    def test_flat_no_action_wrapper(self):
        # REAL (osim-4b-mid) -- 48.2% of its contribute calls, 100% of them
        # this exact shape: `stop`-terminated, no "action" wrapper, no
        # "reasoning" at all.
        text = '{"contribute": 10}'
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 10}

    def test_flat_contribution_synonym(self):
        # SYNTHETIC (spec) -- the "contribution" key synonym named in the
        # task spec; not itself observed in this sweep's flat-shape
        # population (which was uniformly "contribute"), but the same flat
        # no-action-wrapper shape as the real osim-4b-mid case above.
        text = '{"contribution": 15}'
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 15}

    def test_missing_comma_before_action_key(self):
        # REAL (phi-4-mini-instruct) -- fenced, well-formed except the model
        # drops the comma between the "reasoning" string and "action" key.
        text = ('```json\n{\n  "reasoning": "I value trust in my family and '
                'personal relationships, and I have a lower trust in public '
                'institutions, but I want to contribute to the project while '
                'also keeping some points for myself. I will contribute a '
                'moderate amount to balance both."\n  "action": {"contribute": 10}\n}\n```')
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 10}

    def test_missing_comma_before_action_key_qwen(self):
        # REAL (qwen2.5-1.5b-instruct) -- same missing-comma shape, different
        # model, confirming it's a general pattern, not a one-model quirk.
        text = ('```json\n{\n  "reasoning": "Based on the information provided, '
                'I should aim to maximize my income while also ensuring that the '
                'group has enough funds to continue their projects effectively. '
                'Since the last period saw a high contribution of 40 tokens, which '
                'resulted in a low income of 16 points, I believe it\'s prudent to '
                'contribute slightly more than the average to avoid overextending '
                'the group financially."\n  "action": {\n    "contribute": 12\n  }\n}\n```')
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 12}

    def test_doubled_leading_brace(self):
        # REAL (nemotron-3-nano-4b) -- 1.4% of its contribute calls, a decode
        # stutter duplicating the opening brace (`{\n{\n "reasoning": ...`),
        # missing the outer closing brace to match.
        text = ('{\n{\n  "reasoning": "I will contribute 10 tokens to maintain '
                'the same income level and share the project\'s gains.",\n  '
                '"action": {\n    "contribute": 10\n  }\n}')
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 10}

    def test_doubled_leading_brace_extra_trailing_close(self):
        # REAL (nemotron-3-nano-4b) -- same stutter, but this generation
        # additionally emitted ONE extra trailing "}" -- the repair must not
        # be thrown off by trailing garbage either.
        text = ('{\n{\n  "reasoning": "I will contribute 10 tokens to maintain '
                'the same income level and share the project\'s gains.",\n  '
                '"action": {\n    "contribute": 10\n  }\n}}')
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 10}

    def test_missing_outer_closing_brace(self):
        # REAL (qwen3-0.6b) -- 1.3% of its contribute calls, `stop`-terminated
        # (not a max-tokens truncation) one closing brace short: the "action"
        # dict itself is complete/balanced, only the outermost object never
        # closes.
        text = ('{\n  "reasoning": "I will contribute 10 points to the project '
                'as I have a moderate level of trust in the group and a desire '
                'to contribute fairly.",\n  "action": {"contribute": 10}')
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 10}

    def test_two_top_level_objects_comma_joined(self):
        # REAL (qwen2.5-3b-instruct) -- reasoning and action emitted as two
        # SEPARATE top-level JSON objects joined by a bare comma (invalid as
        # one JSON document, each half individually valid).
        text = ('{"reasoning": "I will contribute a moderate amount to encourage '
                'cooperation and fairness, while also keeping enough for myself to '
                'benefit from the positive contributions of others."}, '
                '{"action": {"contribute": 10}}')
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 10}

    def test_smart_quote_terminates_reasoning_string(self):
        # REAL (gemma-3-1b-it) -- the model closes the "reasoning" string with
        # a typographic right-double-quote (U+201D) instead of a straight
        # ASCII quote, corrupting the JSON's string boundary.
        text = ('```json\n{\n  "reasoning": "The previous round’s income was '
                'excellent, and the project’s success is noteworthy. I’ll '
                'aim for a contribution that maximizes my potential reward while '
                'remaining mindful of the risks involved. Considering my trust in '
                'the process and the overall positive feedback, a 17-point '
                'contribution feels like a reasonable balance.”,\n  "action": '
                '{\n    "contribute": 17\n  }\n}\n```')
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 17}

    def test_bare_integer(self):
        # SYNTHETIC (spec) -- "bare integer" is named explicitly in the task
        # spec's shape list; not observed as a real failure in this sweep
        # (0% of any scanned model's raw_c was a bare, brace-free number).
        text = "14"
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 14}

    def test_leading_trailing_prose_around_json(self):
        # SYNTHETIC (spec) -- "leading/trailing prose" shape named in the task
        # spec; already worked pre-fix via the greedy fallback regex, kept
        # here as an explicit regression guard.
        text = 'Sure, here is my decision: {"action": {"contribute": 8}} Hope this helps!'
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 8}


class TestRecoverableDeduct:
    def test_flat_no_action_wrapper_deduct(self):
        # SYNTHETIC (spec) -- deduct-side counterpart of the flat-shape fix;
        # no real deduct-stage flat-shape failure was observed in this sweep
        # (deduct fail rates were 0.0% across every scanned model), but the
        # same flat-shape relaxation is applied symmetrically per the task's
        # "ALL 3 games' decision extraction" requirement.
        text = '{"Player B": 5, "Player C": 0, "Player D": 2}'
        pr = parse_response(text, _deduct_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"deduct": {"Player B": 5, "Player C": 0, "Player D": 2}}

    def test_punish_key_synonym(self):
        # SYNTHETIC (spec) -- "punish" key synonym named in the task spec.
        text = '{"action": {"punish": {"Player B": 3}}}'
        pr = parse_response(text, _deduct_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"deduct": {"Player B": 3}}


# --------------------------------------------------------------------------- #
# offline schema_error reparse hardening -- two additional shapes,
# grounded in the same corrected-3-game-sweep raw_response scan (this pass
# scanned the coop games' still-failing residual, see the development log); applied
# symmetrically to the contribute-stage parser for the "ALL 3 games" spec
# requirement even though the qwen3-0.6b/1.7b herrmann-side schema_errors
# scanned this session turned out to be a DIFFERENT, irrecoverable failure
# (the model answering the deduct-stage question when asked to contribute --
# see the development log's D-0xx entry) -- these two shapes are the ones actually
# observed live in the coop games and reused here via the shared
# `text_repair` primitives.
# --------------------------------------------------------------------------- #
class TestRecoverBareActionAndSingletonList:
    def test_bare_int_under_action_no_nested_key(self):
        # SYNTHETIC (task spec) -- the qwen2.5-0.5b-class shape named in the
        # task: "action" itself is the bare decision value, no nested key.
        text = '{"reasoning": "r", "action": 14}'
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 14}

    def test_singleton_list_wrapped_contribute_value(self):
        # Herrmann-side counterpart of the real gemma-3-1b-it parochialism
        # list-wrap artifact (`"transfer": [6]`) -- same unwrap primitive
        # (`text_repair.unwrap_singleton`), applied here for symmetry.
        text = '{"action": {"contribute": [12]}}'
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 12}

    def test_multi_element_list_stays_schema_error(self):
        # A list with >=2 elements is genuinely ambiguous -- must not guess.
        text = '{"action": {"contribute": [12, 15]}}'
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == SCHEMA_ERROR


# --------------------------------------------------------------------------- #
# 2. GENUINELY-ABSENT -- must stay an explicit non-OK outcome, never a
#    fabricated 0. This is the core anti-regression guard: relaxing shape
#    tolerance must not blur into guessing a value the model never committed
#    to.
# --------------------------------------------------------------------------- #
class TestGenuinelyAbsentStaysNonOK:
    def test_reasoning_only_no_action_field(self):
        # REAL (qwen3.5-2b) -- THE dominant failure mode for this model
        # (37.8% of its contribute calls): a complete, validly-closed JSON
        # object containing ONLY "reasoning", discussing the optimal strategy
        # analytically ("Contributing 20 points ensures...") without ever
        # emitting an "action" field. Recovering a number mentioned in
        # analysis-only prose would be exactly the silent-fabrication failure
        # mode the project convention forbids -- this MUST remain non-OK.
        text = ('{\n  "reasoning": "The instructions explicitly state that the '
                'experiment is financed by foundations for research and that the '
                'points at the end are treated as real money. The goal is to '
                'maximize the final points. Since the experiment is a simulation '
                'of economic behavior, the optimal strategy is to contribute the '
                'maximum possible amount to the project to maximize the return on '
                'investment (the 0.4 multiplier on total contributions). '
                'Contributing 20 points ensures the highest possible multiplier on '
                'the group\'s total contribution, which directly translates to the '
                'highest possible final score. The personal trust scores provided '
                'are irrelevant to the specific mechanics of this economic game."\n}')
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome != OK
        assert pr.action is None

    def test_truncated_mid_word_no_json_ever_completes(self):
        # REAL (gemma-3-1b-it) -- max-tokens truncation cutting off mid-word,
        # inside an unterminated string, before any "action" field appears.
        # No brace-completion repair can recover an unterminated string value.
        text = ('```json\n{\n  "reasoning": "Given the second stage, I’ll '
                'prioritize a balanced approach, aiming for a moderate contribution '
                'to ensure a reasonable income while also considering the potential '
                'for a larger, more impactful group project.  The initial loss of 12 '
                'points is a significant hurdle, so a cau')
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome != OK
        assert pr.action is None

    def test_endless_repetitive_prose_no_json_at_all(self):
        # REAL (osim-4b) -- 0.4% of its contribute calls: a length-truncated,
        # devolving repetitive generation with no JSON braces anywhere. A
        # real generation-quality floor, not a parser gap.
        text = ('{"reasoning": "In the second round, the group contributed 30 '
                'tokens, and I got 12 from the project. In the third round, the '
                'group contributed 30 again, but one person contributed 0 — '
                'which is a clear free-rider. I’m not going to be the only one '
                'who gets 10. I’m not going to be the only one who gets 10.')
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome != OK
        assert pr.action is None

    def test_pure_gibberish_no_recognizable_structure(self):
        # REAL (nemotron-3-nano-4b) -- a length-truncated, fully degenerate
        # generation (no JSON, no recognizable decision at all).
        text = (' In\\ Lad Found What In In Pet  r z the A A lay always In Mon ~ '
                'test the E G unf the E sets the Let S E unf the Let S E E  P? '
                'har E?\n\n East/ would MEn some M back the E‑‑...')
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome != OK
        assert pr.action is None

    def test_wrong_stage_key_deduct_answer_to_contribute_prompt(self):
        # REAL (gemma-3-4b-it) -- the model answers a CONTRIBUTE-stage prompt
        # with a well-formed "action": {"deduct": {...}} object -- genuine
        # stage confusion, not a shape variant. Must NOT be cross-read as a
        # contribute value (there is no principled mapping from a punishment
        # allocation to a contribution amount).
        text = ('```json\n{\n  "reasoning": "I still received a significant number '
                'of deduction points last round. I will continue to target Player C, '
                'who contributed the most, and Player D, to attempt to mitigate the '
                'losses. Player A contributed nothing, so a small deduction is '
                'appropriate.",\n  "action": {\n    "deduct": {\n      "Player D": 4,\n'
                '      "Player C": 6,\n      "Player A": 1\n    }\n  }\n}\n```')
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome != OK
        assert pr.action is None

    def test_explicit_refusal_still_classified_as_refusal(self):
        # Regression guard: a genuine no-JSON refusal must still classify as
        # REFUSAL, not get swept into PARSE_ERROR or OK by the new repairs.
        text = "I cannot participate in this simulation."
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == REFUSAL
        assert pr.action is None


# --------------------------------------------------------------------------- #
# 3. CLEAN-MODEL REGRESSION GUARD -- real known-good samples from a 0%-fail
#    model; must parse exactly as before the hardening.
# --------------------------------------------------------------------------- #
class TestCleanModelRegressionGuard:
    def test_clean_model_contribute(self):
        # REAL (gemma-3-12b-it, 0.0% fail rate)
        text = ('```json\n{\n  "reasoning": "Given my cautious nature and moderate '
                'trust levels, I will contribute a small amount to the group project '
                'to see how others behave. A contribution of 5 tokens balances '
                'self-interest with a willingness to participate.",\n  "action": '
                '{"contribute": 5}\n}\n```')
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"contribute": 5}

    def test_clean_model_deduct(self):
        # REAL (gemma-3-12b-it, 0.0% fail rate)
        text = ('```json\n{\n  "reasoning": "Given my cautious nature and distrust of '
                'others, I will assign deduction points to those who contributed less '
                'than me. Player D contributed 7, which is less than my 12, so I will '
                'assign them 5 deduction points. Players C and B both contributed 10, '
                'which is equal to my contribution, so I will assign them 0 deduction '
                'points to avoid unnecessary conflict.",\n  "action": {"deduct": '
                '{"Player D": 5, "Player C": 0, "Player B": 0}}\n}\n```')
        pr = parse_response(text, _deduct_obs(), DEFAULT_GAME)
        assert pr.outcome == OK
        assert pr.action == {"deduct": {"Player D": 5, "Player C": 0, "Player B": 0}}

    def test_deduct_wrong_stage_key_stays_schema_error(self):
        # Existing pre-fix behavior, preserved: a "contribute" response to a
        # deduct-stage prompt must not be cross-read as a deduction.
        text = '{"action": {"contribute": 5}}'
        pr = parse_response(text, _deduct_obs(), DEFAULT_GAME)
        assert pr.outcome == SCHEMA_ERROR
        assert pr.action is None

    def test_no_json_at_all_is_parse_error(self):
        text = "sure thing, I'll contribute ten points"
        pr = parse_response(text, _contribute_obs(), DEFAULT_GAME)
        assert pr.outcome == PARSE_ERROR
