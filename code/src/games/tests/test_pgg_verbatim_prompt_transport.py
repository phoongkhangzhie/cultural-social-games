"""
Unit tests for the H-B1/H-B2/H-S3 faithfulness-panel PASS-2 (transport) fixes to
`games.pgg_verbatim_prompt` (2026-07-16), grounded in Herrmann et al. (2008) SOM
pp.13, 16, 19.

These are RED-BEFORE-GREEN for H-B1 in the sense the docstring below explains:
before the fix, `build_deduct_turn` never declared the deduct output schema at
all, so `test_h_b1_deduct_turn_declares_deduct_schema` would have failed against
the pre-fix function body (no "OUTPUT FORMAT" section, no `action.deduct` shape
anywhere in the rendered text).
"""
from __future__ import annotations

from llm.game import DEFAULT_GAME, GameConfig
from games.pgg_verbatim_prompt import build_deduct_turn, build_p_transition_turn


# --------------------------------------------------------------------------- #
# H-B1: the deduct turn must declare the deduct-stage output schema, keyed by
# THIS round's fresh member labels -- it is the only place that schema CAN be
# declared (labels are re-randomised every period; the system block only ever
# declares the fixed CONTRIBUTE shape).
# --------------------------------------------------------------------------- #
def test_h_b1_deduct_turn_declares_deduct_schema():
    text = build_deduct_turn([("Player B", 10), ("Player C", 5), ("Player D", 0)])
    assert "OUTPUT FORMAT" in text
    assert '"action":' in text
    assert '"deduct":' in text
    # every fresh label for THIS round must appear inside the declared schema,
    # not just in the "contributed" recap sentence
    for label in ("Player B", "Player C", "Player D"):
        assert f'"{label}"' in text


def test_h_b1_deduct_schema_uses_this_rounds_labels_not_a_stale_set():
    """The schema must track `others_labeled` -- a DIFFERENT re-randomised label
    set on a later round must produce a DIFFERENT declared schema, proving the
    schema isn't a hardcoded/cached string."""
    text_round_a = build_deduct_turn([("Player A", 1), ("Player B", 2), ("Player C", 3)])
    text_round_b = build_deduct_turn([("Player B", 1), ("Player C", 2), ("Player D", 3)])
    assert '"Player A"' in text_round_a and '"Player A"' not in text_round_b
    assert '"Player D"' in text_round_b and '"Player D"' not in text_round_a


def test_h_b1_deduct_schema_cap_matches_cfg_max_deduct_per_target():
    cfg = GameConfig(max_deduct_per_target=7)
    text = build_deduct_turn([("Player A", 1), ("Player B", 2), ("Player C", 3)], cfg=cfg)
    assert "0..7" in text


def test_h_b1_deduct_turn_still_ends_asking_for_the_json_object():
    text = build_deduct_turn([("Player A", 1), ("Player B", 2), ("Player C", 3)])
    assert "JSON object" in text


# --------------------------------------------------------------------------- #
# H-B2: period `n_rounds`'s own N-condition result screen must be carried into
# the N->P transition turn (SOM p.19 steps 6->7 -- the last N period gets the
# same result/info screens as every other period BEFORE the second-experiment
# announcement).
# --------------------------------------------------------------------------- #
def test_h_b2_transition_omits_period_10_screen_when_caller_has_no_numbers():
    """Backward-compatible: an older call site (or a bare unit-test call) with no
    feedback params gets the SAME transition text as before -- no fabricated
    placeholder screen."""
    text = build_p_transition_turn(n_rounds=10)
    assert "Sum of contributions" not in text
    assert "Income from retained tokens" not in text
    assert "This experiment is now finished" in text


def test_h_b2_transition_carries_period_10_feedback_before_the_announcement():
    text = build_p_transition_turn(
        n_rounds=10, contribution_vector=[12, 0, 0, 36],
        retained_income_last=8, project_income_last=19.2,
        period_income_last=27.2, cumulative_income_last=27.2,
    )
    for line in ["Sum of contributions: 48 tokens.",
                "Income from retained tokens: 8 points.",
                "Income from the project: 19.2 points.",
                "Your total income in this period: 27.2 points.",
                "Your total income including this period: 27.2 points."]:
        assert line in text
    # SOM p.19 step 6->7: period n_rounds's OWN screen is shown BEFORE the
    # transition announcement, not after.
    assert text.index("Sum of contributions") < text.index("This experiment is now finished")
    assert text.index("Your total income including this period") < text.index(
        "This experiment is now finished")


def test_h_b2_transition_no_echo_of_raw_own_contribution_value():
    """Same DEV-6 no-echo discipline as the H2 fix -- only derived income
    figures, never a literal "your contribution was X" restatement."""
    text = build_p_transition_turn(
        n_rounds=10, contribution_vector=[12, 0, 0, 36],
        retained_income_last=8, project_income_last=19.2,
        period_income_last=27.2, cumulative_income_last=27.2,
    )
    assert "your contribution was" not in text.lower()
    assert "yours was" not in text.lower()


# --------------------------------------------------------------------------- #
# H-S3: the P income-clamp PROSE must match SOM p.16's boxed formula -- the
# floor applies ONLY to (first-stage income minus the received-points
# reduction); the cost of assigned points is subtracted AFTER that floor, so
# the period income can still go negative from the actor's own assigned costs.
# --------------------------------------------------------------------------- #
def test_h_s3_clamp_prose_floors_before_cost_subtraction():
    text = build_p_transition_turn(n_rounds=10)
    assert "if that is negative, it is set to 0" in text
    # the OLD (wrong) wording folded the assigned cost INSIDE the floored
    # quantity -- must be gone.
    assert "minus (the deduction points you assigned), and if that would be " \
           "negative it is set to 0 minus the cost" not in text
    # floor language must appear strictly before the cost-subtraction sentence
    assert text.index("it is set to 0") < text.index("subtract the cost of the deduction points")


def test_h_s3_clamp_prose_notes_period_income_can_still_go_negative():
    text = build_p_transition_turn(n_rounds=10)
    assert "can still be reduced by your own assigned costs" in text
