"""
Unit tests for the H2/H3/H4 faithfulness-panel fixes to
`games.pgg_verbatim_prompt` (2026-07-16), grounded in Herrmann et al. (2008)
SOM pp.13, 15, 17, 19.
"""
from __future__ import annotations

from llm.game import DEFAULT_GAME
from games.pgg_verbatim_prompt import (
    build_n_system_block, build_p_transition_turn, build_contribute_turn,
)


# --------------------------------------------------------------------------- #
# H3: the inline "belief" key must be gone from the N system block's OUTPUT
# FORMAT (Herrmann's PGG never elicited a stated belief).
# --------------------------------------------------------------------------- #
def test_h3_belief_key_removed_from_output_format():
    text = build_n_system_block()
    assert '"belief"' not in text
    assert '"reasoning"' in text
    assert '"action"' in text


# --------------------------------------------------------------------------- #
# H4: the "with the same people in the group" sentence (SOM p.19, step 8) must
# be present at the N->P transition.
# --------------------------------------------------------------------------- #
def test_h4_same_people_in_the_group_sentence_restored():
    text = build_p_transition_turn(n_rounds=10)
    assert "repeated 10 times with the same people in the group" in text


# --------------------------------------------------------------------------- #
# H2: per-period income + cumulative feedback (SOM p.13 "Result screen" / N;
# p.16-17 "Income screen at the end of the second stage" / P).
# --------------------------------------------------------------------------- #
def test_h2_round_1_has_no_feedback_lines_nothing_prior():
    text = build_contribute_turn(1, 10, is_p=False)
    assert "Sum of contributions" not in text
    assert "Income from retained tokens" not in text
    assert "total income" not in text


def test_h2_n_condition_feedback_fields_and_values():
    text = build_contribute_turn(
        2, 10, is_p=False, contribution_vector=[12, 0, 0, 36],
        retained_income_last=8, project_income_last=19.2,
        period_income_last=27.2, cumulative_income_last=27.2,
    )
    # SOM p.13 field order: contribution vector (DEV-6 accepted omission of
    # "yours was X"), Sum of contributions, Income from retained tokens,
    # Income from the project, Your total income in this period, Your total
    # income including this period.
    for line in ["Sum of contributions: 48 tokens.",
                "Income from retained tokens: 8 points.",
                "Income from the project: 19.2 points.",
                "Your total income in this period: 27.2 points.",
                "Your total income including this period: 27.2 points."]:
        assert line in text
    order = [text.index(s) for s in [
        "Sum of contributions", "Income from retained tokens",
        "Income from the project", "Your total income in this period",
        "Your total income including this period"]]
    assert order == sorted(order), "SOM p.13 field order not preserved"


def test_h2_n_condition_omits_fields_when_caller_has_no_number_yet():
    """A caller that doesn't have the income figures (e.g. an older call site)
    must not get a fabricated placeholder -- the line is simply omitted."""
    text = build_contribute_turn(2, 10, is_p=False, contribution_vector=[5, 5, 5, 5])
    assert "Income from retained tokens" not in text
    assert "Sum of contributions: 20 tokens." in text   # derived from the vector alone


def test_h2_p_condition_feedback_fields_and_values_and_order():
    text = build_contribute_turn(
        2, 10, is_p=True, contribution_vector=[15, 15, 15, 15],
        received_last=4, retained_income_last=5, project_income_last=24,
        costs_assigned_last=3, period_income_last=17, cumulative_income_last=42,
    )
    # SOM p.16-17 field order: income at the first stage, costs of assigning
    # deduction points, amount of received deduction-points, income reduction
    # through deduction points, your income in this period, your total income
    # including this period.
    for line in ["Your income at the first stage: 29 points.",
                "Your costs of assigning deduction points: 3 points.",
                "Amount of received deduction-points: 4 (you are not told by whom).",
                "Income reduction through deduction points: 12 points.",
                "Your income in this period: 17 points.",
                "Your total income including this period: 42 points."]:
        assert line in text
    order = [text.index(s) for s in [
        "Your income at the first stage", "Your costs of assigning deduction points",
        "Amount of received deduction-points", "Income reduction through deduction points",
        "Your income in this period", "Your total income including this period"]]
    assert order == sorted(order), "SOM p.16-17 field order not preserved"


def test_h2_p_received_line_ungated_shows_even_at_zero():
    """Ungate fix (2026-07-16): a genuinely-zero received count must still be
    SHOWN (SOM's screen always displays the field), not silently skipped the
    way the old `if is_p and received_last:` (truthy) check did."""
    text = build_contribute_turn(2, 10, is_p=True, received_last=0)
    assert "Amount of received deduction-points: 0 (you are not told by whom)." in text
    assert "Income reduction through deduction points: 0 points." in text


def test_h2_no_echo_of_raw_own_contribution_value_dev6_unaffected():
    """DEV-6 (accepted, disclosed, NOT fixed): no line literally restates "your
    contribution was X" -- only DERIVED income figures are new."""
    text = build_contribute_turn(
        2, 10, is_p=False, contribution_vector=[12, 0, 0, 36],
        retained_income_last=8, project_income_last=19.2,
        period_income_last=27.2, cumulative_income_last=27.2,
    )
    assert "your contribution was" not in text.lower()
    assert "yours was" not in text.lower()
