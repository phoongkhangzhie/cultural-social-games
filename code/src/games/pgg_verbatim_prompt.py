"""
Verbatim-anchored text blocks for the Herrmann multi-turn conversation
(methodology/multi-turn-game-build-spec.md Section 3, methodology/verbatim-
instructions-spec.md Section 1). Every string here is the DIRECT successor of a
proposed string in one of those two specs -- cited inline. Distinct from
`herrmann/prompt.py` (the single-shot, injected-state transport this build
supersedes for the multi-turn path) so the existing single-shot call sites are
left completely unchanged.

Three functions, matching the three places new text enters a persona's thread:
  * `build_n_system_block`   -- system block1 for the N condition (rules + the
    contribution-payoff worked example). NO punishment content (build-spec Section
    3.2: "a real subject is not told the punishment rules during N").
  * `build_p_transition_turn` -- the ONE user turn at the N->P boundary: the
    verbatim carryover announcement + the punishment rules + the punishment worked
    example + the P round-1 contribution request (build-spec Section 3.3).
  * `build_contribute_turn` / `build_deduct_turn` -- the per-round user turns
    (build-spec Section 3.2).

Action language stays NEUTRAL ("deduct points") -- never punish/antisocial
(anti-circularity, matching every other prompt module in this repo).
"""
from __future__ import annotations
from typing import Optional

from llm.game import GameConfig, DEFAULT_GAME


def build_n_system_block(cfg: GameConfig = DEFAULT_GAME, *, n_rounds: int = 10) -> str:
    """block1 for the N condition (verbatim-instructions-spec Section 1.1 + the
    contribution-payoff worked example, build-spec Section 6). No deduction-stage
    content -- the P rules are introduced only at the N->P transition turn."""
    n, E, m = cfg.n_players, cfg.endowment, cfg.multiplier
    return (
        "You are taking part in an economic experiment financed by various foundations "
        "for research. If you read the following instructions carefully, you can, "
        "depending on your decisions, earn a considerable amount of money -- this study "
        "uses points as its currency; treat the points you finish with as real.\n"
        "\n"
        f"The experiment is divided into {n_rounds} separate periods. In each period you "
        f"are in a group of {n} -- you and {n - 1} other participants in this study -- and "
        "the composition of the group stays the same for all periods.\n"
        "\n"
        f"At the beginning of each period you receive an endowment of {E} tokens. You "
        f"decide how many of the {E} tokens (a number between 0 and {E}) to contribute to "
        "a group project and how many to keep for yourself.\n"
        "\n"
        f"Your income each period is: ({E} - your contribution) + {m / n:.1f} x (the total "
        f"contributions of all {n} group members to the project). Each group member's "
        "income from the project is calculated the same way, so every member receives the "
        "same income from the project.\n"
        "\n"
        f"For example, if the other {n - 1} members contribute 30 tokens in total and you "
        f"contribute 15, your income is ({E} - 15) + {m / n:.1f} x (30 + 15) = "
        f"{E - 15} + {(m / n) * 45:.0f} = {(E - 15) + (m / n) * 45:.0f} points.\n"
        "\n"
        "Each period, before you decide, you will see a randomly-ordered list of the "
        f"{n} members' contributions from the previous period (identities not shown; "
        "the order changes randomly each period, so you cannot track any individual "
        "member across periods).\n"
        "\n"
        "OUTPUT FORMAT\n"
        "Respond with ONE JSON object and nothing else -- no prose before or after, no "
        "code fences. Use exactly these keys, in this order:\n"
        "  \"reasoning\": a brief string explaining your choice.\n"
        f"  \"action\":    {{\"contribute\": <integer 0..{E}>}}\n"
        "Use integers only. Decide as the person described above would.\n"
    )


def _n_result_screen_lines(contribution_vector: Optional[list[int]],
                           retained_income_last: Optional[float],
                           project_income_last: Optional[float],
                           period_income_last: Optional[float],
                           cumulative_income_last: Optional[float]) -> list[str]:
    """SOM p.13 "Result screen" (N condition) feedback lines -- shared by
    `build_contribute_turn`'s N branch (round > 1, mid-N-condition) and
    `build_p_transition_turn` (H-B2 fix, 2026-07-16: period `n_rounds`'s OWN
    result screen must be shown too, right before the "this experiment is now
    finished" announcement -- SOM p.19 step 6->7: the N-experiment's last
    period gets the same result/info screens as every other period BEFORE
    subjects are told the second experiment follows; the old transition turn
    skipped straight to the announcement, discarding period 10's feedback
    entirely). Each line is omitted (never fabricated) when the caller has no
    number for it, same discipline as the H2 fix above."""
    lines: list[str] = []
    if contribution_vector is not None:
        vals = ", ".join(str(v) for v in contribution_vector)
        lines.append(
            "Last period the four contributions to the project were, in a randomly "
            f"ordered list (identities not shown): {vals} tokens."
        )
        lines.append(f"Sum of contributions: {sum(contribution_vector)} tokens.")
    if retained_income_last is not None:
        lines.append(f"Income from retained tokens: {retained_income_last:g} points.")
    if project_income_last is not None:
        lines.append(f"Income from the project: {project_income_last:g} points.")
    if period_income_last is not None:
        lines.append(f"Your total income in this period: {period_income_last:g} points.")
    if cumulative_income_last is not None:
        lines.append(f"Your total income including this period: {cumulative_income_last:g} points.")
    return lines


def build_p_transition_turn(cfg: GameConfig = DEFAULT_GAME, *, n_rounds: int = 10,
                            contribution_vector: Optional[list[int]] = None,
                            retained_income_last: Optional[float] = None,
                            project_income_last: Optional[float] = None,
                            period_income_last: Optional[float] = None,
                            cumulative_income_last: Optional[float] = None) -> str:
    """The ONE user turn at the N->P boundary (build-spec Section 3.3): the verbatim
    carryover announcement, the punishment rules, the punishment worked example, and
    the P round-1 contribution request -- all in one turn, since the same thread
    continues (no new system block; block2 persona stays the same).

    `contribution_vector` / `retained_income_last` / `project_income_last` /
    `period_income_last` / `cumulative_income_last` -- H-B2 fix (2026-07-16,
    faithfulness-panel pass 2): period `n_rounds`'s own N-condition result
    screen (SOM p.13), rendered FIRST (before the transition announcement),
    matching real subjects seeing period 10's result/info screens before being
    told the second experiment follows (SOM p.19 steps 6->7). None on any of
    these (e.g. an older call site) simply omits that line -- never a
    fabricated placeholder, same discipline as `build_contribute_turn`'s H2 fix.
    """
    cost, impact, cap = cfg.deduct_cost, cfg.deduct_impact, cfg.max_deduct_per_target
    E = cfg.endowment
    result_lines = _n_result_screen_lines(
        contribution_vector, retained_income_last, project_income_last,
        period_income_last, cumulative_income_last)
    result_block = ("\n".join(result_lines) + "\n\n") if result_lines else ""
    return (
        result_block +
        "This experiment is now finished. Another experiment follows that will last "
        f"{n_rounds} periods as well. The second experiment differs from the previous "
        "experiment. Now there is a second stage added.\n"
        "\n"
        "After the contributions are shown, there is a second stage. You see how many "
        "tokens each of the other group members contributed. You may decrease the "
        "income of any other member by assigning deduction points, or leave it "
        "unchanged; the others may also decrease your income. You can assign from 0 to "
        f"{cap} deduction points to each other member. Every deduction point you assign "
        f"costs you {cost} point and reduces that member's income by {impact} points.\n"
        "\n"
        # H-S3 fix (2026-07-16, faithfulness-panel pass 2): SOM p.16's boxed formula
        # floors ONLY (first-stage income minus the impact x received-points
        # reduction); the cost of the points you assigned is subtracted AFTER that
        # floor, so your period income can still go negative from your own
        # assigned costs (the lump-sum exists to cover exactly that). The prior
        # wording folded the assigned-cost INSIDE the floored quantity -- wrong
        # order versus both the SOM box and the engine's own clamp
        # (games/herrmann.py's `max(0.0, retained + project - income_reduction) -
        # costs_assigned`).
        "Your income for the period is calculated in two steps. First: your "
        f"first-stage income minus {impact} x (total deduction points you received "
        "from others) -- if that is negative, it is set to 0. Second: from that "
        "amount, subtract the cost of the deduction points you assigned (this second "
        "step is not floored -- your period income can still be reduced by your own "
        "assigned costs). You start the second experiment with a lump-sum of 25 "
        "points to cover any losses; you can always avoid losses through your own "
        "decisions.\n"
        "\n"
        f"For example, if you receive a total of 4 deduction points from others, your "
        f"income is reduced by {impact} x 4 = {impact * 4} points.\n"
        "\n"
        "Deductions are anonymous: you are told only the total deduction points you "
        "received, never who assigned them.\n"
        "\n"
        # H4 fix (2026-07-16, faithfulness-panel): SOM p.19, step 8 ("subjects read
        # the new instructions...") states verbatim: "This two-stage experiment will
        # be repeated 10 times with the same people in the group." -- the carryover
        # of the SAME fixed group from the first experiment into the second is a
        # material fact (it is what makes within-group reciprocity/punishment
        # meaningful), not implicit; restored here.
        f"This two-stage experiment will be repeated {n_rounds} times with the same "
        "people in the group.\n"
        "\n"
        f"Round 1 of {n_rounds} (second experiment).\n"
        f"Decide how many of your {E} points (a number between 0 and {E}) to contribute "
        "to the project this round.\n"
        "Respond with the JSON object only."
    )


def build_contribute_turn(round_number: int, n_rounds: int, *,
                          is_p: bool = False,
                          contribution_vector: Optional[list[int]] = None,
                          received_last: Optional[int] = None,
                          retained_income_last: Optional[float] = None,
                          project_income_last: Optional[float] = None,
                          period_income_last: Optional[float] = None,
                          cumulative_income_last: Optional[float] = None,
                          costs_assigned_last: Optional[float] = None,
                          cfg: GameConfig = DEFAULT_GAME) -> str:
    """The per-round contribute-stage user turn (build-spec Section 3.2).

    `contribution_vector` -- the unlabeled, re-shuffled 4-way vector from LAST
    period (None on round 1, where nothing prior exists). Deliberately carries NO
    "(yours was {own})" parenthetical (build-spec OQ-3 default: trust the thread --
    the persona reads its own number from its own prior assistant turn) -- an
    ACCEPTED, DISCLOSED deviation (DEV-6), left as-is.

    `received_last` -- the RAW deduction-point total received last period (P only,
    round > 1); rendered as the TRUE 3x income hit, matching V11/V15 of the
    post-build V-checklist.

    H2 fix (2026-07-16, faithfulness-panel, Khang: "follow the paper"): SOM p.13
    ("Result screen", N) and p.16-17 ("Income screen at the end of the second
    stage", P) show a per-period financial result screen with a CUMULATIVE
    running total every period, not just the raw contribution vector -- the
    harness previously fed only `contribution_vector` (+ a gated `received_last`
    line). The five new fields below are the CALLER-computed (games/herrmann.py)
    values for last period's result screen, using the SOM's own field labels;
    each is None on round 1 (nothing prior) or when the caller doesn't have the
    number (e.g. an older call site), in which case that line is simply omitted --
    never a fabricated placeholder. This is orthogonal to DEV-6 above: none of
    these lines restate the raw "your contribution was X" value directly (only
    derived income figures), so DEV-6's own no-echo discipline is unaffected.
    """
    E = cfg.endowment
    label = " (second experiment)" if is_p else ""
    lines = [f"Round {round_number} of {n_rounds}{label}."]
    if contribution_vector is not None:
        vals = ", ".join(str(v) for v in contribution_vector)
        lines.append(
            "Last period the four contributions to the project were, in a randomly "
            f"ordered list (identities not shown): {vals} tokens."
        )
        lines.append(f"Sum of contributions: {sum(contribution_vector)} tokens.")
    # D-P-INCOME-SPLIT fix (2026-07-16, faithfulness-panel pass 4, record-
    # metadata-disclosures): the retained/project income SPLIT is an N-style
    # screen (SOM p.13 "Result screen"); the P-condition "Income screen at the
    # end of the second stage" (SOM p.16-17) shows only the COMBINED
    # first-stage figure, not the two-line split -- so gate the split lines to
    # N only. Payoff-neutral (both are derived display of the same numbers);
    # only which lines are SHOWN in the P condition changes.
    if retained_income_last is not None and not is_p:
        lines.append(f"Income from retained tokens: {retained_income_last:g} points.")
    if project_income_last is not None and not is_p:
        lines.append(f"Income from the project: {project_income_last:g} points.")
    if is_p:
        # P fix (2026-07-16, H2): SOM p.16-17's "Income screen at the end of the
        # second stage" names "Your income at the first stage" explicitly -- the
        # same number as `period_income_last` would be for the N condition,
        # rendered under the P-specific label so the two stages of the P
        # period income calculation are legible in order.
        if retained_income_last is not None and project_income_last is not None:
            lines.append(f"Your income at the first stage: {retained_income_last + project_income_last:g} points.")
        if costs_assigned_last is not None:
            lines.append(f"Your costs of assigning deduction points: {costs_assigned_last:g} points.")
        if received_last is not None:
            lines.append(f"Amount of received deduction-points: {received_last} (you are not told by whom).")
            lines.append(
                f"Income reduction through deduction points: {received_last * cfg.deduct_impact} points."
            )
    if period_income_last is not None:
        label_txt = "Your income in this period" if is_p else "Your total income in this period"
        lines.append(f"{label_txt}: {period_income_last:g} points.")
    if cumulative_income_last is not None:
        lines.append(f"Your total income including this period: {cumulative_income_last:g} points.")
    lines.append(
        f"Decide how many of your {E} points (a number between 0 and {E}) to "
        "contribute to the project this round."
    )
    lines.append("Respond with the JSON object only.")
    return "\n".join(lines)


def build_deduct_turn(others_labeled: list[tuple[str, int]], *,
                      cfg: GameConfig = DEFAULT_GAME) -> str:
    """The deduct-stage user turn (build-spec Section 3.2). `others_labeled` is
    this round's FRESH re-randomised (label, contribution) pairs for the OTHER
    three members -- never the persona's own contribution (memory).

    H-B1 fix (2026-07-16, faithfulness-panel pass 2): the ONLY output schema
    ever declared to the persona was the CONTRIBUTE shape, rendered once in
    `build_n_system_block`'s cached system block -- before P (and the deduct
    stage) exists. Neither this turn nor `build_p_transition_turn` ever stated
    the `{"action": {"deduct": {"<label>": <int>}}}` shape, so at temp=0 the
    model reuses the contribute schema at the deduct stage and
    `probe/parse.py`'s SCHEMA_ERROR path (games/herrmann.py's zero-punishment
    conversion) silently nulls the antisocial-punishment DV. Declare the
    deduct schema HERE, every deduct turn, keyed by THIS round's fresh labels
    (`others_labeled`) -- the labels are re-randomised every period
    (`round_label_permutation`), so the schema can't be pre-declared once in
    the system block the way CONTRIBUTE's fixed shape can.
    """
    cap = cfg.max_deduct_per_target
    listed = "; ".join(f"{label} contributed {c}" for label, c in others_labeled)
    labels = [label for label, _ in others_labeled]
    schema_fields = ", ".join(f'"{lab}": <integer 0..{cap}>' for lab in labels)
    return (
        f"The other members' contributions this period were {listed} (identities "
        "not shown, order randomised).\n"
        f"Decide how many deduction points (0 to {cap}) to assign to each other "
        "member (0 is allowed for any).\n"
        "\n"
        "OUTPUT FORMAT\n"
        "Respond with ONE JSON object and nothing else -- no prose before or after, no "
        "code fences. Use exactly these keys, in this order:\n"
        "  \"reasoning\": a brief string explaining your choice.\n"
        f"  \"action\":    {{\"deduct\": {{{schema_fields}}}}}\n"
        "Use integers only. Decide as the person described above would."
    )
