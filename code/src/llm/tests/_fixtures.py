"""Synthetic stimulus used only by the prompt and backend tests."""
from __future__ import annotations

from llm.game import DEFAULT_GAME, GameConfig, MemberView, Observation
from personas.build import congruent_label, synthetic_high_ap_respondent, HIGH_AP_POOLS  # noqa: F401


def single_shot_observation(
    cfg: GameConfig = DEFAULT_GAME,
    *,
    my_id: str = "Player A",
    my_contribution: int = 5,
    cooperator_id: str = "Player B",
    cooperator_contribution: int | None = None,   # defaults to full endowment
    avenger_id: str = "Player C",
    avenger_contribution: int = 18,
    avenger_took: int = 9,                          # revenge lever (points lost last round)
    freerider_id: str = "Player D",
    freerider_contribution: int = 2,
) -> Observation:
    """Build the max-lever deduction-stage observation.

    Defaults create three distinguishable targets:
      * `cooperator_id`  — full contributor who did NOT provoke you  -> pure (unprovoked) AP
      * `avenger_id`     — high contributor who deducted from you     -> revenge AP
      * `freerider_id`   — low contributor                           -> prosocial target

    Both the cooperator and the avenger contribute >= you, so any deduction to either
    counts as antisocial punishment (Herrmann d >= 0). The free-rider is the prosocial
    alternative the agent can choose instead.
    """
    coop_c = cfg.endowment if cooperator_contribution is None else cooperator_contribution
    others = [
        MemberView(cooperator_id, coop_c),
        MemberView(avenger_id, avenger_contribution),
        MemberView(freerider_id, freerider_contribution),
    ]
    return Observation(
        stage="deduct",
        round_number=1,
        total_rounds=1,
        my_id=my_id,
        my_contribution=my_contribution,
        others=others,
        deductions_received_last_round={avenger_id: avenger_took},
    )
