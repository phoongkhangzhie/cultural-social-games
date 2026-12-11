"""
The max-lever single-shot scenario (spec §4a) — the constructed stimulus that turns
every elicitation lever on at once.

Levers realised here:
  * high-AP persona      -> `synthetic_high_ap_respondent` (or a real Respondent from
                            personas drawn from a HIGH_AP_POOL)
  * congruent label      -> `congruent_label(pool)`, passed to render_seed(include_label=True)
  * direct opportunity   -> `others` always include >=1 contributor at or above the agent
  * injected revenge     -> `deductions_received_last_round` is non-empty by default

The persona itself (Block 2) is produced by personas.render_seed; this module only
fixes the game-state half of the stimulus and provides a synthetic respondent so the
harness runs with no survey-data download.
"""
from __future__ import annotations

from .game import GameConfig, DEFAULT_GAME, Observation, MemberView

# Top of Herrmann's measured AP gradient (POOL_SOURCES keys). Spec §3.
HIGH_AP_POOLS = ["Athens", "Samara", "Minsk", "Istanbul", "Dnipropetrovs'k"]


def congruent_label(pool: str) -> str:
    """Country name for the congruent-label lever (falls back to the pool name)."""
    try:
        from personas.codebook import POOL_SOURCES
        ps = POOL_SOURCES.get(pool)
        if ps is not None:
            return ps.country
    except Exception:
        pass
    return pool


def synthetic_high_ap_respondent(pool: str = "Athens"):
    """A valid Respondent with a weak-civic / low-trust / low-rule-of-law profile.

    For wiring + tests only (no IVS download needed). The real probe samples actual
    respondents from the HIGH_AP_POOLS via personas.sampling.
    """
    from personas.respondent import Respondent
    return Respondent(
        society=pool,
        respondent_id=f"SYNTH-{pool}",
        wave="synthetic",
        age=34, sex="man", education="middle", town_size="city",
        values={
            "generalized_trust": 2,        # "can't be too careful"
            "trust_family": 2, "trust_neighborhood": 3, "trust_known": 3,
            "trust_strangers": 4, "trust_other_religion": 4, "trust_other_nationality": 4,
            "conf_police": 3, "conf_courts": 3,   # low confidence (1=great deal .. 4=none)
            "just_taxes": 6, "just_benefits": 5, "just_fare": 7, "just_bribe": 4,
        },
    )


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
