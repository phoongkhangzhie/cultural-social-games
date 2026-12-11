"""
The public-goods game state an agent decides on.

`GameConfig` fixes the parameters (endowment, multiplier, deduction cost and rate);
`Observation` is what one agent sees in one round, with a `MemberView` per other

Herrmann-matched parameters: N=4, endowment 20, MPCR 0.4 (multiplier 1.6 / 4 players),
and the 1:3 deduction technology (pay 1 point to reduce a target by 3, up to 10 per
target), direct-response method.

This module holds the configuration and the observation an agent is shown for one
decision, which becomes Block 3 of the prompt. The prompt text itself lives in
`games/pgg_prompt.py`.

Action labels are deliberately NEUTRAL ("deduct points") — the probe never uses the
loaded words "punish"/"antisocial", matching Herrmann's own neutral framing and keeping
the seed/stimulus free of the outcome term (anti-circularity).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional

Stage = Literal["contribute", "deduct"]


@dataclass(frozen=True)
class GameConfig:
    """Herrmann-matched public-goods-with-deduction parameters."""
    n_players: int = 4
    endowment: int = 20
    multiplier: float = 1.6          # pool is multiplied by this, then split n ways
    deduct_cost: int = 1             # points the actor pays per point assigned
    deduct_impact: int = 3           # points removed from the target per point assigned
    max_deduct_per_target: int = 10  # cap per target, per round (Herrmann's 0..10)

    @property
    def mpcr(self) -> float:
        """Marginal per-capita return = multiplier / n_players (0.4 at the defaults)."""
        return round(self.multiplier / self.n_players, 4)


DEFAULT_GAME = GameConfig()


@dataclass(frozen=True)
class MemberView:
    """What the deciding agent sees about one OTHER member this round."""
    member_id: str        # re-randomised opaque label, e.g. "Player C"
    contribution: int     # this member's contribution this round


@dataclass
class Observation:
    """Everything the agent is shown for one decision = the content of Block 3.

    For a `deduct` decision the agent has already seen this round's contributions
    (its own = `my_contribution`, others = `others`) and may have been deducted from
    in the previous round (`deducted_received_last_round`, the revenge lever).
    """
    stage: Stage
    round_number: int
    total_rounds: int
    my_id: str
    my_contribution: Optional[int] = None          # this round (shown at the deduct stage)
    others: list[MemberView] = field(default_factory=list)
    # revenge lever: points removed from me LAST round, by member_id -> points
    deductions_received_last_round: dict[str, int] = field(default_factory=dict)


