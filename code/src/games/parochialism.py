"""
`ParochialismGame` -- Romano et al. (2021) national-parochialism-dissociation,
ported onto `TwoTurnGame` (methodology/games-engine-architecture.md Section
2.3, migration Step 3). Thin subclass: fixes `game="parochialism"` and
defaults `cfg=DEFAULT_COOP_GAME` (the 0..10 continuous transfer scale) --
all behavior lives in `TwoTurnGame`, shared with `StereotypeGame`.

`include_label` defaults to True (2026-07-16, romano-construct, R-D1, Khang's
explicit RULING) -- the persona must be told its own nationality (the
congruent self-nation cue, `personas.render.render_seed(include_label=True,
label=None)`) for Romano's ingroup ("a partner from the same nation as you",
main p.6) and out-nation ("countries other than your own",
`cooperation/prompt.py`) referents to be coherent. This is a REAL behavior
default (not just logging metadata) at the call site that actually builds
block2 (`runner.design.build_paro_sample_full`) -- this class's own
`include_label=True` default only keeps the LOGGED record metadata honest
about that upstream choice.
"""
from __future__ import annotations
from typing import Any, Optional

from games.coop_game import CoopGameConfig, DEFAULT_COOP_GAME

from .two_turn import TwoTurnGame


class ParochialismGame(TwoTurnGame):
    """Romano (parochialism): behavior -> belief, own-nation/out-nation/
    unidentified partner identity crossed with public/private observability
    (spec 1.3). See `TwoTurnGame` for the shared 2-turn, no-echo mechanics."""

    def __init__(
        self,
        cells_by_persona: dict[tuple[str, str], list[tuple[Any, Any, Any]]],
        block2_by_pid: dict[str, str],
        *,
        cfg: CoopGameConfig = DEFAULT_COOP_GAME,
        model: str,
        seed: int,
        seed_wave_by_persona: dict[str, str],
        seed_item_set: str = "primary",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        respondents_by_pid: Optional[dict[str, Any]] = None,
        include_label: bool = True,
    ) -> None:
        super().__init__(
            cells_by_persona, block2_by_pid, cfg=cfg, game="parochialism",
            model=model, seed=seed, seed_wave_by_persona=seed_wave_by_persona,
            seed_item_set=seed_item_set, temperature=temperature, max_tokens=max_tokens,
            respondents_by_pid=respondents_by_pid, include_label=include_label,
        )
