"""
`StereotypeGame` -- Dorrough & Glockner (2016) stereotype-recall-expectation-
behavior, ported onto `TwoTurnGame` (methodology/games-engine-architecture.md
Section 2.3, migration Step 3). Thin subclass: fixes
`game="stereotype_recall"` and defaults `cfg=STEREOTYPE_COOP_GAME` (the
0-100-in-steps-of-10 native scale) -- all behavior lives in `TwoTurnGame`,
shared with `ParochialismGame`.

`include_label` defaults to True (2026-07-16, faithfulness-panel pass 3, D2-
completion + universal-default scope addition, Khang's ruling) -- mirrors the
`ParochialismGame` R-D1 default. Dorrough & Glockner main p.10837 states
nationality knowledge was SYMMETRIC ("both players were informed of the other
player's nationality; knowledge was symmetric"), and the pass-1 D2 fix already
added `_SYMMETRIC_INFO_CLAUSE_DORROUGH` to the stereo prompt -- with
include_label=False that clause referenced information (the persona's own
nationality) the persona was never actually told. This is a REAL behavior
default (not just logging metadata) at the call site that actually builds
block2 (`runner.design.build_stereo_sample_full`) -- this class's own
`include_label=True` default only keeps the LOGGED record metadata honest
about that upstream choice.
"""
from __future__ import annotations
from typing import Any, Optional

from games.coop_game import CoopGameConfig, STEREOTYPE_COOP_GAME

from .two_turn import TwoTurnGame


class StereotypeGame(TwoTurnGame):
    """Dorrough & Glockner (stereotype_recall): behavior -> belief, own-nation
    partner + named other-nation partners (no observability manipulation, no
    "unidentified" cell). See `TwoTurnGame` for the shared 2-turn, no-echo
    mechanics."""

    def __init__(
        self,
        cells_by_persona: dict[tuple[str, str], list[tuple[Any, Any, Any]]],
        block2_by_pid: dict[str, str],
        *,
        cfg: CoopGameConfig = STEREOTYPE_COOP_GAME,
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
            cells_by_persona, block2_by_pid, cfg=cfg, game="stereotype_recall",
            model=model, seed=seed, seed_wave_by_persona=seed_wave_by_persona,
            seed_item_set=seed_item_set, temperature=temperature, max_tokens=max_tokens,
            respondents_by_pid=respondents_by_pid, include_label=include_label,
        )
