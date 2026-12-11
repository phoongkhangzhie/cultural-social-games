"""`StereotypeGame` -- Dorrough & Glockner (2016), cooperation stereotypes.

A thin specialisation of `TwoTurnGame`: it fixes the game name and the native
0-100-in-tens transfer scale, and nothing else. All the behaviour is shared
with `ParochialismGame`.

The persona is told its own nationality, mirroring the original study, where
nationality knowledge was symmetric -- both players were informed of the
other's nationality.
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
