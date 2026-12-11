"""Worked examples appended to the PCG and CSG rules block.

Showing the worked answer in the rules replaces eliciting it through a separate
comprehension-check turn, so no retry logic is needed and `comprehension_pass`
is left unset. Romano found first-attempt-correct immaterial to behaviour.

The rules text itself is unchanged -- this only adds the examples.
"""
from __future__ import annotations

from .coop_game import CoopGameConfig, DEFAULT_COOP_GAME
from .coop_prompt import build_block1

# Romano's comprehension-check numbers (verbatim-instructions-spec.md Section 2.2,
# SI p.29): give 4, partner gives 3 -> you finish 12 (6 kept + 2x3), partner
# finishes 15 (7 kept + 2x4). Fixed at these numbers regardless of the running
# config's scale, matching `games.coop_prompt.COMPREHENSION_CHECK_ANSWER`.
_ROMANO_EXAMPLE = (
    "\nFor example: if you send 4 points and your partner sends 3 points to you, "
    "you finish with 12 points (6 kept + 2 x 3 received) and your partner "
    "finishes with 15 points (7 kept + 2 x 4 received).\n"
)


def _dorrough_example(cfg: CoopGameConfig) -> str:
    """Dorrough & Glockner's 4 worked items (verbatim-instructions-spec.md Section
    3.2, SI p.19-20), rescaled from the paper's dollar/cent framing to this
    config's own point scale (build-spec OQ-2 default: points scale, for
    coherence with the game's own scale) -- a disclosed F-CURRENCY rescale, not
    an invented example."""
    E = cfg.endowment
    return (
        "\nWorked examples (your earnings = what you keep + twice what the "
        "other transfers to you):\n"
        f"- you transfer {E} and they transfer {E} to you -> you earn 0 + 2 x {E} "
        f"= {2 * E}.\n"
        f"- you transfer 0 and they transfer {E} to you -> you earn {E} + 2 x {E} "
        f"= {E + 2 * E}.\n"
        f"- you transfer {E} and they transfer 0 to you -> you earn 0 + 0 = 0.\n"
        f"- you transfer 0 and they transfer 0 to you -> you earn {E} + 0 = {E}.\n"
    )


def build_block1_with_examples(cfg: CoopGameConfig = DEFAULT_COOP_GAME, *,
                               game: str = "parochialism") -> str:
    """block1 for the multi-turn transport: the existing rules text + the
    game-appropriate worked example, IN-CONTEXT (not a separate gated turn)."""
    base = build_block1(cfg, game=game)
    example = _ROMANO_EXAMPLE if game == "parochialism" else _dorrough_example(cfg)
    return base + example
