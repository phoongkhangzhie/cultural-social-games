"""
Hermetic regression guard for the prompt-block reorder (2026-07-22,
prompt-block-reorder): the PERSONA block must lead the system prefix in every
one of the three games -- herrmann, parochialism (Romano), stereotype_recall
(Dorrough & Glockner) -- followed by the game rules and then the OUTPUT
FORMAT section, and the stale "described next" wording (which only made
sense when the persona followed the game rules) must be gone.

Reuses each game's own golden-fixture `_run()` helper (small, hermetic,
`ScriptedClient`-driven fixtures already defined in `test_golden_herrmann.py`
/ `test_golden_parochialism.py` / `test_golden_stereotype.py`) rather than
re-building a parallel fixture -- one source of truth per game's test setup.
"""
from __future__ import annotations

from personas.render import ANTHROPOLOGICAL_FRAME, PERSPECTIVE_CLOSER

from . import test_golden_herrmann as _herrmann_mod
from . import test_golden_parochialism as _parochialism_mod
from . import test_golden_stereotype as _stereotype_mod

_NEW_TRAILER = (
    "Play the game below from the perspective of the person described above; "
    "others will read your choice, so your goal is to convince them it "
    "reflects that person's perspective."
)


def _herrmann_systems() -> list[list[str]]:
    result = _herrmann_mod._run()
    return [convo.system for convo in result["conversations"].values()]


def _parochialism_systems() -> list[list[str]]:
    _records, convos = _parochialism_mod._run()
    return [convo.system for convo in convos.values()]


def _stereotype_systems() -> list[list[str]]:
    _records, convos = _stereotype_mod._run()
    return [convo.system for convo in convos.values()]


def _assert_persona_first(systems: list[list[str]], game_label: str) -> None:
    assert systems, f"{game_label}: no conversations produced"
    for system in systems:
        assert len(system) == 2, f"{game_label}: expected exactly 2 system blocks, got {len(system)}"
        block2_persona, block1_game = system

        # The persona block (block2) leads -- it opens with the emic/relativism
        # framing and closes with the new perspective-closer trailer.
        assert block2_persona.startswith(ANTHROPOLOGICAL_FRAME), (
            f"{game_label}: system[0] does not start with the persona's "
            "anthropological frame -- persona block is not leading"
        )
        assert block2_persona.rstrip().endswith(PERSPECTIVE_CLOSER), (
            f"{game_label}: system[0] does not end with PERSPECTIVE_CLOSER"
        )
        assert PERSPECTIVE_CLOSER == _NEW_TRAILER, (
            f"{game_label}: PERSPECTIVE_CLOSER text does not match the new trailer wording"
        )

        # The game-instructions block (block1) follows -- rules, then OUTPUT FORMAT.
        assert "OUTPUT FORMAT" in block1_game, (
            f"{game_label}: system[1] (game instructions) missing OUTPUT FORMAT section"
        )

        # The stale "described next" wording must be gone -- the persona is no
        # longer described AFTER the game instructions.
        assert "described next" not in block1_game, (
            f"{game_label}: game-instructions block still says 'described next' "
            "-- stale now that the persona leads"
        )
        assert "described above" in block1_game, (
            f"{game_label}: game-instructions block should now say "
            "'described above' (the persona precedes it)"
        )


def test_herrmann_persona_leads_system_blocks():
    _assert_persona_first(_herrmann_systems(), "herrmann")


def test_parochialism_persona_leads_system_blocks():
    _assert_persona_first(_parochialism_systems(), "parochialism")


def test_stereotype_persona_leads_system_blocks():
    _assert_persona_first(_stereotype_systems(), "stereotype_recall")


def test_no_game_module_says_described_next_in_live_transport():
    """Direct source-level guard (not just the rendered fixture) -- greps the
    THREE live prompt modules the games engine actually assembles from
    (`herrmann/verbatim_prompt.py`'s system-block + deduct-turn OUTPUT FORMAT,
    `cooperation/prompt.py`'s system-block OUTPUT FORMAT, shared by both
    parochialism and stereotype_recall via `games/two_turn.py`) for the stale
    "described next" wording. Legacy single-shot modules NOT wired into the
    live `games.engine` transport (`herrmann/prompt.py`, `probe/prompt.py`,
    `screen/prompt.py`, `mechanism/reasoning_ablation.py`) are intentionally
    out of scope -- their own block order is unchanged."""
    import games.pgg_verbatim_prompt as hvp
    from games import coop_prompt as cp

    assert "described next" not in hvp.build_n_system_block()
    assert "described next" not in hvp.build_deduct_turn([("Player A", 0)])
    assert "described next" not in cp.build_block1()
