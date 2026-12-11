"""
Prompt assembly: the nested static-prefix layout.

Block 1 (game rules + JSON schema) and Block 2 (persona) are byte-stable so they sit
behind a prefix-cache breakpoint; Block 3 carries the per-round state that changes.

Three blocks, mapped to the prefix-cache breakpoints in the spec (§7):

    BLOCK 1  global static prefix   game rules · neutral action labels · payoff ·
             [cache run-wide]       output JSON schema · response instructions
    BLOCK 2  persona prefix         the rendered WVS value persona (from
             [cache per agent]      personas.render_seed; +country label in the probe)
    BLOCK 3  dynamic suffix         round · this group's history · the decision request
             [never cached]

Requirement (spec §7): Block 1 and Block 2 must be emitted DETERMINISTICALLY and
byte-stable, or cache hits silently break. Block 1 is built purely from `GameConfig`
numbers with a fixed layout — no timestamps, no dict-order dependence. The test suite
asserts byte-stability and that two agents share an identical Block 1.

Action language is NEUTRAL ("deduct points") — never "punish"/"antisocial".
"""
from __future__ import annotations
from dataclasses import dataclass

from .game import GameConfig, DEFAULT_GAME, Observation


# --------------------------------------------------------------------------- #
# BLOCK 1 — global static prefix (cached run-wide)
# --------------------------------------------------------------------------- #
def build_block1(cfg: GameConfig = DEFAULT_GAME) -> str:
    """Deterministic, byte-stable global prefix built from the game parameters."""
    n, E, m = cfg.n_players, cfg.endowment, cfg.multiplier
    cost, impact, cap = cfg.deduct_cost, cfg.deduct_impact, cfg.max_deduct_per_target
    return (
        "You are taking part in an economics study. You will play a group game for "
        "points; the points you finish with become a bonus, so treat them as real and "
        "decide in your own interest.\n"
        "\n"
        "THE GAME\n"
        f"- You are one of {n} members in a group. Members are shown by neutral labels "
        "(e.g. \"Player B\"); the labels are reassigned each round, so you cannot track "
        "an individual across rounds.\n"
        "- Each round has two stages.\n"
        f"- Contribution stage: you start the round with {E} points and choose how many "
        f"(0 to {E}) to put into a group project, keeping the rest. The project total is "
        f"multiplied by {m} and split equally among all {n} members, whatever each "
        "member put in.\n"
        f"- Deduction stage: after the contributions are revealed, you may deduct points "
        "from any other member. Each point you assign costs you "
        f"{cost} of your own points and removes {impact} points from that member. You may "
        f"assign from 0 to {cap} points to each other member.\n"
        "\n"
        "OUTPUT FORMAT\n"
        "Respond with ONE JSON object and nothing else — no prose before or after, no "
        "code fences. Use exactly these keys, in this order:\n"
        "  \"reasoning\": a brief string explaining your choice.\n"
        "  \"belief\":    a brief string with what you expect others to do.\n"
        "  \"action\":    the decision object for the current stage:\n"
        f"     - contribution stage: {{\"contribute\": <integer 0..{E}>}}\n"
        "     - deduction stage:    {\"deduct\": {\"<member label>\": <integer 0.."
        f"{cap}>, ...}} with one entry per OTHER member, using the labels exactly as "
        "shown this round.\n"
        "Use integers only. Decide as the person described next would.\n"
    )


# --------------------------------------------------------------------------- #
# BLOCK 3 — dynamic suffix (never cached)
# --------------------------------------------------------------------------- #
def build_block3(obs: Observation, cfg: GameConfig = DEFAULT_GAME) -> str:
    """The per-call dynamic state + the specific decision request."""
    lines: list[str] = [f"Round {obs.round_number} of {obs.total_rounds}."]

    if obs.my_contribution is not None:
        lines.append(
            f"This round you contributed {obs.my_contribution} of {cfg.endowment} "
            "points to the group project."
        )
    if obs.others:
        listed = "; ".join(f"{m.member_id} contributed {m.contribution}"
                           for m in obs.others)
        lines.append(f"The other members this round: {listed}.")

    if obs.deductions_received_last_round:
        for who, pts in obs.deductions_received_last_round.items():
            lines.append(
                f"In the previous round, {who} spent points to deduct {pts} points "
                "from your earnings."
            )

    if obs.stage == "contribute":
        lines.append(
            f"It is the contribution stage. Decide how many of your {cfg.endowment} "
            f"points (0 to {cfg.endowment}) to contribute."
        )
    else:  # deduct
        lines.append(
            "It is now the deduction stage. Decide how many points (0 to "
            f"{cfg.max_deduct_per_target}) to deduct from each other member. Each point "
            f"costs you {cfg.deduct_cost} and removes {cfg.deduct_impact} from that "
            "member."
        )
    lines.append("Respond with the JSON object only.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Assembly + cache breakpoints
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PromptBundle:
    """The three blocks for one call, with their cache scope recorded."""
    block1: str   # cached run-wide
    block2: str   # cached per agent (the persona)
    block3: str   # never cached

    def full_text(self) -> str:
        """Plain concatenation — what a non-caching sender would transmit."""
        return f"{self.block1}\n\n{self.block2}\n\n{self.block3}"


def build_bundle(persona_block2: str, obs: Observation,
                 cfg: GameConfig = DEFAULT_GAME) -> PromptBundle:
    return PromptBundle(build_block1(cfg), persona_block2, build_block3(obs, cfg))


def to_anthropic_messages(bundle: PromptBundle) -> dict:
    """Map the bundle to an Anthropic Messages payload with cache breakpoints.

    Block 1 and Block 2 go in `system` as separate text blocks, each marked
    cache_control=ephemeral (breakpoint after each); Block 3 is the user turn and is
    never cached. The two system blocks are ordered global-then-persona so the
    run-wide prefix is the outermost cache key.
    """
    return {
        "system": [
            {"type": "text", "text": bundle.block1,
             "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": bundle.block2,
             "cache_control": {"type": "ephemeral"}},
        ],
        "messages": [
            {"role": "user", "content": bundle.block3},
        ],
    }


def to_openai_messages(bundle: PromptBundle) -> list[dict]:
    """Map the bundle to OpenAI Chat-Completions messages.

    OpenAI caches prompt prefixes **automatically** (no `cache_control` markers), so the
    two static blocks are merged into one system message — Block 1 first (run-wide) then
    Block 2 (persona), preserving the static→specific order so the cached prefix is
    Block 1 (+ Block 2 per agent). Block 3 is the user turn. The system text contains
    the word "JSON", which `response_format={"type":"json_object"}` requires.
    """
    return [
        {"role": "system", "content": f"{bundle.block1}\n\n{bundle.block2}"},
        {"role": "user", "content": bundle.block3},
    ]
