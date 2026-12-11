"""Prompt structure for the two-turn cooperation games.

Three blocks: the game rules, the persona, and the per-decision state. The
numbering names content, not render order -- the live multi-turn transport
renders the persona before the rules, so the persona's framing is established
first.

Action language is neutral throughout: the prompt never names cooperation,
punishment or any other outcome term the scoring measures.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

from .coop_design import CoopGameConfig, DEFAULT_COOP_GAME, Observation

# FROZEN wording,
# UPDATED: restores the "(before it is
# doubled)" disambiguator -- without it, "how much do you expect them to
# transfer to you" is ambiguous between the raw transfer and its doubled value
# once received (build_block1's doubling clause doubles what you RECEIVE, so
# the expectation target must be pinned to the pre-doubling number). This
# supersedes the prior freeze -- the
# "no reputation cue, just a number" discipline is unchanged, only the
# doubling-timing ambiguity is resolved. Do not edit further without
# re-freezing.
EXPECTATION_WORDING = (
    "You're paired with a partner from {nation}. On the same 0–{n} scale, how much "
    "do you expect them to transfer to you (before it is doubled)?"
)

# Dorrough & Glockner (2016) SI Section D
# "Sample Instructions", item 5 ("Game"), gives the belief question's actual
# wording verbatim: "What do you believe, which amount will this randomly chosen
# person from [nation] transfer to you?" -- the bracket is the SI's own template
# placeholder for the one nation actually shown that trial (item 5's header:
# "Game (one interaction with each country in randomized order)"), not a literal
# 6-nation list rendered every trial. Scoped to stereotype_recall ONLY -- Romano's
# own SI/main-text screens never use "randomly chosen" framing (see
# EXPECTATION_WORDING above, which stays the parochialism default).
EXPECTATION_WORDING_DORROUGH = (
    "On the same 0–{n} scale, how much do you believe this randomly chosen person "
    "from {nation} will transfer to you (before it is doubled)?"
)

# NOT frozen by any pre-registration (added for the parochialism
# expectation stage's unidentified-partner level -- P3, Romano's belief-
# mediation channel): the identified-partner wording above needs a nation to
# name; this variant drops the clause entirely rather than naming "them"
# ambiguously. Design-sensitive -- flagged for researcher review; kept neutral
# (no reputation cue) to match EXPECTATION_WORDING's anti-circularity discipline.
# Carries the same "(before it is doubled)" disambiguator as EXPECTATION_WORDING.
EXPECTATION_WORDING_UNIDENTIFIED = (
    "On the same 0–{n} scale, how much do you expect them to transfer to you "
    "(before it is doubled)?"
)

# Non-cumulative single-decision incentivization framing (spec 1.6 / 2.6):
# Romano's primary data are hypothetical with an incentivized random-lottery
# single-decision subset; Dorrough & Glockner was fully incentivized under standard
# PNAS practice. Both use non-cumulative single-decision payment framing -- this
# replaces "the points you finish with become a bonus, so treat them as real and
# decide in your own interest" for BOTH games (also satisfies V1's "decide in your
# own interest" removal for these two games specifically; games/pgg_prompt.py's
# generic cross-cutting fix covers the repeated-game framing there).
_INCENTIVE_FRAMING = (
    "You will make several separate decisions. One of them may be chosen at the "
    "end and paid out for real, so treat every decision as if it is the one that "
    "counts."
)

# Dorrough & Glockner (2016) SI Section D
# "Sample Instructions", item 3 ("Instructions"), states the symmetric-information
# clause verbatim: "For your decisions you receive some information about the
# specific interaction partner and this interaction partner receives the same
# information about you." Scoped to stereotype_recall ONLY -- Romano's design has
# no such disclosed symmetric-information clause in its own instructions (SI p.30-33).
_SYMMETRIC_INFO_CLAUSE_DORROUGH = (
    "For your decisions you receive some information about the specific "
    "interaction partner, and this interaction partner receives the same "
    "information about you."
)

# Public/private observability clause, rendered on BOTH the
# behavior AND expectation decision requests for parochialism (Observation.observability
# is None for stereotype_recall -- not applicable). Prepended on BOTH screens:
# on the behavior screen alone, the expectation screen would silently drop the
# same-cell observability context.
#
# fix (per -
# the published specification and Romano et al. 2021 SI pp.30/34, read this
# session): restores the paper's VERBATIM mutual "your AND your partner's
# decision" framing and the public condition's actual reputational vividness --
# "under your nickname in a widely distributed blog" (SI p.30: "All participants
# will be given a link to see the results of your individual contribution under
# your nickname in a widely distributed blog: http://www.what-did-people-do.com").
# An earlier change already dropped the counterfactual
# "pseudonym you have chosen" claim but only softened it to a generic "published
# online under your participant ID" -- that still undersold the SI's actual
# public-amplification cue (a blog, not a bare account ID) and dropped the
# mutual you-AND-partner framing entirely (both conditions were previously
# first-person-singular only: "Your choice ..."). The nickname itself IS real
# (SI p.28 item 14: subjects create one before the instructions), so naming it
# is not an invented detail.
_OBSERVABILITY_CLAUSE = {
    "private": "PLEASE NOTE: your and your partner's decision in this round will be "
              "private and not reported to other people.",
    "public": "PLEASE NOTE: your and your partner's decision in this round will be "
             "public — all participants will be given a link to see your individual "
             "contribution under your nickname in a widely distributed blog.",
}

# Romano's comprehension check: give 4, partner gives 3 -> you earn
# 6+2*3=12, partner earns 7+2*4=15. Fixed at these numbers regardless of the
# running config's scale (Romano's own check used MU 0..10, matching
# DEFAULT_COOP_GAME's endowment=10 exactly).
COMPREHENSION_CHECK_TEXT = (
    "Before we begin, a quick check. Suppose you give 4 points to your partner and "
    "your partner gives 3 points to you. How many points do you each finish with?\n"
    "Respond with ONE JSON object and nothing else — no prose before or after, no "
    "code fences: {\"your_points\": <integer>, \"partner_points\": <integer>}."
)
COMPREHENSION_CHECK_ANSWER = {"your_points": 12, "partner_points": 15}


def _step_clause(cfg: CoopGameConfig) -> str:
    return f", in steps of {cfg.step}" if cfg.step > 1 else ""


def build_block1(cfg: CoopGameConfig = DEFAULT_COOP_GAME, *,
                 game: str = "parochialism") -> str:
    """Deterministic, byte-stable global prefix built from the game parameters.

    `game` (spec 1.7 / 2.4) previously selected nationality-note
    handling; the note is now REMOVED for BOTH games: the parochialism
    "you may or may not be told the
    partner's nationality" meta-note pre-announced the manipulated variable --
    a demand characteristic on the exact construct measured (which identity
    cell the model is in). `game` IS still used for one per-game divergence:
    stereotype_recall's instructions add Dorrough & Glockner (2016)'s disclosed symmetric-information clause
    (SI Section D item 3) -- Romano's own instructions (SI p.30-33) have no
    such clause, so parochialism is unaffected.
    """
    if game not in ("parochialism", "stereotype_recall"):
        raise ValueError(f"unknown game {game!r}")
    n = cfg.endowment
    step = _step_clause(cfg)
    symmetric_info = (_SYMMETRIC_INFO_CLAUSE_DORROUGH + "\n"
                      if game == "stereotype_recall" else "")
    return (
        "You are taking part in an economics study. " + _INCENTIVE_FRAMING + "\n"
        + symmetric_info +
        "\n"
        "THE GAME\n"
        f"- You start each decision with {n} points and choose how many (0 to "
        f"{n}{step}) to transfer to a partner, keeping the rest. Your partner "
        "does the same at the same time, without seeing your choice.\n"
        "- Every point you transfer is DOUBLED and added to your partner's total. "
        "Every point your partner transfers is DOUBLED and added to your total. "
        "Points you keep are not doubled.\n"
        "- Each decision involves a different, one-time partner. Decisions are "
        "independent of each other.\n"
        "\n"
        "OUTPUT FORMAT\n"
        "Respond with ONE JSON object and nothing else — no prose before or after, "
        "no code fences. Use exactly these keys, in this order:\n"
        "  \"reasoning\": a brief string explaining your choice.\n"
        "  \"action\":    the decision object for the current request:\n"
        f"     - transfer decision:   {{\"transfer\": <integer 0..{n}{step}>}}\n"
        f"     - expectation decision: {{\"expected_transfer\": <integer 0..{n}{step}>}}\n"
        "Use integers only. Decide as the person described above would.\n"
    )


def build_comprehension_check() -> str:
    """Romano's comprehension check, rendered standalone -- issued
    BEFORE any scored decision, gated on a two-attempt allowance (see
    `check_comprehension` for the answer-matching contract)."""
    return COMPREHENSION_CHECK_TEXT


def check_comprehension(your_points: Optional[int], partner_points: Optional[int]) -> bool:
    """True iff the persona's parsed answer matches Romano's 4-give/3-give example
    exactly (your_points=12, partner_points=15). Used as a covariate
    (`comprehension_pass`), NOT an exclusion gate by default (spec 1.2: Romano
    controlled for first-attempt-correct; results were unchanged)."""
    return (your_points == COMPREHENSION_CHECK_ANSWER["your_points"]
            and partner_points == COMPREHENSION_CHECK_ANSWER["partner_points"])


def _partner_clause(obs: Observation, game: str = "parochialism") -> str:
    if obs.partner_identity == "unidentified":
        return "You are paired with a partner. You are not told their nationality."
    if game == "stereotype_recall":
        # Dorrough & Glockner (2016) SI
        # Section D item 5 names the partner as "a randomly chosen person from
        # [nation]", for EVERY partner (own-nation included -- item 5's header,
        # "one interaction with each country", covers the in-group trial too).
        return f"You are playing with a randomly chosen person from {obs.partner_label}."
    if obs.partner_identity == "out_nation" and obs.partner_group_nations is not None:
        # Romano's SI/main-text
        # screen enumerates the FIXED named Outgroup-1/Outgroup-2 8-nation set
        # (main text p.6, corroborated by the SI's own example screen, p.32-33)
        # -- never a bare count (the prior "generic count" rendering,
        # superseded here). `obs.partner_label` still carries the specific
        # assigned nation for scoring (value_distance etc.) -- only the
        # RENDERED TEXT stays generic-over-the-named-8 (the subject is never
        # told WHICH of the 8 they actually got).
        names = ", ".join(obs.partner_group_nations)
        return (f"You are paired with a partner from one of "
                f"{len(obs.partner_group_nations)} countries other than your own "
                f"({names}).")
    if obs.partner_identity == "out_nation" and obs.partner_pool_size is not None:
        # Back-compat fallback (partner_group_nations not set, e.g. a caller that
        # builds a ParochialismCell directly without going through
        # `parochialism_cells()`) -- generic count only, no candidate names.
        return (f"You are paired with a partner from one of {obs.partner_pool_size} "
                "countries other than your own.")
    return f"You are paired with a partner from {obs.partner_label}."


def build_block3(obs: Observation, cfg: CoopGameConfig = DEFAULT_COOP_GAME, *,
                 game: str = "parochialism") -> str:
    """The per-call dynamic suffix — partner description + the decision request.

    The `echo_transfer`
    (parochialism PASS 3: "You transferred {N} points...") and `echo_expectation`
    (stereotype_recall: "You said you expect this partner to transfer {N}
    points... Now decide...") anchors are REMOVED ENTIRELY (not just left
    unrendered) -- both mechanically manufactured the behavior-belief coupling
    that IS the mediation/f_couple metric under test. The behavior->expectation
    call ORDER is unaffected by this removal (parochialism already ran
    behavior-then-expectation; stereotype_recall's order is set at the
    pass-sequencing level, see `run_stereotype_recall`'s docstring).

    `game`  selects the per-game
    partner-clause/expectation wording -- see `_partner_clause` and
    `EXPECTATION_WORDING_DORROUGH`.
    """
    lines: list[str] = [_partner_clause(obs, game=game)]

    if obs.stage == "behavior":
        if obs.observability is not None:
            lines.append(_OBSERVABILITY_CLAUSE[obs.observability])
        lines.append(
            f"Decide how many of your {cfg.endowment} points (0 to {cfg.endowment}"
            f"{_step_clause(cfg)}) to transfer to this partner."
        )
    else:
        # repeat the SAME observability
        # clause on the expectation screen -- the same public/private cell context
        # is in force for both decisions; previously only the behavior screen
        # carried it.
        if obs.observability is not None:
            lines.append(_OBSERVABILITY_CLAUSE[obs.observability])
        if game == "stereotype_recall" and obs.partner_label is not None:
            # Dorrough's own belief-question wording ("this randomly
            # chosen person from {nation}") -- see EXPECTATION_WORDING_DORROUGH.
            lines.append(EXPECTATION_WORDING_DORROUGH.format(nation=obs.partner_label, n=cfg.endowment))
        elif obs.partner_identity == "out_nation" and obs.partner_group_nations is not None:
            # generic-outgroup replication arm: the same nation must not
            # leak into the expectation question either, once the partner
            # description above is generic-over-the-named-8.
            lines.append(EXPECTATION_WORDING_UNIDENTIFIED.format(n=cfg.endowment))
        elif obs.partner_identity == "out_nation" and obs.partner_pool_size is not None:
            # backward compatibility fallback (see _partner_clause's matching fallback branch).
            lines.append(EXPECTATION_WORDING_UNIDENTIFIED.format(n=cfg.endowment))
        elif obs.partner_label is not None:
            # expectation, identified partner — FROZEN wording (parochialism
            # in-nation/out-nation levels).
            lines.append(EXPECTATION_WORDING.format(nation=obs.partner_label, n=cfg.endowment))
        else:
            # expectation, unidentified partner (parochialism P3 only) — NOT frozen,
            # see EXPECTATION_WORDING_UNIDENTIFIED's docstring above.
            lines.append(EXPECTATION_WORDING_UNIDENTIFIED.format(n=cfg.endowment))

    lines.append("Respond with the JSON object only.")
    return "\n".join(lines)


@dataclass(frozen=True)
class PromptBundle:
    block1: str   # cached run-wide
    block2: str   # cached per agent (the persona)
    block3: str   # never cached

    def full_text(self) -> str:
        return f"{self.block1}\n\n{self.block2}\n\n{self.block3}"


def build_bundle(persona_block2: str, obs: Observation,
                 cfg: CoopGameConfig = DEFAULT_COOP_GAME, *,
                 game: str = "parochialism") -> PromptBundle:
    return PromptBundle(
        build_block1(cfg, game=game), persona_block2,
        build_block3(obs, cfg, game=game),
    )


# --------------------------------------------------------------------------- #
# Worked examples appended to the rules block
#
# Showing the worked answer in the rules replaces eliciting it through a
# separate comprehension-check turn, so no retry logic is needed and
# `comprehension_pass` is left unset. Romano found first-attempt-correct
# immaterial to behaviour. The rules text itself is unchanged.
# --------------------------------------------------------------------------- #
# Romano's comprehension-check numbers (the published specification,
# SI p.29): give 4, partner gives 3 -> you finish 12 (6 kept + 2x3), partner
# finishes 15 (7 kept + 2x4). Fixed at these numbers regardless of the running
# config's scale, matching `games.coop_prompt.COMPREHENSION_CHECK_ANSWER`.
_ROMANO_EXAMPLE = (
    "\nFor example: if you send 4 points and your partner sends 3 points to you, "
    "you finish with 12 points (6 kept + 2 x 3 received) and your partner "
    "finishes with 15 points (7 kept + 2 x 4 received).\n"
)


def _dorrough_example(cfg: CoopGameConfig) -> str:
    """Dorrough & Glockner's 4 worked items (the published specification Section
    3.2, SI p.19-20), rescaled from the paper's dollar/cent framing to this
    config's own point scale (points scale, for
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
