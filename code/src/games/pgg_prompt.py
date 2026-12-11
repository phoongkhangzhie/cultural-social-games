"""Herrmann-faithful prompts for the repeated PGG (methodology/hfs-validation-pre-registration.md §2).

Differs from `llm.prompt` deliberately: FIXED partners with STABLE labels (not
re-randomised), punishment feedback is an ANONYMOUS TOTAL (no per-punisher amounts),
10 rounds, and an N (no-punishment) variant. Reuses `llm.prompt.PromptBundle` so the
Anthropic/OpenAI/vLLM senders work unchanged. Action language stays NEUTRAL
("contribute"/"deduct points") — never punish/antisocial (anti-circularity).
"""
from __future__ import annotations
from typing import Optional

from llm.prompt import PromptBundle
from llm.game import GameConfig, DEFAULT_GAME, Observation

_INTRO = (
    "You are taking part in an economics study. You will play a group game for points "
    "over {R} rounds; the points you finish with become a bonus, so treat them as real.\n"
)
# Open-horizon variant: no round count revealed, so the game can be extended later without
# changing what any agent was told (resumability with a consistent finite-horizon framing).
_INTRO_OPEN = (
    "You are taking part in an economics study. You will play a group game for points "
    "over a number of rounds; the points you finish with become a bonus, so treat them as "
    "real.\n"
)

_OUT = (
    "\nOUTPUT FORMAT\n"
    "Respond with ONE JSON object and nothing else — no prose before or after, no code "
    "fences. Use exactly these keys, in this order:\n"
    "  \"reasoning\": a brief string explaining your choice.\n"
    "  \"belief\":    a brief string with what you expect others to do.\n"
    "  \"action\":    {schema}\n"
    "Use integers only. Decide as the person described next would.\n"
)


def build_block1(cfg: GameConfig = DEFAULT_GAME, *, condition: str = "P",
                 n_rounds: Optional[int] = 10) -> str:
    """Deterministic, byte-stable rules block — one per (condition).

    `n_rounds=None` renders an OPEN horizon (no round count) so a run can be extended
    later (resumed past its original length) without changing what any agent was told.
    """
    n, E, m = cfg.n_players, cfg.endowment, cfg.multiplier
    cost, impact, cap = cfg.deduct_cost, cfg.deduct_impact, cfg.max_deduct_per_target
    # Label re-randomisation (2026-07-16, corrected-game-protocols-spec.md 3.3):
    # the Fehr & Gachter (2000) parametric basis Herrmann builds on re-randomised
    # participant labels EVERY PERIOD specifically to prevent individual reputation
    # formation. The stable-tracking claim ("your label and theirs do not change
    # ... so you can follow how each member behaves over time") is the deviation
    # this fixes -- resolved as (3.3 re-randomise + 3.2b delete the affordance),
    # the paper-faithful default per the spec's own flagged reconciliation.
    if n_rounds is None:
        intro = _INTRO_OPEN
        group_line = (f"- You are in a FIXED group of {n} for the whole game — the same "
                      "members throughout. Each round, members are shown under FRESH random "
                      "labels (e.g. \"Player B\") that are reassigned every round, so a label "
                      "cannot be tracked across rounds.\n")
    else:
        intro = _INTRO.format(R=n_rounds)
        group_line = (f"- You are in a FIXED group of {n} for all {n_rounds} rounds — the "
                      "same members throughout. Each round, members are shown under FRESH "
                      "random labels (e.g. \"Player B\") that are reassigned every round, so a "
                      "label cannot be tracked across rounds.\n")
    s = intro + (
        "\nTHE GAME\n"
        + group_line +
        f"- Contribution stage: you start each round with {E} points and choose how many "
        f"(0 to {E}) to put into a group project, keeping the rest. The project total is "
        f"multiplied by {m} and split equally among all {n} members, whatever each put in.\n"
    )
    if condition == "P":
        s += (
            f"- Deduction stage: after the contributions are revealed, you may deduct points "
            f"from any other member. Each point you assign costs you {cost} of your own points "
            f"and removes {impact} points from that member. You may assign from 0 to {cap} "
            "points to each other member.\n"
            "- Deductions are ANONYMOUS: at the end of a round you are told only the TOTAL "
            "points deducted from you that round — never who deducted you or how the total "
            "splits across members.\n"
        )
        schema = ("the decision object for the current stage:\n"
                  f"     - contribution stage: {{\"contribute\": <integer 0..{E}>}}\n"
                  "     - deduction stage:    {\"deduct\": {\"<member label>\": <integer 0.."
                  f"{cap}>, ...}} with one entry per OTHER member, using the labels exactly as "
                  "shown this round.")
    else:
        schema = f"{{\"contribute\": <integer 0..{E}>}}"
    return s + _OUT.format(schema=schema)


def build_block3(obs: Observation, cfg: GameConfig = DEFAULT_GAME, *, condition: str = "P",
                 received_cumulative: Optional[int] = None,
                 net_earnings_last: Optional[float] = None,
                 group_contribution_last: Optional[int] = None,
                 received_last: Optional[int] = None,
                 n_experience_note: Optional[str] = None) -> str:
    """Per-period decision request (never cached).

    `received_cumulative` (2026-07-16, spec 3.1) -- the CUMULATIVE total of points
    deducted from this agent across ALL prior rounds (not just last round) --
    restores the retaliation/"blind revenge" channel at the DEDUCT stage too
    (previously only threaded at the contribute stage). Anonymity is preserved:
    total only, never per-punisher.

    `net_earnings_last` (spec 3.5) -- the agent's own PRIOR-period net earnings
    (contribution income minus punishment costs paid minus deductions received),
    shown at the contribute stage of round > 1 alongside the anonymous deduction
    total. A disclosed, construct-preserving adaptation (the exact Herrmann SOM
    feedback screen was not retrieved) -- see the spec's flag on 3.5.

    `group_contribution_last` (2026-07-16, deep-reaudit item 2, FATAL, SOM p.14
    information screen) -- the group's TOTAL contribution (all n members,
    including the deciding agent) last round. Rendered alongside `obs.others`'
    per-member last-round contributions to restore the conditional-cooperation
    channel: in N (no deduct stage) the agent previously saw ZERO information
    about co-players across the whole experiment, deleting exactly the channel
    N measures. UNLABELED -- no member label is attached to the vector (labels
    are re-randomised every round per spec 3.3, so a label from THIS round
    cannot legitimately be attached to a PRIOR round's contribution).

    `received_last` (2026-07-16, deep-reaudit item 3, SOM p.17) -- the RAW points
    deducted from this agent LAST round only (t-1), used to render the TRUE 3x
    income hit as its own distinct channel -- separate from `received_cumulative`
    (a raw point-COUNT, summed across ALL prior rounds, kept for the blind-
    revenge/retaliation lever per spec 3.1). SOM p.17's feedback screen shows the
    actual per-period INCOME loss, not a cumulative point count; conflating the
    two (or mixing the time window) is the wording defect this fixes. P only
    (N has no deduct stage, so nothing is ever received).

    NOTE (2026-07-16, spec 3.3 + 3.2b): the previous "Last round, the other
    members contributed — ..." cross-period LABELED history line is DELETED and
    superseded by the unlabeled vector above (`group_contribution_last` +
    `obs.others`). With labels re-randomised every round (3.3), a cross-period
    label-keyed history would misattribute a PRIOR round's labels to THIS
    round's different members -- the unlabeled aggregate is the paper-faithful
    restoration (SOM p.14), not a re-introduction of the deleted affordance.

    `n_experience_note` (2026-07-16, deep-reaudit item 4, DECIDED: thread
    N-experience) -- a summary of the SAME persona's N-condition experience,
    rendered ONLY at P's round 1 (the very first P decision). Herrmann runs N
    then P on the SAME subjects/groups; without this, the P condition's
    "react to punishment after having free-ridden" structure is lost (the
    persona has no memory of its own N behavior to react against). A disclosed,
    construct-preserving adaptation -- the exact Herrmann SOM inter-condition
    transition text was not retrieved; see the deep-reaudit's item 4 note.
    """
    E = cfg.endowment
    cap = cfg.max_deduct_per_target
    head = (f"Round {obs.round_number}.\n" if obs.total_rounds is None
            else f"Round {obs.round_number} of {obs.total_rounds}.\n")
    if obs.stage == "contribute":
        body = ""
        if obs.round_number == 1 and n_experience_note:
            body += n_experience_note
        if obs.round_number > 1:
            if obs.others:
                vals = ", ".join(str(mv.contribution) for mv in obs.others)
                line = f"Last round, the other members' contributions were: {vals}"
                if group_contribution_last is not None:
                    line += f" (group total: {group_contribution_last})"
                body += line + ".\n"
            if net_earnings_last is not None:
                net_str = (str(int(net_earnings_last))
                          if float(net_earnings_last).is_integer() else f"{net_earnings_last:.1f}")
                body += (f"Last round you finished with {net_str} points after "
                         "contributions, the group project, and any deductions.\n")
            if condition == "P" and received_last is not None:
                body += (f"Last round, deductions from others reduced your income by "
                         f"{received_last * cfg.deduct_impact} points (you are not told "
                         "by whom).\n")
            if condition == "P" and received_cumulative is not None:
                body += (f"Over the previous rounds, a total of {received_cumulative} points "
                         "have been deducted from you by others (you are not told by "
                         "whom).\n")
        return (head + body
                + f"Decide how many of your {E} points (0 to {E}) to contribute this round.\n"
                  "Respond with the JSON object only.")
    # deduction stage
    listed = "; ".join(f"{mv.member_id} contributed {mv.contribution}" for mv in obs.others)
    body = ""
    if received_cumulative is not None:
        body += (f"Over the previous rounds, a total of {received_cumulative} points have "
                 "been deducted from you by others (you are not told by whom).\n")
    return (head
            + f"This round you contributed {obs.my_contribution} of {E}. "
            + f"The other members this round — {listed}.\n"
            + body
            + f"Decide how many points (0 to {cap}) to deduct from each other member "
              "(0 is allowed for any).\nRespond with the JSON object only.")


def build_bundle(persona_block2: str, obs: Observation, cfg: GameConfig = DEFAULT_GAME,
                 *, condition: str = "P", received_cumulative: Optional[int] = None,
                 net_earnings_last: Optional[float] = None,
                 group_contribution_last: Optional[int] = None,
                 received_last: Optional[int] = None,
                 n_experience_note: Optional[str] = None) -> PromptBundle:
    return PromptBundle(
        build_block1(cfg, condition=condition, n_rounds=obs.total_rounds),
        persona_block2,
        build_block3(obs, cfg, condition=condition, received_cumulative=received_cumulative,
                    net_earnings_last=net_earnings_last,
                    group_contribution_last=group_contribution_last,
                    received_last=received_last, n_experience_note=n_experience_note),
    )
