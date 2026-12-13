"""The repeated public-goods game Herrmann ran: its parameters, and its groups.

Fixed groups of four, ten rounds, played under both the no-punishment and the
punishment condition over the same groups, with punishment totals anonymous.
N=4, endowment 20, MPCR 0.4 (multiplier 1.6 over four players), and the 1:3
deduction technology (pay 1 point to remove 3 from a target, up to 10 per
target), direct-response method.

`GameConfig` fixes the parameters. `Observation` is what one agent sees for one
decision, with a `MemberView` per other member, and becomes Block 3 of the
prompt. The prompt text is in `games/pgg_prompt.py`; `games/herrmann.py` plays
the game.

Display labels are re-randomised every round, following the Fehr & Gachter
design Herrmann builds on, so no reputation can attach to an individual across
periods. A persona's identity across rounds is its `persona_id`; the label it
is shown is deliberately not stable.

Action labels are NEUTRAL ("deduct points"): never "punish" or "antisocial".
"""
from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass, field
from typing import Literal, Optional

from personas.render import render_seed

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
    in the previous round (`deductions_received_last_round`, the revenge lever).
    """
    stage: Stage
    round_number: int
    total_rounds: int
    my_id: str
    my_contribution: Optional[int] = None          # this round (shown at the deduct stage)
    others: list[MemberView] = field(default_factory=list)
    # revenge lever: points removed from me LAST round, by member_id -> points
    deductions_received_last_round: dict[str, int] = field(default_factory=dict)




_LABELS = ["Player A", "Player B", "Player C", "Player D"]


def round_label_permutation(seed: int, cond: str, rnd: int, gid: str, n: int) -> list[str]:
    """The n display labels shown for round `rnd` of condition `cond` in group `gid`, a
    PURE deterministic function of (seed, cond, rnd, gid) -- NOT of any mutable rng state,
    so a resumed run reproduces the exact same labels a one-shot run would have shown at
    that round (spec 3.3 label re-randomisation, resume-safe by construction)."""
    h = hashlib.sha256(f"{seed}|{cond}|{rnd}|{gid}".encode()).hexdigest()
    return random.Random(int(h[:16], 16)).sample(_LABELS[:n], n)


@dataclass
class Agent:
    idx: int
    persona_id: str
    label: str
    block2: str


@dataclass
class Group:
    city: str
    gid: str
    agents: list


NOSEED_BLOCK2 = "You are a participant in this study."   # value-free persona for the no-seed floor


def build_fixed_groups(personas, cfg: GameConfig = DEFAULT_GAME,
                       rng: Optional[random.Random] = None,
                       seed_items: Optional[set] = None,
                       seed_mode: str = "normal",
                       include_label: bool = False,
                       label: Optional[str] = None) -> list:
    """Form FIXED groups of N within each pool (label-free by default, stable labels).

    `seed_items` restricts which value items are rendered into each persona prompt
    (e.g. `personas.PRIMARY_SEED` for the uniform civic+trust headline seed — keeps
    the seed comparable across pools with different batteries, and keeps institutional-
    confidence items OUT, since they proxy the rule-of-law predictor). None = full battery;
    an EMPTY set/frozenset (`frozenset()`) renders NO value clauses at all (demographics +
    optional label only — the country-label factorial's cell 1; see
    the experiment notes). This is distinct from
    `seed_mode="none"`, which strips demographics too (the no-persona floor).

    `include_label` / `label` — the country-label factorial (cells 1 & 3). Passed straight
    through to `render_seed`, which since ALWAYS renders a nationality: these
    select WHICH one, not whether it appears. `include_label=False` (default) and
    `include_label=True, label=None` both render the respondent's own congruent country (`r.society`, which is `POOL_SOURCES[pool].country` —
    `load_ivs.py:93` — a country, not a city). `label="<other country>"` would be the
    swapped/incongruent arm (out of scope for the current factorial; deferred).

    `seed_mode` — control arms for attributing the cross-society structure to the seeds:
      * "normal"  — real respondents seeded into their own society (the headline).
      * "none"    — NO value seed (a neutral persona). Establishes the model floor: with
                    identical agents there is no per-society variation, so any AP-ordering
                    here is sampling noise — the seeded ordering is then fully seed-attributable.
      * "shuffle" — society-shuffle: each agent keeps its OWN intact real value vector, but
                    respondents are randomly redistributed across pools (a real Zurich person
                    may fill an Athens slot). Coherent humans, broken society-structure — a
                    permutation test on the society effect; the ordering should collapse to ~0.
      * "permute" — item-permutation: a fixed cyclic shift of values across the seed items,
                    applied identically to every respondent (a derangement — each item is
                    rendered with a DIFFERENT item's value, e.g. the "trust" line shows the
                    person's real "bribe" number). Preserves population covariance; crosses
                    each item's value->meaning. Tests whether the model reads item SEMANTICS
                    vs. just the value gestalt. Requires `seed_items` (the items to permute).
    """
    permute = None
    if seed_mode == "permute":
        if not seed_items:
            raise ValueError("seed_mode='permute' needs seed_items (the items to permute)")
        from dataclasses import replace as _replace
        order = sorted(seed_items)                       # deterministic; cyclic shift by 1
        def permute(r):
            orig = dict(r.values)
            vals = dict(r.values)
            for i, k in enumerate(order):
                src = order[(i + 1) % len(order)]
                vals[k] = orig.get(src)                  # item k <- the NEXT item's value
            return _replace(r, values=vals)
    rng = rng or random.Random(0)
    by_pool: dict[str, list] = {}
    if seed_mode == "shuffle":
        allp = [(pid, r) for pid, _pool, r in personas]
        rng.shuffle(allp)                          # break the respondent->society mapping
        i = 0
        for pool in dict.fromkeys(p for _, p, _ in personas):
            sz = sum(1 for _, pp, _ in personas if pp == pool)
            by_pool[pool] = allp[i:i + sz]; i += sz
    else:
        for pid, pool, r in personas:
            by_pool.setdefault(pool, []).append((pid, r))
    groups = []
    for pool, members in by_pool.items():
        members = members[:]
        n = cfg.n_players
        # oversampled pools
        # (Boston 34 unique/56 seats, Bonn 48/60 -- `personas.sampling.
        # sample_personas(oversample=True)`) can hand this function >1 (pid,
        # Respondent) pair that reference the SAME underlying Respondent OBJECT
        # (oversample=True draws WITH replacement from the eligible pool once
        # it's exhausted -- the extras are references into that same list, per
        # `sample_personas`'s own docstring). A frozenset of persona_ids can
        # NEVER catch this (the ids are deliberately distinct per oversampled
        # draw); only `id(respondent)` identifies "the same real human filling
        # >=2 seats of one group" -- impossible in Herrmann's real subject
        # pools. Ported from `games.pgg_extend_pools.build_extension_groups`'s
        # retry-on-duplicate discipline, adapted to check WITHIN this single
        # build's own groups (that function checks against OTHER, already-
        # existing runs' compositions -- a different, complementary guard).
        for attempt in range(200):
            state = rng.getstate()
            rng.shuffle(members)
            if not _has_within_group_duplicate_respondent(members, n):
                break
            # Restore + advance past the state that produced a duplicate, so
            # the next shuffle tries a genuinely different permutation.
            rng.setstate(state)
            rng.random()
        else:
            raise RuntimeError(
                f"[{pool}] could not form {len(members) // n} group(s) of {n} without "
                f"the same underlying respondent filling >=2 seats of one group, after "
                f"200 shuffle retries -- oversampling has too few DISTINCT respondents "
                f"for this many groups. This is a hard failure: do NOT proceed with "
                f"duplicate-respondent groups (impossible in Herrmann's real subject pools)."
            )
        for gi in range(len(members) // n):
            chunk = members[gi * n:(gi + 1) * n]
            def _block2(r):
                if seed_mode == "none":
                    return NOSEED_BLOCK2
                if permute is not None:
                    r = permute(r)
                return render_seed(r, granularity="verbatim", include_label=include_label,
                                   label=label, items=seed_items)
            agents = [Agent(i, pid, _LABELS[i], _block2(r))
                      for i, (pid, r) in enumerate(chunk)]
            groups.append(Group(pool, f"{pool}-g{gi}", agents))
    return groups


def _has_within_group_duplicate_respondent(members: list, n: int) -> bool:
    """True if any consecutive chunk of `n` (pid, Respondent) pairs in `members`
    shares the same UNDERLYING RESPONDENT OBJECT (`id(r)`) -- oversampled
    personas share physical Respondent objects by reference ( docstring
    above), so a `persona_id`-keyed frozenset (the pattern used elsewhere for
    cross-run duplicate GROUP compositions) can't detect this; it must key on
    object identity."""
    for gi in range(len(members) // n):
        seen: set = set()
        for _pid, r in members[gi * n:(gi + 1) * n]:
            rid = id(r)
            if rid in seen:
                return True
            seen.add(rid)
    return False
