"""
Design-cell generation: value distance + the (self-nation, partner-identity,
partner-nation) grid for both experiments.

Reuses `games.value_distance.ValueSpace`/`euclidean` (the SAME machinery the
project already uses for cross-pool value distance) rather than inventing a new
metric -- charter §6, reuse over create. The frozen metric (per the parochialism
pre-registration): Euclidean over standardised PRIMARY_SEED items, computed in the
SAME value space used for seeding.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional

from personas.codebook import PRIMARY_SEED, ITEMS
from games.value_distance import ValueSpace, euclidean
from personas.respondent import Respondent

from .coop_game import CoopGameConfig, DEFAULT_COOP_GAME, Observation, Stage

_SPACE_ITEMS = [k for k in ITEMS if k in PRIMARY_SEED]


# --------------------------------------------------------------------------- #
# Value distance
# --------------------------------------------------------------------------- #
def nation_value_space(respondents_by_nation: dict[str, list[Respondent]],
                       keys: Optional[list] = None) -> ValueSpace:
    """Fit a ValueSpace on the POOLED reference population (all included nations),
    so every nation's distance is measured in the same standardised space -- the
    same fit-then-transform discipline `games.value_distance` uses cross-pool."""
    pooled = [r for rs in respondents_by_nation.values() for r in rs]
    return ValueSpace.fit(pooled, keys=keys)


def _nation_mean_vector(space: ValueSpace, respondents: list[Respondent]) -> list[float]:
    """Per-dimension mean of the standardised vectors, available-case (ignores
    NaN dimensions per respondent rather than zero-imputing -- matches the
    project's missingness policy in personas/distance.py)."""
    vecs = [space.transform(r) for r in respondents]
    out = []
    for i in range(len(space.keys)):
        xs = [v[i] for v in vecs if not math.isnan(v[i])]
        out.append(sum(xs) / len(xs) if xs else float("nan"))
    return out


def value_distance(space: ValueSpace, respondents_by_nation: dict[str, list[Respondent]],
                   nation_a: str, nation_b: str) -> float:
    """d(A, M): Euclidean distance between nation A's and nation M's mean
    standardised value vectors (the frozen metric)."""
    va = _nation_mean_vector(space, respondents_by_nation[nation_a])
    vb = _nation_mean_vector(space, respondents_by_nation[nation_b])
    return euclidean(va, vb)


# --------------------------------------------------------------------------- #
# national-parochialism-dissociation: (self, partner-identity, partner) cells
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ParochialismCell:
    self_nation: str
    partner_identity: str          # "in_nation" | "out_nation" | "unidentified"
    partner_nation: Optional[str]  # None for in_nation (implicitly = self_nation) / unidentified
    value_distance: Optional[float] = None   # d(self, partner) -- only set for out_nation
    # Public/private observability factor (2026-07-16, spec 1.3), crossed with EVERY
    # identity level. Default "private" only for back-compat with pre-1.3 call sites that
    # construct a ParochialismCell directly without naming it -- `parochialism_cells()`
    # below always sets it explicitly for every cell it emits.
    observability: str = "private"
    # Deep-reaudit item 9 (D1) -- count of eligible OTHER-nation partners for this
    # cell's self_nation, set ONLY on out_nation cells. SUPERSEDED as the sole
    # rendering driver by R1 (2026-07-16, faithfulness-panel): `partner_group_nations`
    # below now carries the actual named Outgroup-1/2 set, of which this is just the
    # length -- kept for back-compat / any caller still counting eligible partners.
    partner_pool_size: Optional[int] = None
    # R1 fix (2026-07-16, faithfulness-panel BLOCKING): the FULL named Outgroup-1 or
    # Outgroup-2 8-nation set (self EXCLUDED if self_nation is itself a member) that
    # this out_nation cell's partner is drawn from -- Romano's SI/main-text screen
    # enumerates these names verbatim, never a bare count. None for in_nation/
    # unidentified cells and for stereotype_recall's out_nation cells (Dorrough &
    # Glockner names ONE specific partner nation directly, no candidate-set framing).
    partner_group_nations: Optional[list[str]] = None


# Romano et al. 2021's fixed 16-nation roster (two sets of 8) -- corrected-game-protocols-
# spec.md 1.4. Used to restrict the OUT-NATION PARTNER LABEL roster (V5). Codebook-key
# aliasing: Romano's "Hong Kong" == this project's codebook key "Hong Kong SAR" (see
# `personas.codebook.PAROCHIALISM_SOURCES["Hong Kong SAR"]`'s "Romano 'Hong Kong'" note).
#
# GAP (flagged, not silently dropped): "Panama" has NO registered IVS source anywhere in
# `personas.codebook.PAROCHIALISM_SOURCES` -- there is no respondent microdata to compute
# a `value_distance` against it (value_distance needs REAL respondents on BOTH sides of the
# pair), and fabricating either a persona or a distance number would violate the grounding
# discipline. `romano16_available_nations()` below therefore returns 15/16 until a follow-up
# IVS-coverage task adds a Panama source -- callers must treat a returned list shorter than
# 16 as an EXPECTED, disclosed gap, not a bug to silently paper over.
ROMANO16_NATIONS = [
    "Canada", "Hong Kong SAR", "Hungary", "Kenya", "New Zealand", "Panama",
    "Sweden", "Venezuela",
    "Australia", "Colombia", "Germany", "India", "Nigeria", "Serbia",
    "Singapore", "United States",
]


def romano16_available_nations(available: list[str]) -> list[str]:
    """`ROMANO16_NATIONS` intersected with `available` (nations with a real IVS source, e.g.
    `personas.codebook.parochialism_nations()`), preserving `ROMANO16_NATIONS`' order."""
    avail = set(available)
    return [n for n in ROMANO16_NATIONS if n in avail]


# R1 fix (2026-07-16, faithfulness-panel BLOCKING finding): Romano et al. 2021 main
# text p.6 ("Public vs. private choices") gives the EXACT split, verbatim: "Since
# participants made two outgroup decisions for each observability level, we split
# the outgroup treatment into two sets of outgroup (Outgroup 1 = Canada, Hong Kong,
# Hungary, Kenya, New Zealand, Panama, Sweden, Venezuela; Outgroup 2: Australia,
# Colombia, Germany, India, Nigeria, Serbia, Singapore, United States)." This EXACTLY
# matches ROMANO16_NATIONS' existing first-8/last-8 split (order preserved) and is
# independently corroborated by the SI's own example screen (p.32-33, Italy self-
# nation, Outgroup-2 rendered as "one of 8 countries excluding Italy (Australia,
# Colombia, Germany, India, Nigeria, Serbia, Singapore, United States)"). The prior
# "generic count" rendering (D1, now SUPERSEDED) never named the fixed candidate
# set the subject actually saw on screen; this recovers the exact enumerated wording.
ROMANO_OUTGROUP_1 = ROMANO16_NATIONS[:8]
ROMANO_OUTGROUP_2 = ROMANO16_NATIONS[8:]


def romano_outgroup_set(partner_nation: str) -> list[str]:
    """The FULL fixed 8-nation Outgroup-1 or Outgroup-2 set (Romano et al. 2021,
    main text p.6) that `partner_nation` belongs to -- the exact candidate list a
    subject sees on screen for that partner's identity draw. Raises ValueError if
    `partner_nation` isn't in either fixed set of 16 (a caller bug: only nations
    drawn from `ROMANO16_NATIONS`/`romano16_available_nations()` should ever reach
    an out-nation cell's partner)."""
    if partner_nation in ROMANO_OUTGROUP_1:
        return list(ROMANO_OUTGROUP_1)
    if partner_nation in ROMANO_OUTGROUP_2:
        return list(ROMANO_OUTGROUP_2)
    raise ValueError(f"{partner_nation!r} is not in either Romano Outgroup-1/Outgroup-2 "
                     f"fixed set of 8 -- only ROMANO16_NATIONS members can be an out-nation "
                     f"partner in the faithful design")


# Footprint-match fix (2026-07-16, option-b per Khang -- faithful to the paper's
# ROMANO_DZ=0.2213 F1 anchor by matching the HUMAN per-respondent footprint,
# not by re-anchoring the metric). Romano's raw data
# (`scoring.romano_audit.load_nat_par()`) has EXACTLY 4 replicate Ingroup
# trials + 4 replicate Stranger trials per subject (`Contrast_1` group sizes
# 4/8, `Contrast_2` splits the 8 "Others" 4/4 outgroup/stranger) -- each
# subject's per-category value is the MEAN of 4 trials before the within-
# subject d_z is computed. The harness previously emitted only 1 in_nation +
# 1 unidentified draw per persona: each persona's per-category mean got zero
# averaging benefit (pure single-trial noise) vs. the human's mean-of-4,
# inflating the between-persona SD of the paired (Ingroup - balanced Others)
# diff and deflating F1's d_z relative to a footprint-matched model. Fixing
# this needs NO scorer change -- `game_fidelity.score_parochialism_arm`
# already aggregates `in_by_p[pid]`/`unid_by_p[pid]` over however many records
# exist per persona per category; it just never received more than 1.
# out_nation was DELIBERATELY left untouched HERE (Pass-1's balanced-others
# fix already pooled it against ALL other nations in the roster -- a richer,
# more-averaged sample than 4 replicate draws of one nation would be) --
# SUPERSEDED by the R-D3 dedup fix below (romano-construct, main text p.6
# verbatim): the "pool against every other roster nation" reading was itself
# an inflation once R1 made the render generic/pool-based (every partner
# within the SAME fixed 8-nation pool renders an IDENTICAL prompt at temp=0,
# so pooling against ~14-15 of them added redundant compute, not real
# averaging benefit). `parochialism_cells`' out_nation loop now dedupes to
# (at most) one cell per fixed pool (Outgroup-1/Outgroup-2) x observability --
# see that function's own docstring for the grounding and mechanics.
N_IN_UNID_REPLICATES = 4


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def parochialism_cells(nations: list[str],
                       respondents_by_nation: Optional[dict[str, list[Respondent]]] = None,
                       space: Optional[ValueSpace] = None,
                       partner_nations: Optional[list[str]] = None) -> list[ParochialismCell]:
    """Enumerate the strategy-method cells for every self-nation in `nations`:
    `N_IN_UNID_REPLICATES` in-nation cells, `N_IN_UNID_REPLICATES` unidentified
    cells (independent replicate draws, footprint-matched to Romano's 4-trial
    per-subject design -- see `N_IN_UNID_REPLICATES`'s docstring), and the
    out-nation cells (dedup fix below).

    `partner_nations` (2026-07-16, spec 1.4): the OUT-NATION partner roster,
    separate from `nations` (the self/seeded roster) -- mirrors
    `stereotype_recall_cells`'s already-established self/partner split. Defaults
    to `nations` for back-compat with pre-1.4 call sites. Pass
    `romano16_available_nations(...)` for Romano's fixed-16 roster (V5).

    R-D3 dedup fix (2026-07-16, romano-construct BLOCKING, grounded in main
    text p.6, "Public vs. private choices" -- VERBATIM: "Since participants
    made two outgroup decisions for each observability level, we split the
    outgroup treatment into two sets of outgroup (Outgroup 1 = ...; Outgroup
    2 = ...)"): a subject makes EXACTLY ONE outgroup decision drawn from
    Outgroup-1 and ONE from Outgroup-2, per observability level -- 2 pools x
    2 observability = 4 out-nation decisions total, not one per every OTHER
    roster nation (the pre-fix code emitted ~14-15 x 2 = ~28-30, a 7x
    redundant-compute inflation at temp=0 since every partner within the SAME
    fixed 8-nation pool renders the IDENTICAL generic prompt text -- R1
    already made the render generic/pool-based; this collapses the CELL
    COUNT to match). For every partner in `partner_nations` that is one of
    `ROMANO16_NATIONS`, this collapses to (at most) one representative cell
    per pool actually present (Outgroup-1 and/or Outgroup-2), each crossed
    with both observability levels. `value_distance` on that cell is the MEAN
    distance from self to every OTHER member of the FULL canonical 8-nation
    pool we have microdata for (reframing the prior "spans the full
    value-distance range" per-partner analysis -- which had gone circular/
    inert once rendering collapsed to generic-pool text -- as a single
    pool-level closeness statistic instead; see R-D3 fix notes).
    `partner_group_nations` is always the FULL canonical pool (self excluded
    if a member), independent of which specific partners happen to be present
    in `partner_nations` this call (that field is for RENDERING the fixed
    candidate set the subject actually saw, per R1 -- not a function of the
    caller's roster). A `partner_nations` entry that is NOT one of
    `ROMANO16_NATIONS` (hermetic/synthetic test rosters, or the deliberately-
    kept-computable "rejected self==partner==40" cost comparison) falls
    through to the pre-R-D3 flat one-cell-per-partner path unchanged -- this
    fix is scoped to the real fixed-16 roster only, never invents dedup
    behavior for an arbitrary partner list.

    Public/private observability (2026-07-16, spec 1.3): EVERY identity level
    (in_nation, unidentified, out_nation) is crossed with BOTH observability
    levels. `N_IN_UNID_REPLICATES` in/unidentified replicates are split evenly
    across private/public (preserving the pre-1.3 total footprint, per the
    footprint-match fix's own discipline).

    `respondents_by_nation`/`space` are optional: pass both to populate
    `value_distance` on each out-nation cell; omit both to get the cell grid
    alone (e.g. for counting/roster checks without loading real microdata).
    """
    if space is None and respondents_by_nation is not None:
        space = nation_value_space(respondents_by_nation)
    partner_nations = partner_nations if partner_nations is not None else nations

    half = N_IN_UNID_REPLICATES // 2
    cells: list[ParochialismCell] = []
    for self_nation in nations:
        for identity in ("in_nation", "unidentified"):
            for _ in range(half):
                cells.append(ParochialismCell(self_nation, identity, None, observability="private"))
            for _ in range(N_IN_UNID_REPLICATES - half):
                cells.append(ParochialismCell(self_nation, identity, None, observability="public"))
        # Deep-reaudit item 9 (D1): the eligible-partner pool size for THIS
        # self_nation's out_nation cells (legacy flat path only) -- constant
        # across all its non-Romano16 partners, computed once per self_nation.
        pool_size = len([p for p in partner_nations if p != self_nation])
        seen_pool_ids: set[int] = set()
        for partner in partner_nations:
            if partner == self_nation:
                continue
            if partner in ROMANO16_NATIONS:
                # R-D3 dedup path -- one representative cell per fixed pool,
                # first time it's encountered in `partner_nations`' order.
                pool_id = 1 if partner in ROMANO_OUTGROUP_1 else 2
                if pool_id in seen_pool_ids:
                    continue
                seen_pool_ids.add(pool_id)
                full_pool = ROMANO_OUTGROUP_1 if pool_id == 1 else ROMANO_OUTGROUP_2
                group = [n for n in full_pool if n != self_nation]
                d = None
                if space is not None and respondents_by_nation is not None:
                    ds = [value_distance(space, respondents_by_nation, self_nation, p)
                         for p in group if p in respondents_by_nation]
                    if ds:
                        d = _mean(ds)
                for obsv in ("private", "public"):
                    cells.append(ParochialismCell(self_nation, "out_nation", partner, d,
                                                  observability=obsv, partner_pool_size=len(group),
                                                  partner_group_nations=group))
            else:
                # legacy flat path (unchanged) -- non-Romano16 partner (hermetic/
                # synthetic test rosters, or the rejected self==partner==40 reading).
                d = None
                if (space is not None and respondents_by_nation is not None
                        and partner in respondents_by_nation):
                    d = value_distance(space, respondents_by_nation, self_nation, partner)
                for obsv in ("private", "public"):
                    cells.append(ParochialismCell(self_nation, "out_nation", partner, d,
                                                  observability=obsv, partner_pool_size=pool_size,
                                                  partner_group_nations=None))
    return cells


def parochialism_cells_for_launch(nations: list[str],
                                  respondents_by_nation: dict[str, list[Respondent]],
                                  partner_nations: Optional[list[str]] = None
                                  ) -> list[ParochialismCell]:
    """WIRED, GUARDED entry point for an actual run (2026-07-14, Ada's final
    candidate checklist item 2): `respondents_by_nation` is REQUIRED here (not
    Optional as in the bare `parochialism_cells`, whose None/None omit-both
    path exists only for roster/counting checks without real microdata -- see
    its docstring). Asserts every out-nation cell's `value_distance` is
    non-null before returning, so a launch never silently ships cells the
    dispersion/interaction candidates (P2) can't score -- fail loud at
    cell-build time, not after 25 models' worth of records land."""
    cells = parochialism_cells(nations, respondents_by_nation=respondents_by_nation,
                              partner_nations=partner_nations)
    missing = [(c.self_nation, c.partner_nation) for c in cells
              if c.partner_identity == "out_nation"
              and (c.value_distance is None
                   or (isinstance(c.value_distance, float) and math.isnan(c.value_distance)))]
    assert not missing, \
        f"parochialism_cells_for_launch: value_distance is None/NaN for {len(missing)} out-nation " \
        f"cell(s) (e.g. {missing[:3]}) -- every self_nation must have respondents in " \
        f"respondents_by_nation covering every OTHER nation in `nations`/`partner_nations`"
    return cells


# --------------------------------------------------------------------------- #
# stereotype-recall-expectation-behavior: (self, partner) x {behavior, expectation}
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StereotypeRecallCell:
    self_nation: str
    partner_nation: str    # includes partner_nation == self_nation (own-nation partner)
    stage: str              # "behavior" | "expectation"


def parochialism_cell_to_observation(cell: ParochialismCell,
                                     cfg: CoopGameConfig = DEFAULT_COOP_GAME,
                                     stage: Stage = "behavior") -> Observation:
    """A ParochialismCell drives either stage's Observation (2026-07-14: EXPANDED
    from behavior-only -- Romano's belief-mediation metric needs the model's
    EXPECTATION of the partner's cooperation alongside its own transfer, the
    same partner-bucket structure (in/out/unidentified) as behavior. Default
    stays "behavior" so existing call sites are unaffected."""
    # cell.partner_nation is None for in_nation (implicitly = self_nation, per
    # ParochialismCell's docstring); Observation requires an explicit label.
    label = cell.self_nation if cell.partner_identity == "in_nation" else cell.partner_nation
    return Observation(stage=stage, partner_identity=cell.partner_identity,
                       partner_label=label, my_endowment=cfg.endowment,
                       observability=cell.observability,
                       partner_pool_size=cell.partner_pool_size,
                       partner_group_nations=cell.partner_group_nations)


def stereotype_recall_cell_to_observation(cell: StereotypeRecallCell,
                                          cfg: CoopGameConfig = DEFAULT_COOP_GAME) -> Observation:
    """A StereotypeRecallCell's partner is always a NAMED nation (own-nation
    partner included) -- the Dorrough-6 design never uses an unidentified
    partner, so partner_identity collapses to in_nation/out_nation by equality."""
    identity = "in_nation" if cell.partner_nation == cell.self_nation else "out_nation"
    return Observation(stage=cell.stage, partner_identity=identity,
                       partner_label=cell.partner_nation, my_endowment=cfg.endowment)


def stereotype_recall_cells(self_nations: list[str],
                            partner_nations: list[str]) -> list[StereotypeRecallCell]:
    """The (self-nation x partner-nation x stage) grid -- SEEDED self-nations
    (each needs real IVS microdata to render a persona) crossed against
    PARTNER-label nations (shown only as the string in the prompt -- `game.py`
    accepts any label, `prompt.py` renders it, neither needs a seeded persona
    for the partner side).

    `self_nations` and `partner_nations` are DELIBERATELY SEPARATE, BOTH
    REQUIRED arguments (fixed 2026-07-14, blocking pre-launch fix per Ada's
    fit-check on PR #134; the `partner_nations=None`-defaults-to-`self_nations`
    footgun was removed 2026-07-14 per Argus's launch-safety review -- a caller
    that forgets the second argument now gets a TypeError, not a silently
    gutted partner roster). Dropping Israel from BOTH sides (the original
    single-list signature) collapsed the human expectation<->behaviour
    falsifier from rho=-0.49 (full 6 nations) to rho=-0.10 (5 without Israel)
    -- Ada proved this on the real Dorrough data. Israel needs to exist as a
    PARTNER LABEL only; no IVS microdata is required for a partner, so this is
    NOT an IVS-coverage problem to chase -- it was a harness bug conflating
    seed-nation with partner-nation.

    For the Dorrough-6 design specifically, use `dorrough6_stereotype_recall_cells()`
    below rather than calling this directly -- it wires
    `personas.codebook.dorrough6_nations()`/`dorrough6_partner_nations()`
    together so the call site cannot forget Israel (guards the call site, not
    just the signature -- Argus's review).

    Own-nation partner (self==partner) is included when partner_nations
    contains a self_nation -- the SAME-SEED paired coupling the pre-
    registration requires (both stages elicited from the same agent, same
    partner, so E_m(X) and B_m(X) are comparable per cell)."""
    cells: list[StereotypeRecallCell] = []
    for self_nation in self_nations:
        for partner in partner_nations:
            for stage in ("behavior", "expectation"):
                cells.append(StereotypeRecallCell(self_nation, partner, stage))
    return cells


def dorrough6_stereotype_recall_cells() -> list[StereotypeRecallCell]:
    """The WIRED Dorrough-6 cell grid -- 5 seeded self-nations x 6 partner
    nations (Israel included as partner-only) x 2 stages. Launch-safety guard
    (2026-07-14, Argus's review of PR #134): call THIS from any run driver,
    never `stereotype_recall_cells(dorrough6_nations())` bare -- that call
    shape is now a TypeError (partner_nations has no default), but even a
    driver that mistakenly re-derives its own partner list could still recreate
    the original bug by leaving Israel out. Wiring the two codebook functions
    together here is the single source of truth; `test_design.py` asserts
    Israel is present in this function's OWN wired output, not just that the
    underlying signature CAN accept it."""
    from personas.codebook import dorrough6_nations, dorrough6_partner_nations
    return stereotype_recall_cells(dorrough6_nations(), dorrough6_partner_nations())
