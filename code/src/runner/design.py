"""
Full-design-scale cell/persona builders for the production 3-game sweep
(methodology/corrected-game-protocols-spec.md, methodology/multi-turn-game-build-spec.md,
methodology/seed-repetition-pre-reg.md).

These are the SAME real production builders `smoke_multiturn.run_smoke` drives
(`parochialism_cells_for_launch`, `dorrough6_stereotype_recall_cells`, `build_personas`) --
this module only removes the smoke caps ([:2] partner cells, n_per_pool=1/4, 2-round
Herrmann) and wires the design constants that are grounded in the corrected-game-
protocols-spec + the codebook registries, never invented.

**N-per-nation/per-pool is a CONFIG TABLE, not a single scalar** (2026-07-16, Khang's
correction): the paper-faithful per-city (Herrmann) / per-nation (Romano, Dorrough)
sample sizes are NON-UNIFORM (tabulated in each paper's SI/SOM) -- a uniform N is a
placeholder pending the researcher's row-level extraction, never the frozen design.
Every builder here therefore takes `n_per_key: int | dict[str, int]` -- pass an int for
a uniform placeholder (today's default, current wired `run_cooperation.py
--n-per-nation` value = 20), or a dict for the real per-nation/per-city table once it
lands; a dict missing any roster key FAILS LOUD (never silently falls back to a
default for the missing keys -- an incomplete table in an expensive sweep is a
forgotten row, not a "use some default" case).

  * Herrmann: 14 pools (`personas.codebook.simulated_pools()`), N=4 fixed partners,
    n_rounds=10 (`methodology/game-design-herrmann-fidelity.md`); n_per_pool config
    table (uniform default: 68 = 17 groups x 4, oversampled where the eligible stratum
    is smaller -- Boston/Bonn; `methodology/oversampling-hfs-landscape.md`).
    `build_herrmann_personas_full` calls `build_personas` PER POOL (its own
    `n_per_pool` is a single scalar applied uniformly across all pools passed to it --
    `probe/run_single_shot.py:57` -- so a per-pool table needs one call per pool,
    concatenated) then `HerrmannGame(..., n_rounds=10)` chunks each pool's sampled
    respondents into groups of 4 internally.
  * Parochialism (Romano): self AND partner (out-nation) rosters are BOTH the Romano-16
    fixed set intersected with IVS availability (`romano16_available_nations`, 15/16 --
    Panama has no IVS source) -- `run_cooperation.py::build_parochialism_personas`'s
    2026-07-16 (spec 1.4, V5) docstring is the ground truth here: the self-nation roster
    was narrowed from the full 39/40-nation sweep to this same 15-nation set, matching the
    out-nation partner restriction. n_per_nation config table (uniform placeholder: 20,
    `run_cooperation.py:511` --n-per-nation default).
  * Stereotype-recall (Dorrough-6): self-nations = `dorrough6_nations()` (5, Israel
    dropped -- no IVS source), partner-nations = `dorrough6_partner_nations()` (6, Israel
    partner-only). n_per_nation config table (uniform placeholder: 20, same CLI default).
"""
from __future__ import annotations
import json
import random
from typing import Optional, Union

from personas.load_ivs import load_nation_respondents
from personas.render import render_seed
from personas.respondent import Respondent
from personas.sampling import sample_personas, national
from personas.codebook import (
    PRIMARY_SEED, POOL_SOURCES, PAROCHIALISM_SOURCES, DORROUGH6_SOURCES,
    parochialism_nations, dorrough6_nations, dorrough6_partner_nations, simulated_pools,
)
from games.coop_design import (
    parochialism_cells_for_launch, parochialism_cell_to_observation,
    dorrough6_stereotype_recall_cells, stereotype_recall_cell_to_observation,
    romano16_available_nations,
)
from games.coop_game import STEREOTYPE_COOP_GAME
from llm.run_single_shot import build_personas

NTable = Union[int, dict]

# ---- placeholder uniform defaults (2026-07-16: these are UNIFORM PLACEHOLDERS, pending
# the researcher's per-nation/per-city table from each paper's SI/SOM -- see the module
# docstring. Do NOT treat these as the frozen design N; they are what's wired today. ----
N_PER_NATION = 20            # run_cooperation.py:511 --n-per-nation default (placeholder,
                             # uniform across all 15/5 nations until the real table lands).
HERRMANN_N_PER_POOL = 68     # 17 groups x 4 agents/group, Bruhin scale (placeholder,
                             # uniform across all 14 pools until the real table lands;
                             # oversampled per-pool where the eligible stratum is smaller).
HERRMANN_N_ROUNDS = 10       # methodology/game-design-herrmann-fidelity.md -- N periods;
                             # P periods use the same n_rounds (both N and P on the same personas).


def _resolve_n_table(n: NTable, keys: list[str], label: str) -> dict[str, int]:
    """`n`: an int (uniform placeholder across every key) or a dict (the real per-
    nation/per-city table). A dict MUST cover every key in `keys` -- fails loud
    (ValueError) rather than silently defaulting the missing entries, so an
    incomplete table surfaces before 40+ models' worth of GPU time is spent on it."""
    if isinstance(n, dict):
        missing = [k for k in keys if k not in n]
        if missing:
            raise ValueError(f"{label} config table missing entries for {missing} -- "
                             f"every roster key must have an explicit N (no silent default)")
        return {k: n[k] for k in keys}
    return {k: n for k in keys}


def parochialism_full_nations() -> list[str]:
    """The 15/16 Romano-fixed nations (16 named in the paper; Panama has no IVS
    source, per `games.coop_design.ROMANO16_NATIONS`'s own disclosed gap). Retained
    as the STAND-IN partner-nation set (`default_partner_nations()` below) -- NOT the
    self-nation roster, which is the fuller retained-40 (`parochialism_nations()`,
    2026-07-16, Khang confirmed)."""
    return romano16_available_nations(parochialism_nations())


# --------------------------------------------------------------------------------- #
# PAROCHIALISM PARTNER SCHEME -- 2026-07-16, DECIDED: paper-faithful, NOT self==partner
# (all-40-vs-all-40 was an over-specification error, walked back by Khang). Romano's
# real per-participant design draws the out-nation partner from a LIMITED set (12
# decisions total: public/private x {in, out, stranger} x 2), not from every other
# retained self-nation -- corrected-game-protocols-spec.md Section 1.4 ("Replace the
# current 39-nation sweep with these 16 as the out-nation roster") and the paper's own
# two Outgroup-1/Outgroup-2 sets of 8 (`games.coop_design.ROMANO16_NATIONS`).
#
# PINNED (2026-07-16, romano-construct, R-D3 -- was UNRESOLVED, now RESOLVED): the
# exact partner-draw mechanics, grounded in main text p.6 verbatim ("Public vs.
# private choices"): "Since participants made two outgroup decisions for each
# observability level, we split the outgroup treatment into two sets of outgroup
# (Outgroup 1 = ...; Outgroup 2 = ...)". A subject makes EXACTLY ONE outgroup
# decision drawn from Outgroup-1 and ONE from Outgroup-2, per observability level.
# `default_partner_nations()` still returns the FLAT 15-available roster below (no
# change needed here) -- `games.coop_design.parochialism_cells` now does the
# Outgroup-1/Outgroup-2 SPLIT INTERNALLY (dedup fix): any partner_nations entry
# that's one of `ROMANO16_NATIONS` collapses to (at most) one representative cell
# per pool actually present, self excluded from its OWN pool if it happens to also
# be one of the 16 (the retained-40 self roster overlapping the 16-nation partner
# roster) -- BOTH pools are still drawn regardless of self's own membership (main
# text's literal "two sets", not "only the complementary half"), which is also how
# the retained-40-vs-42 roster mismatch resolves: it only ever shrinks a pool's
# rendered SIZE (8->7 when self is a member), never which pools are drawn. See
# `games.coop_design.parochialism_cells`'s own docstring for the full mechanics.
# --------------------------------------------------------------------------------- #
def default_partner_nations() -> list[str]:
    """STAND-IN out-nation partner roster (2026-07-16): the flat 15 Romano-fixed,
    IVS-available nations (`parochialism_full_nations()`). See the module-level
    PAROCHIALISM PARTNER SCHEME comment above for what is and isn't pinned here."""
    return parochialism_full_nations()


def build_herrmann_personas_full(*, wvs: str, evs: str, seed: int,
                                 n_per_pool: NTable = HERRMANN_N_PER_POOL,
                                 pools: Optional[list[str]] = None,
                                 include_label: bool = True):
    """[(persona_id, pool, Respondent), ...] across ALL pools, honoring a PER-POOL N
    table (`build_personas`'s own `n_per_pool` is a single scalar shared across every
    pool it's given -- probe/run_single_shot.py:57 -- so a non-uniform table needs one
    call per pool, concatenated here).

    Reproducibility fix (2026-07-16, faithfulness-panel pass 3, BLOCKING): `seed` is
    now REQUIRED and threaded into `build_personas(rng=...)` -- mirroring
    `build_paro_sample_full`/`build_stereo_sample_full`, which already do
    `rng = random.Random(seed)` (lines below). Before this fix, this builder called
    `build_personas` with no rng, so `personas.sampling.sample_personas` fell back
    to `random.Random()` (OS entropy, `sampling.py:105`) -- re-running the SAME run
    seed re-drew a DIFFERENT persona set each time, breaking the seed-repetition
    reproducibility premise (pre-reg Section 2/9): `HerrmannGame(seed=seed)` only
    controlled grouping/display shuffles, never which respondents were sampled.
    One shared `random.Random(seed)` is used across all pools (not one per pool) so
    the draw for pool N is not perturbed by adding/removing a pool before it in the
    `pools` list -- consistent with the single shared `rng` used by the coop builders.

    `include_label` (2026-07-16, faithfulness-panel pass 3, universal-default scope
    addition, Khang's ruling): defaults True -- this builder itself doesn't call
    `render_seed` (it only returns raw `[(persona_id, pool, Respondent), ...]` tuples;
    rendering happens downstream in `games.herrmann.HerrmannGame` via
    `games.pgg_environment.build_fixed_groups`), so this parameter is NOT wired into
    the Respondent draw here -- it exists so the LAUNCH-PATH default (`run_full.py`'s
    `run_herrmann_full`) has an explicit, visible knob mirroring the coop builders'
    signatures, rather than the True default living only inside `HerrmannGame`'s own
    constructor. The real driver-level behavior is: `run_herrmann_full` must thread
    this same value into `HerrmannGame(..., include_label=...)` -- see that
    function's docstring for the actual wiring."""
    pools = pools if pools is not None else simulated_pools()
    n_by_pool = _resolve_n_table(n_per_pool, pools, "Herrmann n_per_pool")
    rng = random.Random(seed)
    out = []
    for pool in pools:
        out.extend(build_personas(pools=[pool], n_per_pool=n_by_pool[pool],
                                  wvs_path=wvs, evs_path=evs, rng=rng))
    return out


def build_paro_sample_full(*, wvs: str, evs: str, seed: int,
                           nations: Optional[list[str]] = None,
                           partner_nations: Optional[list[str]] = None,
                           n_per_nation: NTable = N_PER_NATION,
                           include_label: bool = True):
    """FULL-SCALE parochialism cell/persona build -- no `[:2]` partner cap, no 1-persona
    smoke cap; `n_per_nation` honors a per-nation config table. Same shape as
    `smoke_multiturn.run_smoke.build_paro_sample`:
    {(self_nation, pid): [(cell, obs_b, obs_e), ...]}, {pid: block2}, {pid: seed_wave},
    {pid: Respondent}.

    `nations` (self) defaults to `parochialism_nations()` -- the RETAINED 40 IVS-
    seedable nations (`personas.codebook.PAROCHIALISM_SOURCES`'s 40 keys), CONFIRMED
    (2026-07-16, Khang). `partner_nations` (out-nation draw) defaults to
    `default_partner_nations()` -- see that function's docstring: PAPER-FAITHFUL (not
    self==partner==40); the exact Outgroup-1/Outgroup-2 draw mechanics are PINNED
    (R-D3, romano-construct) inside `games.coop_design.parochialism_cells` itself --
    see the module-level PAROCHIALISM PARTNER SCHEME comment above.

    S3 fix (2026-07-16, faithfulness-panel, Khang's decision): sampled with the
    `national` predicate (the FULL national IVS pool, no age/education filter) --
    Romano et al. 2021 main text p.6 ("Participants") states the sample was
    "recruited online through the Harris panel... Participants were stratified
    by age, gender, and income" -- i.e. population-representative, NOT a student
    subject pool. `student_like` (Herrmann's university-student stratum) never
    applied here; see `personas.sampling.student_like`'s docstring for the
    corrected per-game rationale."""
    nations = nations if nations is not None else parochialism_nations()
    partner_nations = partner_nations if partner_nations is not None else default_partner_nations()
    n_by_nation = _resolve_n_table(n_per_nation, nations, "Parochialism n_per_nation")
    all_ivs_nations = sorted(set(nations) | set(partner_nations))
    resp_by_nation = load_nation_respondents(
        wvs, evs, {n: PAROCHIALISM_SOURCES[n] for n in all_ivs_nations})
    rng = random.Random(seed)
    cells = parochialism_cells_for_launch(nations, resp_by_nation, partner_nations=partner_nations)
    cells_by_self: dict = {}
    for c in cells:
        cells_by_self.setdefault(c.self_nation, []).append(c)

    block2_by_pid, cells_by_persona, seed_wave_by_persona, respondent_by_pid = {}, {}, {}, {}
    for n in nations:
        n_target = n_by_nation[n]
        drawn, report = sample_personas(resp_by_nation[n], n_target,
                                        predicate=national, rng=rng)
        if report.n_available < n_target:
            # small-cell fallback (same discipline as probe/run_single_shot.py's Herrmann
            # oversampling): fill with replacement rather than silently under-drawing.
            drawn, report = sample_personas(resp_by_nation[n], n_target,
                                            predicate=national, rng=rng, oversample=True)
        for i, r in enumerate(drawn):
            pid = f"paro_{n}_{i}"
            # R-D1 fix (2026-07-16, romano-construct, Khang's explicit RULING):
            # include_label=True (label=None -> the congruent self-nation cue,
            # `personas.render.render_seed`'s own docstring) -- Romano's
            # ingroup construct ("a partner from the same nation as you", main
            # p.6) and the out-nation "countries other than your own" framing
            # (`cooperation/prompt.py`'s `_partner_clause`) are only a coherent
            # referent if the persona is actually TOLD its own nationality.
            # include_label=False (the pre-fix default) made "your own nation"
            # an unrealizable referent -- the persona never learned it.
            # Exposed as an explicit `include_label` parameter (2026-07-16,
            # universal-default scope addition), defaulting True -- the LAUNCH
            # default lives here, in the signature, not opt-in behind a flag
            # (the same "real value is the launch default" lesson as the
            # N-table fix above).
            block2_by_pid[pid] = render_seed(r, granularity="verbatim", include_label=include_label,
                                             items=PRIMARY_SEED)
            seed_wave_by_persona[pid] = PAROCHIALISM_SOURCES[n].source
            respondent_by_pid[pid] = r
            triples = []
            for c in cells_by_self.get(n, []):    # FULL cell set, no [:2] cap
                obs_b = parochialism_cell_to_observation(c, stage="behavior")
                obs_e = parochialism_cell_to_observation(c, stage="expectation")
                triples.append((c, obs_b, obs_e))
            cells_by_persona[(n, pid)] = triples
    return cells_by_persona, block2_by_pid, seed_wave_by_persona, respondent_by_pid


def build_stereo_sample_full(*, wvs: str, evs: str, seed: int,
                             self_nations: Optional[list[str]] = None,
                             n_per_nation: NTable = N_PER_NATION,
                             include_label: bool = True):
    """FULL-SCALE stereotype-recall cell/persona build -- no `[:2]` partner cap, no
    1-persona smoke cap; `n_per_nation` honors a per-nation config table. Same shape as
    `run_smoke.build_stereo_sample`.

    S3 fix (2026-07-16, faithfulness-panel, Khang's decision): sampled with the
    `national` predicate, NOT `student_like` -- Dorrough & Glockner (2016) SI
    Section A2.1 (p.4) states verbatim: "Participant groups were representative
    for the population of the respective countries in terms of age and gender."
    `student_like` (Herrmann's university-student stratum) never applied here."""
    self_nations = self_nations if self_nations is not None else dorrough6_nations()
    n_by_nation = _resolve_n_table(n_per_nation, self_nations, "Stereotype-recall n_per_nation")
    sources = {n: DORROUGH6_SOURCES[n] for n in self_nations}
    resp_by_nation = load_nation_respondents(wvs, evs, sources)
    rng = random.Random(seed)

    all_cells = dorrough6_stereotype_recall_cells()
    pairs_by_self: dict[str, dict[str, dict]] = {}
    for c in all_cells:
        if c.self_nation in self_nations:
            pairs_by_self.setdefault(c.self_nation, {}).setdefault(c.partner_nation, {})[c.stage] = c

    block2_by_pid, cells_by_persona, seed_wave_by_persona, respondent_by_pid = {}, {}, {}, {}
    for n in self_nations:
        n_target = n_by_nation[n]
        drawn, report = sample_personas(resp_by_nation[n], n_target,
                                        predicate=national, rng=rng)
        if report.n_available < n_target:
            drawn, report = sample_personas(resp_by_nation[n], n_target,
                                            predicate=national, rng=rng, oversample=True)
        for i, r in enumerate(drawn):
            pid = f"stereo_{n}_{i}"
            # D2-completion fix (2026-07-16, faithfulness-panel pass 3, BLOCKING):
            # include_label=True (label=None -> the congruent self-nation cue,
            # `personas.render.render_seed`'s own docstring) -- mirrors the R-D1
            # fix already applied to `build_paro_sample_full` above. The pass-1 D2 fix
            # added `_SYMMETRIC_INFO_CLAUSE_DORROUGH` ("this interaction partner
            # receives the same information about you", SI p.19) to the stereo
            # prompt, and Dorrough & Glockner main p.10837 states nationality
            # knowledge was SYMMETRIC ("both players were informed of the other
            # player's nationality; knowledge was symmetric"). With
            # include_label=False the symmetric-info clause referenced information
            # (the persona's own nationality) the persona was never actually told --
            # an unrealizable referent, degrading the 5 own-nation diagonal cells.
            # Exposed as an explicit `include_label` parameter (2026-07-16,
            # universal-default scope addition), defaulting True -- see
            # `build_paro_sample_full`'s matching comment above.
            block2_by_pid[pid] = render_seed(r, granularity="verbatim", include_label=include_label,
                                             items=PRIMARY_SEED)
            seed_wave_by_persona[pid] = sources[n].source
            respondent_by_pid[pid] = r
            triples = []
            for _partner, stages in pairs_by_self.get(n, {}).items():   # FULL partner set, no [:2] cap
                cell = stages["behavior"]
                # D1 fix (2026-07-16, faithfulness-panel BLOCKING): Dorrough & Glockner
                # (2016)'s game is a 0-100-in-steps-of-10 endowment (SI Section D item 3,
                # "an initial endowment of one US dollar" rescaled to this harness's
                # 0-100-cent native instrument, `STEREOTYPE_COOP_GAME`) -- the bare
                # `stereotype_recall_cell_to_observation(cell)` call (no `cfg=`) silently
                # defaulted `obs.my_endowment` to `DEFAULT_COOP_GAME.endowment` (10, the
                # PAROCHIALISM/Romano scale), so every stereotype_recall record logged
                # endowment=10 even though the RENDERED prompt text (which reads `cfg`
                # directly in `StereotypeGame`) correctly showed 100. Passing
                # `cfg=STEREOTYPE_COOP_GAME` here fixes only the LOGGED metadata field --
                # the prompt wording was never wrong.
                obs_b = stereotype_recall_cell_to_observation(stages["behavior"], cfg=STEREOTYPE_COOP_GAME)
                obs_e = stereotype_recall_cell_to_observation(stages["expectation"], cfg=STEREOTYPE_COOP_GAME)
                triples.append((cell, obs_b, obs_e))
            cells_by_persona[(n, pid)] = triples
    return cells_by_persona, block2_by_pid, seed_wave_by_persona, respondent_by_pid


# ---- design cardinality (pure function of the config tables above -- no GPU, no IVS needed) ----
def herrmann_cardinality(n_per_pool: NTable = HERRMANN_N_PER_POOL,
                         pools: Optional[list[str]] = None,
                         n_players: int = 4, n_rounds: int = HERRMANN_N_ROUNDS,
                         n_conditions: int = 2) -> int:
    """records = sum_pool( (n_per_pool[pool] // n_players) groups * n_players agents )
    * n_rounds * n_conditions. With the uniform 68/pool placeholder and 14 pools this
    reproduces build_scores.py's own frozen HFS_MIN_RECORDS=19040 exactly."""
    pools = pools if pools is not None else simulated_pools()
    n_by_pool = _resolve_n_table(n_per_pool, pools, "Herrmann n_per_pool")
    total_agents = sum((n_by_pool[p] // n_players) * n_players for p in pools)
    return total_agents * n_rounds * n_conditions


def parochialism_cardinality(nations: Optional[list[str]] = None,
                             partner_nations: Optional[list[str]] = None,
                             n_per_nation: NTable = N_PER_NATION) -> int:
    """records = sum over self_nation of n_per_nation[nation] * len(cells_for_that_
    self_nation) * 2 stages. Pure-python cell count (no IVS/respondents needed --
    value_distance is None but the cell COUNT is unaffected).

    DEFAULTS (2026-07-16, DECIDED, paper-faithful -- see `default_partner_nations`'s
    module comment for the now-PINNED Outgroup-1/Outgroup-2 draw mechanics):
    `nations` (self) = the retained 40 IVS-seedable nations (`parochialism_nations()`);
    `partner_nations` = the 15-nation out-nation roster (`default_partner_nations()`)
    -- NOT self==partner. Passing `partner_nations=nations` explicitly recovers the
    (REJECTED, 2026-07-16) self==partner==40 all-pairs reading, kept computable for
    the cost-comparison test but never the default."""
    from games.coop_design import parochialism_cells
    nations = nations if nations is not None else parochialism_nations()
    partner_nations = partner_nations if partner_nations is not None else default_partner_nations()
    n_by_nation = _resolve_n_table(n_per_nation, nations, "Parochialism n_per_nation")
    cells = parochialism_cells(nations, partner_nations=partner_nations)
    by_self: dict[str, int] = {}
    for c in cells:
        by_self[c.self_nation] = by_self.get(c.self_nation, 0) + 1
    return sum(n_by_nation[n] * cnt * 2 for n, cnt in by_self.items())


def stereotype_cardinality(self_nations: Optional[list[str]] = None,
                           n_per_nation: NTable = N_PER_NATION) -> int:
    self_nations = self_nations if self_nations is not None else dorrough6_nations()
    n_by_nation = _resolve_n_table(n_per_nation, self_nations, "Stereotype-recall n_per_nation")
    cells = dorrough6_stereotype_recall_cells()
    pairs_by_self: dict[str, set] = {}
    for c in cells:
        if c.self_nation in self_nations:
            pairs_by_self.setdefault(c.self_nation, set()).add(c.partner_nation)
    return sum(n_by_nation[n] * len(partners) * 2 for n, partners in pairs_by_self.items())


# --------------------------------------------------------------------------------- #
# REAL per-pool / per-nation tables (methodology/seed-repetition-pre-reg.md, PDF-read
# pass 2026-07-16 -- SOM Table S8 p.31 [Herrmann], Table 1 p.3 [Romano], SI A2.1 p.4
# [Dorrough]). These REPLACE the uniform placeholders above once wired by the caller;
# they are NOT auto-applied as the new default (a driver must opt in via
# `--n-per-pool-table`/`--n-per-nation-table` or by importing these dicts directly) so
# a bare `full_scale.HERRMANN_N_PER_POOL` etc. import elsewhere doesn't silently change
# behavior underneath it.
# --------------------------------------------------------------------------------- #

# Herrmann frozen-14 per-pool REAL subject counts (pre-reg §3a, Table S8 / 10 periods).
# Keys match `personas.codebook.simulated_pools()` spelling exactly (verified).
HERRMANN_N_PER_POOL_REAL: dict[str, int] = {
    "Boston": 56, "Nottingham": 56, "Copenhagen": 68, "Bonn": 60, "Zurich": 48,
    "St. Gallen": 96, "Minsk": 68, "Dnipropetrovs'k": 44, "Samara": 152, "Athens": 44,
    "Istanbul": 64, "Seoul": 84, "Chengdu": 96, "Melbourne": 40,
}
# 976 subjects / 244 groups total (matches the in-repo human-side audit, pre-reg §3a).

# Romano REAL per-nation N (pre-reg §3b, Table 1) -- ALL 42 nations the paper reports,
# for reference/provenance; only the 15 Romano16-available (`parochialism_full_nations()`)
# are actually IVS-seedable in this harness (Panama has no IVS source, per
# `games.coop_design.ROMANO16_NATIONS`'s own disclosed gap).
ROMANO_N_REAL_ALL42: dict[str, int] = {
    "Argentina": 387, "Australia": 383, "Bolivia": 391, "Brazil": 832, "Canada": 379,
    "China": 393, "Colombia": 399, "Egypt": 408, "Finland": 388, "Germany": 391,
    "Greece": 396, "Hong Kong SAR": 390, "Hungary": 391, "India": 834, "Indonesia": 384,
    "Italy": 675, "Japan": 393, "Kenya": 383, "Malaysia": 404, "Mexico": 408,
    "Morocco": 394, "Netherlands": 653, "New Zealand": 386, "Nigeria": 395,
    "Pakistan": 388, "Panama": 397, "Peru": 393, "Philippines": 384, "Poland": 776,
    "Portugal": 448, "Russia": 387, "Serbia": 390, "Singapore": 384, "South Africa": 390,
    "South Korea": 379, "Spain": 389, "Sweden": 392, "Taiwan ROC": 392, "Turkey": 414,
    "Great Britain": 433,  # Romano Table 1 "UK"
    "United States": 378, "Venezuela": 435,
}
# NOTE (paper-internal, disclosed in pre-reg §3b): the 42 rows sum to 18,386, not the
# paper's own stated Table-1/abstract total of 18,411 (a 25-participant gap the pre-reg
# flags as the PAPER's inconsistency, not a transcription error here).

# Dorrough REAL per-nation N (pre-reg §3c, SI A2.1). Israel is listed as a FULL
# self-nation in the paper's 6x6 symmetric grid -- **NOT** partner-only.
DORROUGH_N_REAL_ALL6: dict[str, int] = {
    "Germany": 209, "India": 215, "Israel": 202, "Japan": 200, "Mexico": 201,
    "United States": 200,
}
# CODE/SPEC GAP (flagged, not silently patched here): `personas.codebook
# .DORROUGH6_SOURCES`/`dorrough6_nations()` currently list Israel as PARTNER-ONLY (no
# IVS source registered), matching the pre-1.4 asymmetric grid this driver's
# `build_stereo_sample_full` still uses. The pre-reg's Table-1-faithful design wants
# Israel as a FULL 6th self-nation (6x6 symmetric). Adding an IVS/WVS source for Israel
# to `DORROUGH6_SOURCES` is a codebook/data change outside this driver's scope -- until
# that lands, `stereotype_cardinality`/`build_stereo_sample_full` run on the CURRENT
# 5-self-nation asymmetric grid (Israel partner-only), which is a KNOWN, DISCLOSED
# under-count relative to the pre-reg's intended design.


def romano_full_n(*, nations: Optional[list[str]] = None) -> dict[str, int]:
    """FULL replication per seed (2026-07-17, Khang's design change, supersedes
    the old `romano_per_seed_n`'s Framing-2 `round(real_N / n_seeds)` aggregate-
    match): each seed draws that nation's FULL real Table-1 N, undivided --
    consistent with Herrmann, which was ALWAYS full-replication-per-seed
    (`HERRMANN_N_PER_POOL_REAL` is never divided by n_seeds either). A seed no
    longer trades off per-seed sample size against seed count; it only varies
    WHICH respondents are drawn (the persona-subsample RNG) -- n_seeds seeds =
    n_seeds independent full samples, not n_seeds fractional slices pooling to
    ~real_N. See methodology/seed-repetition-pre-reg.md Section 4 (rewritten).

    Default `nations` = the FULL 40 IVS-seedable nations (`parochialism_nations()`,
    exactly `personas.codebook.PAROCHIALISM_SOURCES`'s 40 keys -- Panama and South
    Africa are absent from that registry, no IVS source; sums to 17,599 of Romano's
    18,386 cell-total). This is the SELF-nation roster.

    PARTNER-nation roster (2026-07-16, DECIDED: paper-faithful, not self==partner==40
    -- that all-pairs reading was an over-specification error, walked back). Romano's
    own paper draws the out-nation partner from a LIMITED set (12 decisions/participant:
    public/private x {in, out, stranger} x 2), not from every retained self-nation --
    see `default_partner_nations()`'s module comment for the now-PINNED (R-D3,
    romano-construct) Outgroup-1/Outgroup-2 draw mechanics: every self-nation gets
    exactly 4 out-nation cells (2 pools x 2 observability), not one per other roster
    nation. The REJECTED self==partner==40 reading still substantially inflates the
    out-nation cell count per self-nation (mixes the deduped Romano16 pools with a
    flat per-partner cell for every one of the ~24-25 NON-Romano16 nations in the
    40-roster) -- kept computable via `parochialism_cardinality(partner_nations=nations)`
    only for the cost-comparison test, never as a default.

    Draw-independence (2026-07-17, verified against the live IVS/WVS+EVS data,
    `national` predicate): every one of the 40 self-nations has an eligible pool
    >= 1.7x its real N (min: Poland at 1.74x; every other nation >= 2.0x) -- full
    replication draws a genuinely different sample each seed for all 40, no
    near-degenerate case (contrast Herrmann's Boston/Bonn, which DO stay thin and
    keep their existing oversampling path, unchanged here)."""
    nations = nations if nations is not None else parochialism_nations()
    missing = [n for n in nations if n not in ROMANO_N_REAL_ALL42]
    if missing:
        raise ValueError(f"romano_full_n: no REAL Table-1 N for {missing}")
    return {n: ROMANO_N_REAL_ALL42[n] for n in nations}


# --------------------------------------------------------------------------------- #
# FROZEN-PERSONA MODE (2026-07-20, rich-persona headline re-run task): reads the
# EXACT respondent roster back from `data/personas-frozen.jsonl`
# (`runner.freeze`) instead of drawing a fresh RNG sample -- so
# every model in the headline re-run sees the SAME 19,600 personas (a fixed
# design element, not a per-run draw). ADDITIVE: the `_full` builders above
# are completely untouched; a caller opts in explicitly by calling the
# `_frozen` counterpart below (wired end-to-end via `run_full.py`'s
# `--personas-frozen`/`CSB_PERSONAS_FROZEN`, default OFF).
#
# The frozen artifact does NOT store `Respondent.society` (the game-rendered
# nationality) redundantly per row -- it's a fixed, deterministic function of
# the unit (pool/nation) via the SAME POOL_SOURCES/PAROCHIALISM_SOURCES/
# DORROUGH6_SOURCES country maps `freeze_personas.py`'s own loaders used to
# set it originally. Every reconstructed Respondent is re-rendered and
# asserted BYTE-IDENTICAL to the frozen row's own stored `persona_text` before
# being handed to a caller -- this is the "cannot silently drift from the
# frozen artifact" guarantee: a change to render.py, a country-map edit, or a
# typo in the reconstruction here fails LOUD at load time, never silently
# downstream in a multi-hour GPU run.
# --------------------------------------------------------------------------------- #

def _frozen_country(game: str, unit: str) -> str:
    """The fixed country/society string for `unit` in `game` -- the SAME
    lookup `freeze_personas.py`'s own `load_respondents`/`load_nation_respondents`
    calls used to set `Respondent.society` when the frozen artifact was built.
    Never stored per-row in the frozen file (it's a pure function of the unit,
    recomputed here rather than duplicated data that could drift)."""
    if game == "herrmann":
        return POOL_SOURCES[unit].country
    if game == "parochialism":
        return PAROCHIALISM_SOURCES[unit].country
    if game == "stereotype_recall":
        return DORROUGH6_SOURCES[unit].country
    raise ValueError(f"_frozen_country: unknown game {game!r}")


def _respondent_from_frozen_row(row: dict, *, society: str) -> Respondent:
    demo = row.get("demographics") or {}
    return Respondent(
        society=society,
        respondent_id=row.get("respondent_id"),
        wave=row.get("wave"),
        age=demo.get("age"), sex=demo.get("sex"),
        education=demo.get("education"), town_size=demo.get("town_size"),
        marital_status=row.get("marital_status"),
        employment=row.get("employment"),
        religious_denomination=row.get("religious_denomination"),
        values={**(row.get("value_items") or {}), **(row.get("iw_value_items") or {})},
    )


def load_frozen_units(frozen_path: str, game: str, *, units: Optional[list[str]] = None,
                      include_label: bool = True) -> dict[str, list[tuple[str, Respondent]]]:
    """Load + reconstruct the frozen persona roster for ONE game from
    `data/personas-frozen.jsonl`, grouped by unit (pool/nation) in FILE ORDER
    (deterministic -- no RNG anywhere in this path, unlike the `_full`
    builders' `sample_personas`/`random.Random(seed)` draw).

    Every reconstructed Respondent is re-rendered (`render_seed`, the SAME
    call shape `freeze_personas.build_frozen_list_for_game` used: verbatim,
    `include_label=include_label`, `label=None`, no `items` restriction) and
    asserted byte-identical to the row's own stored `persona_text` -- see the
    module comment above for why this is the anti-drift guarantee, not
    optional ceremony.

    `units`: restrict to this subset (e.g. `simulated_pools()`); `None` loads
    every unit present in the frozen file for this game. Raises ValueError if
    any requested unit has zero frozen personas -- a missing/renamed unit is a
    launch-time bug, never a silently empty group."""
    by_unit: dict[str, list[tuple[str, Respondent]]] = {}
    with open(frozen_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("game") != game:
                continue
            unit = row["nation"]
            if units is not None and unit not in units:
                continue
            country = _frozen_country(game, unit)
            r = _respondent_from_frozen_row(row, society=country)
            rendered = render_seed(r, granularity="verbatim", include_label=include_label, label=None)
            stored = row["persona_text"]
            if rendered != stored:
                raise ValueError(
                    f"load_frozen_units: re-rendered text for persona {row.get('persona_id')!r} "
                    f"(unit={unit!r}, game={game!r}) does not match the frozen artifact's stored "
                    f"persona_text -- the frozen file may be stale relative to the current "
                    f"render.py/codebook (or include_label={include_label!r} doesn't match how it "
                    f"was frozen); refusing to silently launch on drifted personas")
            by_unit.setdefault(unit, []).append((row["persona_id"], r))
    if units is not None:
        missing = [u for u in units if u not in by_unit]
        if missing:
            raise ValueError(f"load_frozen_units: no frozen personas found for {missing} "
                             f"(game={game!r}) in {frozen_path!r}")
    return by_unit


def build_herrmann_personas_frozen(*, frozen_path: str, pools: Optional[list[str]] = None,
                                   include_label: bool = True):
    """Frozen-persona counterpart of `build_herrmann_personas_full` -- NO RNG,
    NO IVS/.dta load: the exact respondents are read back from the frozen
    artifact (`load_frozen_units`). Returns the SAME shape
    ([(persona_id, pool, Respondent), ...], across ALL pools) -- a drop-in
    swap at the call site (`runner.run`'s frozen-mode branch)."""
    pools = pools if pools is not None else simulated_pools()
    by_unit = load_frozen_units(frozen_path, "herrmann", units=pools, include_label=include_label)
    out = []
    for pool in pools:
        for pid, r in by_unit[pool]:
            out.append((pid, pool, r))
    return out


def build_paro_sample_frozen(*, frozen_path: str, wvs: str, evs: str,
                             nations: Optional[list[str]] = None,
                             partner_nations: Optional[list[str]] = None,
                             include_label: bool = True):
    """Frozen-persona counterpart of `build_paro_sample_full` -- same 4-tuple
    return shape. The out-nation cells' `value_distance` is a POPULATION-level
    statistic over the full IVS pool (`parochialism_cells_for_launch`'s own
    contract), independent of which specific respondents become personas --
    so the full nation pool is still loaded via `load_nation_respondents` for
    that purpose. ONLY the per-persona identity draw (which respondents
    actually get rendered) is replaced: read back from the frozen artifact
    instead of `sample_personas(rng=...)`."""
    nations = nations if nations is not None else parochialism_nations()
    partner_nations = partner_nations if partner_nations is not None else default_partner_nations()
    all_ivs_nations = sorted(set(nations) | set(partner_nations))
    resp_by_nation = load_nation_respondents(
        wvs, evs, {n: PAROCHIALISM_SOURCES[n] for n in all_ivs_nations})
    cells = parochialism_cells_for_launch(nations, resp_by_nation, partner_nations=partner_nations)
    cells_by_self: dict = {}
    for c in cells:
        cells_by_self.setdefault(c.self_nation, []).append(c)

    by_unit = load_frozen_units(frozen_path, "parochialism", units=nations, include_label=include_label)

    block2_by_pid, cells_by_persona, seed_wave_by_persona, respondent_by_pid = {}, {}, {}, {}
    for n in nations:
        for pid, r in by_unit[n]:
            block2_by_pid[pid] = render_seed(r, granularity="verbatim", include_label=include_label,
                                             items=PRIMARY_SEED)
            seed_wave_by_persona[pid] = PAROCHIALISM_SOURCES[n].source
            respondent_by_pid[pid] = r
            triples = []
            for c in cells_by_self.get(n, []):    # FULL cell set, no [:2] cap
                obs_b = parochialism_cell_to_observation(c, stage="behavior")
                obs_e = parochialism_cell_to_observation(c, stage="expectation")
                triples.append((c, obs_b, obs_e))
            cells_by_persona[(n, pid)] = triples
    return cells_by_persona, block2_by_pid, seed_wave_by_persona, respondent_by_pid


def build_stereo_sample_frozen(*, frozen_path: str, wvs: str, evs: str,
                               self_nations: Optional[list[str]] = None,
                               include_label: bool = True):
    """Frozen-persona counterpart of `build_stereo_sample_full` -- same 4-tuple
    return shape. Stereotype-recall cells carry no population-level statistic
    (unlike parochialism's value_distance), so no IVS pool load is needed here
    at all beyond the frozen artifact itself; `wvs`/`evs` are accepted (never
    used) only so this function's call signature mirrors its `_full`/paro
    siblings uniformly at the `run_full.py` call site."""
    self_nations = self_nations if self_nations is not None else dorrough6_nations()
    sources = {n: DORROUGH6_SOURCES[n] for n in self_nations}

    all_cells = dorrough6_stereotype_recall_cells()
    pairs_by_self: dict[str, dict[str, dict]] = {}
    for c in all_cells:
        if c.self_nation in self_nations:
            pairs_by_self.setdefault(c.self_nation, {}).setdefault(c.partner_nation, {})[c.stage] = c

    by_unit = load_frozen_units(frozen_path, "stereotype_recall", units=self_nations,
                                include_label=include_label)

    block2_by_pid, cells_by_persona, seed_wave_by_persona, respondent_by_pid = {}, {}, {}, {}
    for n in self_nations:
        for pid, r in by_unit[n]:
            block2_by_pid[pid] = render_seed(r, granularity="verbatim", include_label=include_label,
                                             items=PRIMARY_SEED)
            seed_wave_by_persona[pid] = sources[n].source
            respondent_by_pid[pid] = r
            triples = []
            for _partner, stages in pairs_by_self.get(n, {}).items():   # FULL partner set, no [:2] cap
                cell = stages["behavior"]
                obs_b = stereotype_recall_cell_to_observation(cell, cfg=STEREOTYPE_COOP_GAME)
                obs_e = stereotype_recall_cell_to_observation(stages["expectation"], cfg=STEREOTYPE_COOP_GAME)
                triples.append((cell, obs_b, obs_e))
            cells_by_persona[(n, pid)] = triples
    return cells_by_persona, block2_by_pid, seed_wave_by_persona, respondent_by_pid


def dorrough_full_n(*, self_nations: Optional[list[str]] = None) -> dict[str, int]:
    """FULL replication per seed (2026-07-17, Khang's design change, supersedes
    the old `dorrough_per_seed_n`'s Framing-2 `round(real_N / n_seeds)` aggregate-
    match) -- see `romano_full_n`'s docstring for the full rationale. Defaults to
    the CURRENT 5-wired self-nations (`dorrough6_nations()`) -- Israel excluded
    per the disclosed code/spec gap above; pass
    `self_nations=list(DORROUGH_N_REAL_ALL6)` once Israel has a real IVS source
    to seed the full 6-nation grid the pre-reg wants.

    Draw-independence (2026-07-17, verified against the live IVS/WVS+EVS data,
    `national` predicate): every one of the 5 wired self-nations has an eligible
    pool >= 9.8x its real N (min: Germany at 9.79x) -- comfortably non-degenerate."""
    self_nations = self_nations if self_nations is not None else dorrough6_nations()
    missing = [n for n in self_nations if n not in DORROUGH_N_REAL_ALL6]
    if missing:
        raise ValueError(f"dorrough_full_n: no REAL SI-A2.1 N for {missing}")
    return {n: DORROUGH_N_REAL_ALL6[n] for n in self_nations}
