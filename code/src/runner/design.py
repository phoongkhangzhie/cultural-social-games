"""The full design: which personas play which cells, in every game.

Builds the persona roster per pool or nation and the design cells each persona
faces -- partner identity and observability for PCG, the six sender-receiver
pairings for CSG, the fixed groups and ten rounds for PGGP -- at the scale the
paper reports rather than a reduced one.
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
from games.coop_design import STEREOTYPE_COOP_GAME
from personas.build import build_personas

NTable = Union[int, dict]

# ---- uniform default N tables ---- #
N_PER_NATION = 20            # --n-per-nation default, uniform across nations.
HERRMANN_N_PER_POOL = 68     # 17 groups x 4 agents/group, Bruhin scale; oversampled
                             # per-pool where the eligible stratum is smaller.
HERRMANN_N_ROUNDS = 10 # N periods; P periods use the same n_rounds
                             # (both N and P run on the same personas).


def _resolve_n_table(n: NTable, keys: list[str], label: str) -> dict[str, int]:
    """`n`: an int (uniform across every key) or a dict (a per-nation/per-city
    table). A dict MUST cover every key in `keys` -- raises ValueError rather than
    silently defaulting the missing entries."""
    if isinstance(n, dict):
        missing = [k for k in keys if k not in n]
        if missing:
            raise ValueError(f"{label} config table missing entries for {missing} -- "
                             f"every roster key must have an explicit N (no silent default)")
        return {k: n[k] for k in keys}
    return {k: n for k in keys}


def parochialism_full_nations() -> list[str]:
    """The 15 of the 16 Romano-fixed nations that have an IVS source (the paper
    names 16; Panama has none). This is the partner-nation set
    (`default_partner_nations()` below), NOT the self-nation roster, which is the
    fuller 40 (`parochialism_nations()`)."""
    return romano16_available_nations(parochialism_nations())


# --------------------------------------------------------------------------------- #
# PAROCHIALISM PARTNER SCHEME
#
# Romano's per-participant design draws the out-nation partner from a LIMITED set
# (12 decisions total: public/private x {in, out, stranger} x 2), not from every
# other retained self-nation. Main text p.6 ("Public vs. private choices"): "Since
# participants made two outgroup decisions for each observability level, we split
# the outgroup treatment into two sets of outgroup (Outgroup 1 = ...; Outgroup 2 =
# ...)". A subject makes EXACTLY ONE outgroup decision drawn from Outgroup-1 and
# ONE from Outgroup-2, per observability level.
#
# `default_partner_nations()` returns the FLAT 15-available roster below;
# `games.coop_design.parochialism_cells` does the Outgroup-1/Outgroup-2 SPLIT
# INTERNALLY: any partner_nations entry that is one of `ROMANO16_NATIONS` collapses
# to (at most) one representative cell per pool actually present, self excluded
# from its OWN pool when self is itself one of the 16. BOTH pools are drawn
# regardless of self's own membership -- membership only shrinks a pool's rendered
# SIZE (8->7), never which pools are drawn. See
# `games.coop_design.parochialism_cells`'s own docstring for the full mechanics.
# --------------------------------------------------------------------------------- #
def default_partner_nations() -> list[str]:
    """The out-nation partner roster: the flat 15 Romano-fixed, IVS-available
    nations (`parochialism_full_nations()`). See the module-level PAROCHIALISM
    PARTNER SCHEME comment above for the draw mechanics."""
    return parochialism_full_nations()


def build_herrmann_personas_full(*, wvs: str, evs: str, seed: int,
                                 n_per_pool: NTable = HERRMANN_N_PER_POOL,
                                 pools: Optional[list[str]] = None,
                                 include_label: bool = True):
    """[(persona_id, pool, Respondent), ...] across ALL pools, honoring a PER-POOL N
    table (`build_personas`'s own `n_per_pool` is a single scalar shared across every
    pool it's given -- `personas.build` -- so a non-uniform table needs one call per
    pool, concatenated here).

    `seed` is threaded into `build_personas(rng=...)`, so the same seed re-draws the
    same persona set. One shared `random.Random(seed)` is used across all pools (not
    one per pool), so the draw for pool N is not perturbed by adding or removing a
    pool before it in the `pools` list.

    `include_label` is NOT wired into the Respondent draw here: this builder returns
    raw `[(persona_id, pool, Respondent), ...]` tuples and never calls `render_seed`
    itself -- rendering happens downstream in `games.herrmann.HerrmannGame` via
    `games.pgg_environment.build_fixed_groups`. `run_herrmann_full` threads the same
    value into `HerrmannGame(..., include_label=...)`."""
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
    """Full-scale parochialism cell/persona build; `n_per_nation` honors a per-nation
    config table. Returns
    {(self_nation, pid): [(cell, obs_b, obs_e), ...]}, {pid: block2}, {pid: seed_wave},
    {pid: Respondent}.

    `nations` (self) defaults to `parochialism_nations()` -- the 40 IVS-seedable
    nations (`personas.codebook.PAROCHIALISM_SOURCES`'s 40 keys). `partner_nations`
    (out-nation draw) defaults to `default_partner_nations()`; the Outgroup-1/
    Outgroup-2 draw mechanics live inside `games.coop_design.parochialism_cells`
    itself -- see the module-level PAROCHIALISM PARTNER SCHEME comment above.

    Personas are sampled with the `national` predicate (the FULL national IVS pool,
    no age/education filter), not `student_like`: Romano et al. 2021 main text p.6
    ("Participants") states the sample was "recruited online through the Harris
    panel... Participants were stratified by age, gender, and income" -- i.e.
    population-representative, not a student subject pool."""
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
            # small-cell fallback: fill with replacement rather than under-drawing.
            drawn, report = sample_personas(resp_by_nation[n], n_target,
                                            predicate=national, rng=rng, oversample=True)
        for i, r in enumerate(drawn):
            pid = f"paro_{n}_{i}"
            # label=None -> the congruent self-nation cue (see
            # `personas.render.render_seed`). Romano's ingroup construct ("a partner
            # from the same nation as you", main p.6) and the out-nation "countries
            # other than your own" framing (`games.coop_prompt._partner_clause`)
            # resolve only if the persona is told its own nationality.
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
    """Full-scale stereotype-recall cell/persona build; `n_per_nation` honors a
    per-nation config table. Same 4-tuple return shape as `build_paro_sample_full`.

    Personas are sampled with the `national` predicate, not `student_like`:
    Dorrough & Glockner (2016) SI Section A2.1 (p.4) states verbatim: "Participant
    groups were representative for the population of the respective countries in
    terms of age and gender."""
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
            # label=None -> the congruent self-nation cue (see
            # `personas.render.render_seed`), as in `build_paro_sample_full` above.
            # `_SYMMETRIC_INFO_CLAUSE_DORROUGH` ("this interaction partner receives
            # the same information about you", SI p.19) goes into the stereo prompt,
            # and Dorrough & Glockner main p.10837 states nationality knowledge was
            # symmetric ("both players were informed of the other player's
            # nationality; knowledge was symmetric").
            block2_by_pid[pid] = render_seed(r, granularity="verbatim", include_label=include_label,
                                             items=PRIMARY_SEED)
            seed_wave_by_persona[pid] = sources[n].source
            respondent_by_pid[pid] = r
            triples = []
            for _partner, stages in pairs_by_self.get(n, {}).items():   # FULL partner set, no [:2] cap
                cell = stages["behavior"]
                # Dorrough & Glockner (2016)'s game is a 0-100-in-steps-of-10
                # endowment (SI Section D item 3, "an initial endowment of one US
                # dollar", rescaled to this harness's 0-100-cent native instrument,
                # `STEREOTYPE_COOP_GAME`). Without `cfg=`, `obs.my_endowment` would
                # default to `DEFAULT_COOP_GAME.endowment` (10, the Romano scale).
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
    """records = sum_pool( (n_per_pool[pool] // n_players) groups * n_players agents)
    * n_rounds * n_conditions. With the uniform 68/pool default and 14 pools this
    comes to 19,040 records."""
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

    Defaults: `nations` (self) = the 40 IVS-seedable nations
    (`parochialism_nations()`); `partner_nations` = the 15-nation out-nation roster
    (`default_partner_nations()`). Passing `partner_nations=nations` instead
    computes the self==partner==40 all-pairs count."""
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
# REAL per-pool / per-nation subject counts, as published: SOM Table S8 p.31
# [Herrmann], Table 1 p.3 [Romano], SI A2.1 p.4 [Dorrough]. These are not the
# module defaults -- a driver opts in via `--n-per-pool-table` /
# `--n-per-nation-table`, or by importing these dicts directly.
# --------------------------------------------------------------------------------- #

# Herrmann per-pool REAL subject counts (Table S8 / 10 periods). Keys match
# `personas.codebook.simulated_pools()` spelling exactly.
HERRMANN_N_PER_POOL_REAL: dict[str, int] = {
    "Boston": 56, "Nottingham": 56, "Copenhagen": 68, "Bonn": 60, "Zurich": 48,
    "St. Gallen": 96, "Minsk": 68, "Dnipropetrovs'k": 44, "Samara": 152, "Athens": 44,
    "Istanbul": 64, "Seoul": 84, "Chengdu": 96, "Melbourne": 40,
}
# 976 subjects / 244 groups total.

# Romano REAL per-nation N (Table 1) -- all 42 nations the paper reports. Only the
# 15 Romano16-available nations (`parochialism_full_nations()`) are IVS-seedable
# here; Panama has no IVS source.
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
# The 42 rows sum to 18,386, not the paper's own stated Table-1 and abstract total
# of 18,411; the 25-participant gap is an inconsistency in the paper itself.

# Dorrough REAL per-nation N (SI A2.1). The paper's grid is a 6x6 symmetric one,
# in which Israel is a full self-nation.
DORROUGH_N_REAL_ALL6: dict[str, int] = {
    "Germany": 209, "India": 215, "Israel": 202, "Japan": 200, "Mexico": 201,
    "United States": 200,
}
# `personas.codebook.DORROUGH6_SOURCES` / `dorrough6_nations()` list Israel as
# partner-only (no IVS source registered), so `stereotype_cardinality` and
# `build_stereo_sample_full` run on a 5-self-nation asymmetric grid -- an
# under-count relative to the paper's 6x6 design.


def romano_full_n(*, nations: Optional[list[str]] = None) -> dict[str, int]:
    """Full replication per seed: each seed draws that nation's FULL real Table-1 N,
    undivided, as Herrmann does (`HERRMANN_N_PER_POOL_REAL` is never divided by
    n_seeds either). A seed varies only WHICH respondents are drawn (the
    persona-subsample RNG), so n_seeds seeds give n_seeds independent full samples
    rather than fractional slices pooling to ~real_N.

    Default `nations` = the 40 IVS-seedable nations (`parochialism_nations()`,
    exactly `personas.codebook.PAROCHIALISM_SOURCES`'s 40 keys -- Panama and South
    Africa have no IVS source; the 40 sum to 17,599 of Romano's 18,386 cell-total).
    This is the SELF-nation roster.

    For the PARTNER-nation roster see `default_partner_nations()` and the
    module-level PAROCHIALISM PARTNER SCHEME comment: every self-nation gets exactly
    4 out-nation cells (2 pools x 2 observability), not one per other roster nation.
    `parochialism_cardinality(partner_nations=nations)` computes the
    self==partner==40 all-pairs count instead."""
    nations = nations if nations is not None else parochialism_nations()
    missing = [n for n in nations if n not in ROMANO_N_REAL_ALL42]
    if missing:
        raise ValueError(f"romano_full_n: no REAL Table-1 N for {missing}")
    return {n: ROMANO_N_REAL_ALL42[n] for n in nations}


# --------------------------------------------------------------------------------- #
# FROZEN-PERSONA MODE: reads the exact respondent roster back from
# `data/personas-frozen.jsonl` (`runner.freeze`) instead of drawing a fresh RNG
# sample, so every model sees the SAME 19,600 personas. A caller opts in by
# calling the `_frozen` counterpart below (wired through `runner.run`'s
# `--personas-frozen`/`CSB_PERSONAS_FROZEN`, default OFF).
#
# The frozen artifact does NOT store `Respondent.society` (the game-rendered
# nationality) per row -- it is a deterministic function of the unit
# (pool/nation) via the POOL_SOURCES/PAROCHIALISM_SOURCES/DORROUGH6_SOURCES
# country maps, recomputed on load. Every reconstructed Respondent is
# re-rendered and asserted BYTE-IDENTICAL to the frozen row's own stored
# `persona_text`: a change to render.py, a country-map edit, or a typo in the
# reconstruction fails LOUD at load time rather than silently downstream.
# --------------------------------------------------------------------------------- #

def _frozen_country(game: str, unit: str) -> str:
    """The fixed country/society string for `unit` in `game` -- the same lookup
    `runner.freeze`'s loaders apply to set `Respondent.society`. Not stored
    per-row in the frozen file; it is a pure function of the unit, recomputed
    here."""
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

    Every reconstructed Respondent is re-rendered (`render_seed`, the same call
    shape `runner.freeze.build_frozen_list_for_game` uses: verbatim,
    `include_label=include_label`, `label=None`, no `items` restriction) and
    asserted byte-identical to the row's own stored `persona_text`.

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
    """Frozen-persona counterpart of `build_herrmann_personas_full` -- no RNG and
    no IVS/.dta load: the exact respondents are read back from the frozen artifact
    (`load_frozen_units`). Same return shape
    ([(persona_id, pool, Respondent), ...], across ALL pools)."""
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
    that purpose. Only the per-persona identity draw (which respondents actually
    get rendered) comes from the frozen artifact rather than
    `sample_personas(rng=...)`."""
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
    siblings uniformly at the `runner.run` call site."""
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
    """Full replication per seed, as `romano_full_n` does. Defaults to the 5 wired
    self-nations (`dorrough6_nations()`), which exclude Israel; pass
    `self_nations=list(DORROUGH_N_REAL_ALL6)` to cover the full 6-nation grid."""
    self_nations = self_nations if self_nations is not None else dorrough6_nations()
    missing = [n for n in self_nations if n not in DORROUGH_N_REAL_ALL6]
    if missing:
        raise ValueError(f"dorrough_full_n: no REAL SI-A2.1 N for {missing}")
    return {n: DORROUGH_N_REAL_ALL6[n] for n in self_nations}
