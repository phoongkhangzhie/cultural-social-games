"""
Hermetic (no GPU, no IVS microdata) cardinality tests for the production full-scale
builders (`runner.design`). Asserts the FULL builders produce the design's
expected record count per game -- deterministic given the (grounded) design constants,
independent of the model / any real API call.

Design numbers asserted here trace to:
  * Herrmann: 14 pools x 17 groups/pool x 4 agents/group x 10 rounds x 2 conditions
    = 19040 -- `build_scores.py`'s own frozen `HFS_MIN_RECORDS` constant (the SAME
    number the existing landscape-completeness gate already uses).
  * Parochialism: DEFAULTS (2026-07-16, DECIDED, paper-faithful) -- self-nation
    roster = the retained 40 IVS-seedable nations (`parochialism_nations()`);
    partner-nation roster = the 15-nation STAND-IN (`default_partner_nations()`,
    flagged pending a Romano-SI faithfulness pass, NOT self==partner). Per
    self-nation: 8 in/unidentified cells + (14 or 15 out-nation partners,
    depending on whether self is itself in the 15-partner set) x 2 observability
    levels x 2 stages (behavior, expectation).
  * Stereotype-recall: 5 Dorrough self-nations (Israel receiver-only, confirmed
    matching wired code) x 20 personas/nation x 6 partner nations x 2 stages.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from runner.design import (
    herrmann_cardinality, parochialism_cardinality, stereotype_cardinality,
    parochialism_full_nations, default_partner_nations, N_PER_NATION,
    HERRMANN_N_PER_POOL_REAL, romano_full_n, dorrough_full_n,
)
from personas.codebook import dorrough6_nations, dorrough6_partner_nations
from games.coop_design import romano16_available_nations
from personas.codebook import parochialism_nations


def test_herrmann_cardinality_matches_build_scores_frozen_constant():
    # build_scores.py: N_POOLS=14, N_GROUPS_PER_POOL=17, N_PLAYERS=4, N_ROUNDS=10,
    # N_CONDITIONS=2 -> HFS_MIN_RECORDS=19040 (the same landscape-completeness gate).
    assert herrmann_cardinality() == 19040


def test_parochialism_partner_stand_in_roster_is_15_nations():
    partners = default_partner_nations()
    assert len(partners) == 15
    assert partners == romano16_available_nations(parochialism_nations())
    assert "Panama" not in partners   # no IVS source (disclosed gap, cooperation/design.py)


def test_parochialism_self_roster_defaults_to_retained_40():
    """2026-07-16 DECIDED: the default self-nation roster is the retained 40
    (`parochialism_nations()`, == `personas.codebook.PAROCHIALISM_SOURCES`'s
    40 keys), NOT the narrower 15-nation partner-stand-in set."""
    self_nations = parochialism_nations()
    assert len(self_nations) == 40
    assert set(default_partner_nations()) < set(self_nations)   # partner stand-in is a subset


def test_parochialism_cardinality_matches_hand_derivation():
    # R-D3 dedup fix (romano-construct, grounded in main text p.6, "Public vs.
    # private choices" verbatim: "participants made two outgroup decisions for
    # each observability level ... we split the outgroup treatment into two
    # sets of outgroup (Outgroup 1 ...; Outgroup 2 ...)"): every self-nation's
    # out-nation cells collapse to (at most) ONE representative cell per fixed
    # pool (Outgroup-1/Outgroup-2) actually present in the 15-partner-stand-in
    # roster, x 2 observability levels -- since the stand-in roster always has
    # members from BOTH pools (7 available in Outgroup-1 -- Panama missing --
    # + 8 in Outgroup-2), EVERY self-nation (whether or not it is itself one
    # of the 15) gets exactly 2 pools x 2 observability = 4 out-nation cells,
    # uniformly (self-membership only shrinks a pool's rendered size 8->7, not
    # the CELL COUNT).
    #   Cells/self-nation = 8 in/unidentified (N_IN_UNID_REPLICATES=4 x 2 identity
    #   levels) + 4 out-nation (deduped) = 12 cells, uniform across all 40.
    #   records = 20 personas/nation x 2 stages x (40 * 12) = 40 * 480 = 19200
    expected = N_PER_NATION * 2 * (40 * 12)
    assert expected == 19200
    assert parochialism_cardinality() == expected


def test_parochialism_self_eq_partner_40_is_rejected_but_computable():
    """2026-07-16: Khang explicitly REJECTED self==partner==40 (all-pairs) as an
    over-specification error -- Romano's real design draws the out-nation partner
    from a LIMITED set, not from every retained self-nation. This function can still
    COMPUTE that (rejected) reading via an explicit `partner_nations=nations`
    override, for exactly this cost-comparison -- it is never the default and this
    test asserts it stays substantially (>1.8x) larger than the paper-faithful
    default, i.e. the two are NOT interchangeable."""
    self40 = parochialism_nations()
    table = {n: 80 for n in self40}   # uniform stand-in N for a pure structural comparison
    faithful = parochialism_cardinality(nations=self40, n_per_nation=table)   # default partner=15
    rejected_40x40 = parochialism_cardinality(nations=self40, partner_nations=self40, n_per_nation=table)
    assert rejected_40x40 > 1.8 * faithful


def test_stereotype_recall_cardinality_matches_hand_derivation():
    self_nations = dorrough6_nations()
    partner_nations = dorrough6_partner_nations()
    assert len(self_nations) == 5
    assert len(partner_nations) == 6
    # records = 5 self-nations x 20 personas/nation x 6 partners x 2 stages
    # (Israel receiver-only, confirmed 2026-07-16 matching the wired code)
    expected = 5 * N_PER_NATION * 6 * 2
    assert expected == 1200
    assert stereotype_cardinality() == expected


def test_full_sweep_per_model_total_record_count():
    total = herrmann_cardinality() + parochialism_cardinality() + stereotype_cardinality()
    # R-D3 dedup fix: parochialism dropped from 59600 -> 19200 (see
    # test_parochialism_cardinality_matches_hand_derivation).
    assert total == 19040 + 19200 + 1200 == 39440


def test_per_model_total_formula_scales_with_seeds_and_n_per_nation():
    """Records/model = per-seed-design-cardinality x n_seeds. This test only asserts
    the FORMULA is correct (linear in n_per_nation and in n_seeds) using the
    placeholder N_PER_NATION=20 -- the REAL per-nation table (`romano_per_seed_n`)
    is non-uniform and tested separately."""
    n_per_nation = 20
    n_seeds = 5
    per_seed_total = (
        herrmann_cardinality()
        + parochialism_cardinality(n_per_nation=n_per_nation)
        + stereotype_cardinality(n_per_nation=n_per_nation)
    )
    # R-D3 dedup fix: parochialism dropped from 59600 -> 19200/seed, so the
    # per-seed total drops from 79840 -> 39440 (see
    # test_full_sweep_per_model_total_record_count).
    assert per_seed_total == 39440
    assert per_seed_total * n_seeds == 197200

    # Doubling n_per_nation doubles ONLY the two cooperation games' contribution
    # (Herrmann's persona/group count is independent of n_per_nation).
    doubled = (
        herrmann_cardinality()
        + parochialism_cardinality(n_per_nation=2 * n_per_nation)
        + stereotype_cardinality(n_per_nation=2 * n_per_nation)
    )
    assert doubled == herrmann_cardinality() + 2 * (per_seed_total - herrmann_cardinality())


def test_n_per_nation_config_table_matches_uniform_scalar_equivalent():
    """A per-nation dict table with every nation set to the SAME N must reproduce
    the uniform-scalar result exactly -- proves the config-table path (pending the
    researcher's real non-uniform SI/SOM numbers) is equivalent to today's
    placeholder, not a silent behavior change."""
    nations = parochialism_nations()
    uniform_table = {n: N_PER_NATION for n in nations}
    assert parochialism_cardinality(n_per_nation=uniform_table) == parochialism_cardinality()


def test_n_per_nation_config_table_honors_non_uniform_values():
    nations = parochialism_nations()
    table = {n: N_PER_NATION for n in nations}
    table[nations[0]] += 10   # bump ONE nation's N
    bumped = parochialism_cardinality(n_per_nation=table)
    assert bumped > parochialism_cardinality()


def test_n_per_nation_config_table_fails_loud_on_missing_entry():
    import pytest
    nations = parochialism_nations()
    incomplete = {n: N_PER_NATION for n in nations[:-1]}   # missing the last nation
    with pytest.raises(ValueError, match="missing entries"):
        parochialism_cardinality(n_per_nation=incomplete)


def test_herrmann_n_per_pool_config_table_honors_non_uniform_values():
    from personas.codebook import simulated_pools
    pools = simulated_pools()
    table = {p: 68 for p in pools}
    table[pools[0]] = 68 + 4   # +1 group for one pool
    bumped = herrmann_cardinality(n_per_pool=table)
    assert bumped == herrmann_cardinality() + (4 * 10 * 2)   # +1 group x 4 agents x 10 rounds x 2 conditions


def test_romano_retained_self_roster_is_40_nations_sum_17599():
    """personas.codebook.PAROCHIALISM_SOURCES has exactly 40 keys (Panama AND
    South Africa absent -- no IVS source for either). Sum of the 40 real per-nation
    Ns (methodology/seed-repetition-pre-reg.md Table 1) must equal 17599 = 18386
    (42-nation cell-sum) - 397 (Panama) - 390 (South Africa) -- ground-truth
    cross-check against the coordinator-relayed correction."""
    from personas.codebook import parochialism_nations
    from runner.design import ROMANO_N_REAL_ALL42
    self40 = parochialism_nations()
    assert len(self40) == 40
    assert sum(ROMANO_N_REAL_ALL42[n] for n in self40) == 17599


# --------------------------------------------------------------------------------- #
# FULL REPLICATION PER SEED (2026-07-17, Khang's design change): the coop games now
# get the FULL real per-nation N per seed (romano_full_n/dorrough_full_n, undivided),
# matching Herrmann's own always-full-replication behavior (HERRMANN_N_PER_POOL_REAL).
# n_seeds dropped 5 -> 3. These tests assert the REAL launch-default per-seed
# cardinality (production tables), not the uniform N_PER_NATION=20 placeholder
# exercised by the tests above.
# --------------------------------------------------------------------------------- #

def test_parochialism_full_replication_cardinality_per_seed():
    """One seed, real (undivided) Romano N per nation: 422,376 records/seed --
    computed from parochialism_cardinality(n_per_nation=romano_full_n()), which
    is `sum_n(real_N[n] * 12 cells * 2 stages)` over the 40 self-nations."""
    n_per_nation = romano_full_n()
    assert n_per_nation["Germany"] == 391   # undivided (was 78 under the old /5 Framing-2)
    card = parochialism_cardinality(n_per_nation=n_per_nation)
    assert card == 422376


def test_stereotype_full_replication_cardinality_per_seed():
    """One seed, real (undivided) Dorrough N per self-nation: 12,300 records/seed."""
    n_per_nation = dorrough_full_n()
    assert n_per_nation["Germany"] == 209   # undivided (was 42 under the old /5 Framing-2)
    card = stereotype_cardinality(n_per_nation=n_per_nation)
    assert card == 12300


def test_herrmann_full_replication_cardinality_per_seed_unchanged():
    """Herrmann was ALWAYS full-replication-per-seed (never divided by n_seeds) --
    unaffected by this design change. 976 subjects x 10 rounds x 2 conditions
    = 19520 records/seed (frozen-14, real per-pool N -- matches the checkpoint-
    vs-records reconciliation: this IS the authoritative per-seed count)."""
    assert herrmann_cardinality(n_per_pool=HERRMANN_N_PER_POOL_REAL) == 19520


def test_full_sweep_real_launch_default_per_seed_and_per_model_total_seed0_only():
    """The authoritative real-launch-default records/seed across all 3 games,
    and the per-model total at the seed-0-ONLY default (2026-07-20, Khang: seeds
    1-2 DROPPED; superseded the 2026-07-17 n_seeds=3 default)."""
    herrmann = herrmann_cardinality(n_per_pool=HERRMANN_N_PER_POOL_REAL)
    paro = parochialism_cardinality(n_per_nation=romano_full_n())
    stereo = stereotype_cardinality(n_per_nation=dorrough_full_n())
    per_seed_total = herrmann + paro + stereo
    assert (herrmann, paro, stereo) == (19520, 422376, 12300)
    assert per_seed_total == 454196

    # seed-0-ONLY is the launch default -> per-model total == the per-seed total
    assert per_seed_total * 1 == 454196
    # multi-seed remains available via --seeds (e.g. the old frozen 3-seed total):
    assert per_seed_total * 3 == 1362588
