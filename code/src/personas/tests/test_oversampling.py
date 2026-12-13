"""Tests for the oversampling mode in sample_personas.

Covers the two correctness properties that matter for the HFS pool extension:

  1. Seed-extension guarantee: the first n_available elements of an oversampled draw
     are byte-identical to the replace=False draw (same Respondent objects, same order).
     This is what the brief calls "byte-identity of the first N agents."

  2. RNG non-consumption for the prefix: the rng state AFTER an oversample draw with
     n > n_available has advanced ONLY by the (n - n_available) extra draws, not by
     the n_available prefix (which is taken deterministically as eligible[:]).

  3. No-duplicate-groups constraint: build_extension_groups raises loudly when it
     cannot find a non-duplicating partition within the retry budget.

All tests are hermetic (no IVS data, no API key).
"""
from __future__ import annotations

import random

import pytest

from personas.respondent import Respondent
from personas.sampling import sample_personas, student_like


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _pool(n: int, society: str = "TestCity") -> list[Respondent]:
    """Synthetic respondent pool: n student-like respondents with distinct values."""
    return [
        Respondent(society=society, age=22, education="higher",
                   values={"just_taxes": (i % 10) + 1, "generalized_trust": (i % 2) + 1})
        for i in range(n)
    ]


# --------------------------------------------------------------------------- #
# 1. Seed-extension: first n_available elements are byte-identical
# --------------------------------------------------------------------------- #

def test_oversample_prefix_byte_identical_to_replace_false():
    """First n_available elements of oversample draw == eligible[:] from replace=False."""
    pool = _pool(10)
    n_request = 20  # > pool size

    # Replace=False: capped at pool size (eligible[:])
    drawn_old, rep_old = sample_personas(pool, n_request, predicate=student_like,
                                         rng=random.Random(42), replace=False)
    assert rep_old.n_drawn == 10  # capped

    # Oversample: extends to 20
    drawn_new, rep_new = sample_personas(pool, n_request, predicate=student_like,
                                          rng=random.Random(42), oversample=True)
    assert rep_new.n_drawn == 20

    # First 10 must be the SAME objects (byte-identical in order)
    assert drawn_new[:10] == drawn_old, (
        "Oversample prefix does not match replace=False draw — seed-extension violated."
    )


def test_oversample_prefix_is_full_eligible_slice():
    """The prefix is eligible[:] in load order — NOT shuffled or sampled."""
    pool = _pool(8)
    eligible = [r for r in pool if student_like(r)]  # all 8

    drawn, rep = sample_personas(pool, 16, predicate=student_like,
                                  rng=random.Random(0), oversample=True)
    assert drawn[:8] == eligible, "Prefix is not eligible[:] in load order."


def test_oversample_extras_are_from_eligible():
    """Every extra element in the oversampled draw is a member of the eligible pool."""
    pool = _pool(5)
    eligible = [r for r in pool if student_like(r)]

    drawn, rep = sample_personas(pool, 12, predicate=student_like,
                                  rng=random.Random(7), oversample=True)
    extras = drawn[5:]  # indices 5..11 are the extras
    assert len(extras) == 7
    for r in extras:
        assert r in eligible, f"Extra respondent not in eligible pool: {r}"


def test_oversample_n_drawn_equals_n():
    """When oversampling, n_drawn == n (the full requested count)."""
    pool = _pool(6)
    _, rep = sample_personas(pool, 15, predicate=student_like,
                              rng=random.Random(1), oversample=True)
    assert rep.n_drawn == 15
    assert rep.n_available == 6


# --------------------------------------------------------------------------- #
# 2. RNG non-consumption for the eligible[:] prefix
# --------------------------------------------------------------------------- #

def test_oversample_rng_only_consumed_for_extras():
    """Oversampling consumes exactly (n - n_available) rng draws for the extras.

    We verify this by running two RNG instances in lock-step: one used for the
    oversample prefix (should not advance), and one for the extras (advances by
    n - n_available).  After the call, the first rng should be at the same state
    as before the call (it was not touched for the prefix).
    """
    pool = _pool(6)
    n_available = 6
    n_request = 10
    n_extras = n_request - n_available  # 4

    # Snapshot rng state before the oversample call.
    rng = random.Random(99)
    state_before = rng.getstate()

    drawn, rep = sample_personas(pool, n_request, predicate=student_like,
                                  rng=rng, oversample=True)

    # Advance a FRESH rng by n_extras steps from the same initial state.
    rng_ref = random.Random(99)
    rng_ref.setstate(state_before)
    for _ in range(n_extras):
        rng_ref.choice(pool)  # choice() consumes one rng call

    # The two rng objects should now be in the same state (both advanced by n_extras).
    assert rng.getstate() == rng_ref.getstate(), (
        "RNG state mismatch — oversample consumed a different number of draws than expected."
    )


def test_replace_false_no_rng_consumption_when_all_eligible():
    """replace=False with n >= n_available does not consume the rng (eligible[:] path)."""
    pool = _pool(5)
    rng = random.Random(7)
    state_before = rng.getstate()

    sample_personas(pool, 20, predicate=student_like, rng=rng, replace=False)

    assert rng.getstate() == state_before, (
        "replace=False consumed rng for the eligible[:] path — rng contract violated."
    )


def test_oversample_rng_not_consumed_for_prefix():
    """Oversampling does NOT consume rng for the first n_available elements."""
    pool = _pool(4)
    n_available = 4
    n_extras = 3

    rng = random.Random(13)
    state_before = rng.getstate()

    sample_personas(pool, n_available + n_extras, predicate=student_like,
                    rng=rng, oversample=True)

    # Advance a reference rng by only n_extras (not n_available + n_extras).
    rng_ref = random.Random(13)
    rng_ref.setstate(state_before)
    eligible = [r for r in pool if student_like(r)]
    for _ in range(n_extras):
        rng_ref.choice(eligible)

    assert rng.getstate() == rng_ref.getstate(), (
        "Oversample prefix consumed rng — seed-extension contract violated."
    )


# --------------------------------------------------------------------------- #
# 3. No-duplicate-groups constraint
# --------------------------------------------------------------------------- #

def test_build_extension_groups_raises_on_impossible_dedup():
    """build_extension_groups raises RuntimeError when dedup cannot be satisfied."""
    # Import here to avoid hard dependency on herrmann at module load time.
    pytest.importorskip("games.pgg_extend_pools", reason="games.pgg_extend_pools required for group dedup test")
    from games.pgg_extend_pools import build_extension_groups, extract_group_compositions
    from games.pgg_design import DEFAULT_GAME

    # Create a tiny pool: exactly 4 respondents → only one possible group of 4.
    pool = _pool(4, society="TinyCity")
    personas = [("TC-0", "TinyCity", pool[0]),
                ("TC-1", "TinyCity", pool[1]),
                ("TC-2", "TinyCity", pool[2]),
                ("TC-3", "TinyCity", pool[3])]
    # The only possible group composition — mark it as "existing."
    existing = {"TinyCity-g0": frozenset({"TC-0", "TC-1", "TC-2", "TC-3"})}

    with pytest.raises(RuntimeError, match="non-duplicating group partition"):
        build_extension_groups(
            personas, "TinyCity", existing,
            n_groups_target=1, cfg=DEFAULT_GAME, rng=random.Random(0),
            max_retries=5,
        )


def test_build_extension_groups_accepts_valid_partition():
    """build_extension_groups succeeds when non-duplicating groups exist."""
    pytest.importorskip("games.pgg_extend_pools", reason="games.pgg_extend_pools required for group dedup test")
    from games.pgg_extend_pools import build_extension_groups
    from games.pgg_design import DEFAULT_GAME

    # 8 respondents → 2 groups of 4.  No existing compositions → any partition valid.
    pool = _pool(8, society="City2")
    personas = [(f"C2-{i}", "City2", pool[i]) for i in range(8)]
    existing = {}  # no existing groups

    groups = build_extension_groups(
        personas, "City2", existing,
        n_groups_target=2, cfg=DEFAULT_GAME, rng=random.Random(5),
    )
    assert len(groups) == 2
    # All agent IDs are unique across groups.
    all_agents = [a.persona_id for g in groups for a in g.agents]
    assert len(all_agents) == len(set(all_agents)), "Duplicate agent in groups — logic error."


# --------------------------------------------------------------------------- #
# 4. Warnings and report integrity
# --------------------------------------------------------------------------- #

def test_oversample_warning_in_report():
    """An oversampling warning is included in the report."""
    pool = _pool(5)
    _, rep = sample_personas(pool, 10, predicate=student_like,
                              rng=random.Random(0), oversample=True)
    assert any("oversampling" in w.lower() for w in rep.warnings), (
        f"Expected oversampling warning, got: {rep.warnings}"
    )


def test_oversample_not_triggered_when_n_le_available():
    """When n <= n_available, oversample=True behaves like replace=False (rng.sample)."""
    pool = _pool(20)
    drawn, rep = sample_personas(pool, 10, predicate=student_like,
                                  rng=random.Random(42), oversample=True)
    assert rep.n_drawn == 10
    assert rep.n_available == 20
    assert not any("oversampling" in w.lower() for w in rep.warnings), (
        "Oversampling warning fired when n <= n_available — should not happen."
    )


def test_report_n_available_reflects_stratum_not_drawn():
    """n_available in the report is the eligible stratum size, not n_drawn."""
    pool = _pool(7)
    _, rep = sample_personas(pool, 20, predicate=student_like,
                              rng=random.Random(0), oversample=True)
    assert rep.n_available == 7   # stratum size
    assert rep.n_drawn == 20      # oversampled total
    assert rep.n_requested == 20


# --------------------------------------------------------------------------- #
# Slow / integration guard (skipped when IVS data absent)
# --------------------------------------------------------------------------- #

import os as _os
# Code layout: this file is at code/src/personas/tests/; IVS data is at repo-root
# data/ivs/ (post-backfill D-DATA: moved from code/data/ivs/ to repo-root data/ivs/).
_REPO_ROOT = _os.path.normpath(
    _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..", "..")
)
_IVS_WVS = _os.path.join(_REPO_ROOT, "data", "ivs", "Trends_VS_1981_2022_Stata_v4_1.dta")
_IVS_EVS = _os.path.join(_REPO_ROOT, "data", "ivs", "ZA7503_v3-0-0.dta")
_IVS_AVAILABLE = _os.path.isfile(_IVS_WVS) and _os.path.isfile(_IVS_EVS)


@pytest.mark.skipif(not _IVS_AVAILABLE, reason="IVS data not present in this checkout")
@pytest.mark.slow
def test_boston_bonn_oversample_prefix_matches_original_draw():
    """Integration: first N drawn respondents from oversample == original replace=False draw.

    Verifies the seed-extension guarantee against the REAL IVS data for the two
    under-powered pools identified in the HFS validity fix.

    Both Boston and Bonn trigger the age<=35 relaxation (age<=30 cells: 14 and 29
    respectively, well below the 64-agent target).  The relevant stratum is age<=35,
    higher education (the predicate actually used by _build_real_personas after fallback).

    Verified ground truth (IVS Trends_VS_1981_2022 + ZA7503):
      - Boston: 34 eligible at age<=35; oversampled to 64 (30 extras); 16 groups
      - Bonn:   48 eligible at age<=35; oversampled to 64 (16 extras); 16 groups
    """
    from personas.load_ivs import load_respondents
    from personas.sampling import sample_personas

    def student_like_35(r):
        """Relaxed stratum used by _build_real_personas after small-cell fallback."""
        return (r.age is not None and r.education is not None
                and r.age <= 35 and r.education in ("higher",))

    respondents = load_respondents(_IVS_WVS, _IVS_EVS, pools=["Boston", "Bonn"])

    for city in ("Boston", "Bonn"):
        pool_rs = respondents[city]
        eligible_35 = [r for r in pool_rs if student_like_35(r)]
        n_avail = len(eligible_35)

        # Old path: replace=False, n=70 → eligible[:] (no rng consumed)
        drawn_old, _ = sample_personas(pool_rs, 70, predicate=student_like_35,
                                        rng=random.Random(0), replace=False)

        # New path: oversample=True, n=64 → eligible[:n_avail] + extras
        drawn_new, rep_new = sample_personas(pool_rs, 64, predicate=student_like_35,
                                              rng=random.Random(0), oversample=True)

        assert rep_new.n_drawn == 64, (
            f"[{city}] Expected 64 drawn, got {rep_new.n_drawn}"
        )
        assert drawn_new[:n_avail] == drawn_old[:n_avail], (
            f"[{city}] First {n_avail} respondents differ between oversample and replace=False. "
            f"Seed-extension guarantee violated for the real IVS data."
        )

        # Verify RNG advanced by exactly (64 - n_avail) steps (extras only).
        rng_ref = random.Random(0)
        for _ in range(64 - n_avail):
            rng_ref.choice(eligible_35)
        rng_actual = random.Random(0)
        sample_personas(pool_rs, 64, predicate=student_like_35,
                        rng=rng_actual, oversample=True)
        assert rng_actual.getstate() == rng_ref.getstate(), (
            f"[{city}] RNG state mismatch: consumed more/fewer draws than expected."
        )

        print(f"[{city}] PASS: first {n_avail} respondents byte-identical; "
              f"RNG advanced {64 - n_avail} steps (extras only); "
              f"new groups = {rep_new.n_drawn // 4}.")
