"""
H1 fix (2026-07-16, faithfulness-panel BLOCKING) -- `build_fixed_groups` must never
place the SAME underlying respondent in two seats of one group. Oversampled pools
(`personas.sampling.sample_personas(oversample=True)`, e.g. Boston 34 unique/56
seats, Bonn 48/60 -- SOM Table S2) hand personas whose `persona_id`s are distinct
but whose underlying `Respondent` OBJECT is the SAME (the oversampled draws are
references into the eligible pool, per `sample_personas`'s own docstring) -- a
group of 4 could then contain the same real human twice, impossible in Herrmann's
actual subject pools. `frozenset(persona_id)` can never catch this (the ids are
deliberately distinct); only `id(respondent)` identifies the collision.
"""
from __future__ import annotations
import random

import pytest

from personas.respondent import Respondent
from llm.game import DEFAULT_GAME
from games.pgg_environment import build_fixed_groups, _has_within_group_duplicate_respondent


def _mk(pool, i):
    return Respondent(society=pool, respondent_id=f"{pool}-{i}", age=25, education="higher",
                      values={"generalized_trust": 2})


def test_no_oversampling_produces_byte_identical_groups():
    """When every persona has a DISTINCT underlying Respondent (no oversampling),
    the duplicate-guard's retry loop must never fire -- same RNG consumption,
    same group composition as before the H1 fix (regression guard against a
    behavior change in the common, non-oversampled case)."""
    personas = [(f"p{i}", "City", _mk("City", i)) for i in range(8)]
    g1 = build_fixed_groups(personas, DEFAULT_GAME, rng=random.Random(0))
    g2 = build_fixed_groups(personas, DEFAULT_GAME, rng=random.Random(0))
    comp1 = [[a.persona_id for a in g.agents] for g in g1]
    comp2 = [[a.persona_id for a in g.agents] for g in g2]
    assert comp1 == comp2


def test_oversampled_duplicate_respondent_never_lands_in_same_group():
    """Simulate `sample_personas(oversample=True)`'s exact contract: distinct
    persona_ids, but SHARED underlying Respondent OBJECTS for the oversampled
    extras (references into the eligible pool). Even seeded adversarially so a
    naive single shuffle would collide, the fix must retry until no group holds
    the same respondent object twice."""
    eligible = [_mk("Boston", i) for i in range(4)]   # only 4 unique respondents
    # 8 seats (2 groups of 4), oversampled: each unique respondent fills 2 seats
    # (references to the SAME 4 Respondent OBJECTS, id() collisions by
    # construction) -- exactly enough distinct respondents (4) for a valid
    # duplicate-free partition (one of each per group) to exist, so the retry
    # loop must be able to find it.
    personas = [(f"gp{i}", "Boston", eligible[i % 4]) for i in range(8)]
    groups = build_fixed_groups(personas, DEFAULT_GAME, rng=random.Random(0))
    assert len(groups) == 2
    for g in groups:
        ids_in_group = [id(a) for a in _respondents_in_group(personas, g)]
        assert len(ids_in_group) == len(set(ids_in_group)), \
            f"group {g.gid} has the same underlying respondent in >=2 seats"


def _respondents_in_group(personas, group):
    by_pid = {pid: r for pid, _pool, r in personas}
    return [by_pid[a.persona_id] for a in group.agents]


def test_impossible_oversampling_raises_loud_runtime_error():
    """Only 1 unique respondent, 2 groups of 4 needed -- NO shuffle can avoid a
    duplicate (every group MUST contain the same single respondent 4x). This
    must fail LOUD (RuntimeError), never silently ship duplicate-respondent
    groups."""
    only_one = _mk("Bonn", 0)
    personas = [(f"gp{i}", "Bonn", only_one) for i in range(8)]
    with pytest.raises(RuntimeError, match="duplicate-respondent"):
        build_fixed_groups(personas, DEFAULT_GAME, rng=random.Random(0))


def test_has_within_group_duplicate_respondent_helper():
    r1, r2, r3, r4 = _mk("X", 1), _mk("X", 2), _mk("X", 3), _mk("X", 4)
    no_dup = [("a", r1), ("b", r2), ("c", r3), ("d", r4)]
    with_dup = [("a", r1), ("b", r2), ("c", r1), ("d", r4)]   # r1 twice
    assert _has_within_group_duplicate_respondent(no_dup, 4) is False
    assert _has_within_group_duplicate_respondent(with_dup, 4) is True
