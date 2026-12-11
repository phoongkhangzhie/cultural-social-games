"""
S1/S2 fix (2026-07-16, faithfulness-panel BLOCKING): `runner.run.
resolve_n_tables` must make the REAL, non-uniform per-city/per-nation tables
the EFFECTIVE LAUNCH DEFAULT (not the old uniform-68/20 placeholders), and
resolve parochialism/stereotype_recall's tables INDEPENDENTLY.

Full replication per seed (2026-07-17, Khang's design change): `romano_full_n`/
`dorrough_full_n` return each nation's FULL real N, undivided -- the resolved
table no longer depends on `len(args.seeds)` (superseding the old Framing-2
`round(real_N / n_seeds)` behavior this file used to assert).
"""
from __future__ import annotations
import argparse
import json
import os

import pytest

from runner.run import resolve_n_tables
from runner.design import (
    HERRMANN_N_PER_POOL_REAL, romano_full_n, dorrough_full_n,
)


def _args(**overrides):
    base = dict(seeds=[0], n_per_nation_paro=None, n_per_nation_paro_table=None,
               n_per_nation_stereo=None, n_per_nation_stereo_table=None,
               n_per_pool=None, n_per_pool_table=None)
    base.update(overrides)
    return argparse.Namespace(**base)


def test_bare_invocation_defaults_to_the_real_tables_not_uniform_placeholders():
    """S1: with NO n-per-* flags at all, every table resolves to the REAL,
    grounded, non-uniform table -- never the old uniform 68/20 placeholder."""
    paro, stereo, pool = resolve_n_tables(_args())
    assert pool == HERRMANN_N_PER_POOL_REAL
    assert pool["Boston"] == 56 and pool["Samara"] == 152   # non-uniform, SOM Table S2
    assert paro == romano_full_n()
    assert stereo == dorrough_full_n()
    # S2: paro and stereo tables are genuinely DIFFERENT (not the same object/
    # value forced onto both games) for their 5 overlapping nations.
    overlap = set(paro) & set(stereo)
    assert overlap   # Germany, India, Japan, Mexico, United States
    assert any(paro[n] != stereo[n] for n in overlap)


def test_real_tables_are_invariant_to_seed_count():
    """Full replication per seed (2026-07-17): `romano_full_n`/`dorrough_full_n`
    no longer divide by n_seeds -- the resolved per-nation N is IDENTICAL
    regardless of how many seeds this invocation runs (a seed only varies WHICH
    respondents are drawn, never how many)."""
    paro_1seed, _, _ = resolve_n_tables(_args(seeds=[0]))
    paro_3seed, _, _ = resolve_n_tables(_args(seeds=[0, 1, 2]))
    assert paro_1seed == paro_3seed
    assert paro_1seed["Germany"] == 391   # Romano Table 1, undivided


def test_explicit_uniform_scalar_overrides_the_real_table():
    paro, stereo, pool = resolve_n_tables(_args(
        n_per_nation_paro=15, n_per_nation_stereo=25, n_per_pool=40))
    assert paro == 15
    assert stereo == 25
    assert pool == 40


def test_explicit_table_file_overrides_everything(tmp_path):
    table_path = os.path.join(tmp_path, "paro.json")
    with open(table_path, "w") as fh:
        json.dump({"Canada": 99}, fh)
    paro, _, _ = resolve_n_tables(_args(
        n_per_nation_paro=15,   # would-be uniform override -- table file wins
        n_per_nation_paro_table=table_path))
    assert paro == {"Canada": 99}


def test_paro_and_stereo_resolve_independently_even_when_only_one_is_overridden():
    """S2: overriding ONLY parochialism must not touch stereotype_recall's
    (still-real) table, and vice versa -- proves the two are not a single
    shared parameter under the hood."""
    paro, stereo, _ = resolve_n_tables(_args(n_per_nation_paro=999))
    assert paro == 999
    assert stereo == dorrough_full_n()   # untouched, still the real table
