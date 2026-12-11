"""
Reproducibility fix (2026-07-16, faithfulness-panel pass 3, BLOCKING):
`runner.design.build_herrmann_personas_full` must thread `seed` into
`build_personas(rng=...)` -- mirroring `build_paro_sample_full`/
`build_stereo_sample_full`, which already do `rng = random.Random(seed)` --
so that re-running a seed re-draws the SAME persona set, not a fresh OS-
entropy draw (`personas.sampling.sample_personas`'s own `rng = rng or
random.Random()` fallback, `sampling.py:105`).

Hermetic (no real IVS .dta needed): `personas.load_ivs.load_respondents`
is monkeypatched (deferred-import site -- `llm.run_single_shot.
_build_real_personas` does `from personas.load_ivs import
load_respondents` INSIDE the function, so the module attribute must be
patched, not the re-exported name) to return a pool of 20 student-like
respondents (more than `n_per_pool`, so `sample_personas` actually invokes
`rng.sample`, not the `eligible[:]` no-rng-consumption prefix path). `os.path.
exists` is patched to True so `build_personas` takes the REAL-data code path
instead of falling back to the (seed-independent) synthetic personas.
"""
from __future__ import annotations

import pytest

import runner.design as FS
import personas.load_ivs as load_ivs
from personas.respondent import Respondent


def _pool(pool: str, n: int = 20) -> list[Respondent]:
    vals = dict(generalized_trust=2, trust_family=3, trust_neighborhood=2,
               trust_known=3, trust_strangers=2, trust_other_religion=2,
               trust_other_nationality=2, conf_courts=3, conf_police=3,
               just_taxes=4, just_benefits=3, just_fare=5, just_bribe=1)
    return [Respondent(society=pool, respondent_id=f"{pool}-{i}", age=24,
                       education="higher", values=dict(vals))
            for i in range(n)]


@pytest.fixture(autouse=True)
def _mock_ivs(monkeypatch):
    monkeypatch.setattr(FS, "simulated_pools", lambda: ["GoldenCity"])
    monkeypatch.setattr(load_ivs, "load_respondents",
                        lambda wvs, evs, pools=None: {"GoldenCity": _pool("GoldenCity")})
    monkeypatch.setattr("os.path.exists", lambda path: True)


def _ids(personas):
    return [pid for pid, _pool, _r in personas]


def test_same_seed_draws_the_identical_persona_set():
    p1 = FS.build_herrmann_personas_full(wvs="w.dta", evs="e.dta", seed=7, n_per_pool=4)
    p2 = FS.build_herrmann_personas_full(wvs="w.dta", evs="e.dta", seed=7, n_per_pool=4)
    assert _ids(p1) == _ids(p2)
    # the underlying Respondent objects (not just persona_id labels) must also match
    assert [r.respondent_id for _pid, _pool, r in p1] == [r.respondent_id for _pid, _pool, r in p2]


def test_different_seed_draws_a_different_persona_set():
    p1 = FS.build_herrmann_personas_full(wvs="w.dta", evs="e.dta", seed=7, n_per_pool=4)
    p2 = FS.build_herrmann_personas_full(wvs="w.dta", evs="e.dta", seed=99, n_per_pool=4)
    assert [r.respondent_id for _pid, _pool, r in p1] != [r.respondent_id for _pid, _pool, r in p2]


def test_no_rng_means_reproducibility_is_actually_exercised_not_vacuous():
    """Sanity floor: confirm the mocked pool is actually large enough (20) that
    `sample_personas` takes the `rng.sample` branch (not the no-rng-consumption
    `eligible[:]` prefix path, which would make this whole test vacuous)."""
    n_available = len(_pool("GoldenCity"))
    n_per_pool = 4
    assert n_available > n_per_pool, "fixture pool must exceed n_per_pool for rng.sample to fire"
