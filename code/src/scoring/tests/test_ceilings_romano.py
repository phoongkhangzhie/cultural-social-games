"""Reproducibility tests for the Romano ceiling derivations -- run from RAW data
(nat_par_data_full.Rda), never hand-copied constants. The F2-signed ceiling/anchor
tests are the freeze-blocker for the approved metric swap (D-06x): CEIL_F2_signed
must reproduce Ada's frozen 0.9397 from this repo's own re-derivation, not merely
match a number pasted into a docstring.
"""
import math
import os

import pytest

_RAW_AVAILABLE = os.path.exists(os.path.expanduser(
    "~/research_vault/datasets/romano-2021-parochialism/nat_par_data_full.Rda"))
_SKIP_REASON = "raw Romano .Rda not present (worktree/CI without research_vault data)"

from scoring.ceilings_romano import (
    load_premia_by_nation, f2_signed_anchor, compute_ceiling_f2_signed,
    compute_plausibility_band,
)
from scoring.romano_rdh import CEIL_F2_SIGNED, ROMANO_F2_SIGNED_ANCHOR

# NOTE (2026-07-26 re-anchor): PLAUSIBILITY_P05_RDH/P95_RDH are RETIRED from romano_rdh.py
# (the RDH_romano plausibility band no longer applies -- see that module's docstring). The
# frozen historical values these tests used to compare against are preserved here inline
# (not re-imported) purely to keep `compute_plausibility_band`'s own reproducibility check
# alive as a derivation-pipeline smoke test, NOT as a claim about the current scorer.
_RETIRED_PLAUSIBILITY_P05_RDH = 0.9687
_RETIRED_PLAUSIBILITY_P95_RDH = 1.0000


@pytest.mark.skipif(not _RAW_AVAILABLE, reason=_SKIP_REASON)
def test_f2_signed_anchor_reproduces_full_sample_target():
    # full-sample (not split-half) signed facet must reproduce the frozen 1.0-target
    # anchor exactly -- deterministic given (B=2000, seed=0) and the raw retained-40 data.
    anchor = f2_signed_anchor(B=2000, seed=0)
    assert math.isclose(anchor, ROMANO_F2_SIGNED_ANCHOR, abs_tol=1e-4)


@pytest.mark.skipif(not _RAW_AVAILABLE, reason=_SKIP_REASON)
@pytest.mark.slow
def test_ceil_f2_signed_reproduces_frozen_constant():
    # canonical discipline: 20 seeds, niter=300 splits/seed, B=2000, median-of-seed-medians.
    # Deterministic given the same raw data + RNG scheme -- reproduces to the frozen 4dp.
    r = compute_ceiling_f2_signed(n_seeds=20, niter=300, B=2000, base_seed=0)
    assert math.isclose(r["CEIL_F2_signed"], CEIL_F2_SIGNED, abs_tol=1e-3)
    assert r["CEIL_F2_signed"] == pytest.approx(0.9397, abs=1e-3)


@pytest.mark.skipif(not _RAW_AVAILABLE, reason=_SKIP_REASON)
def test_load_premia_by_nation_retained_40():
    prem = load_premia_by_nation()
    assert len(prem) == 40
    assert "Panama" not in prem and "South Afrika" not in prem


@pytest.mark.skipif(not _RAW_AVAILABLE, reason=_SKIP_REASON)
def test_plausibility_band_smoke_reduced_params():
    # fast sanity check (small niter/seeds/B) -- confirms the function runs and lands
    # in a plausible neighborhood; the CANONICAL reproduction is the slow test below.
    r = compute_plausibility_band(niter=10, seeds=range(2), B=200)
    assert 0.9 <= r["median_of_medians"] <= 1.0
    lo, hi = r["split_p5_p95"]
    assert 0.8 <= lo <= hi <= 1.0


@pytest.mark.skipif(not _RAW_AVAILABLE, reason=_SKIP_REASON)
@pytest.mark.slow
def test_plausibility_band_reproduces_frozen_constants():
    # canonical discipline: 20 seeds, niter=300 splits/seed, B=2000 (~12min) -- RE-DERIVE
    # (not hand-copy) the frozen historical band this OLD ceiling-normalized derivation
    # pipeline computed. Retained as a derivation-pipeline reproducibility smoke test only
    # -- the RDH plausibility band itself is retired from the current (re-anchored) scorer.
    r = compute_plausibility_band(niter=300, seeds=range(20), B=2000)
    lo, hi = r["split_p5_p95"]
    assert math.isclose(lo, _RETIRED_PLAUSIBILITY_P05_RDH, abs_tol=0.01)
    assert math.isclose(hi, _RETIRED_PLAUSIBILITY_P95_RDH, abs_tol=0.01)
