"""Change 3 regression pin: the REPORTED expected-over-seeds chance baseline
(random-baseline.csv) must not drift silently.

Pins the K=100 expected floors and the invariants that define them. NOTE (candor):
Romano is NOT 0.00 -- like Herrmann it is a clamped-at-0 score, so a single uniform
draw often clamps to exactly 0 (the committed single-seed 0.000 was a lucky-LOW draw)
but the EXPECTED value over seeds is a small positive floor. Only the single-seed
column reproduces the historical 0.086 / 0.000 / 0.000 draws.

Hermetic: reads the committed CSV artifact, no recompute / GPU / network.
"""
import csv
import os

from scoring.paths import metric
_CSV = metric("random-baseline.csv")

# (expected point, tol), pinned boot_hi, pinned single-base-seed draw
_PIN = {
    "herrmann": dict(point=0.0302, tol=0.006, boot_hi=0.1006, single=0.0859),
    "romano":   dict(point=0.0274, tol=0.006, boot_hi=0.0703, single=0.0000),
    "dorrough": dict(point=0.0111, tol=0.006, boot_hi=0.0471, single=0.0000),
}


import pytest

pytestmark = pytest.mark.skipif(
    not os.path.exists(_CSV),
    reason="needs a scored random-baseline CSV; run `python -m scoring` first",
)


def _rows():
    with open(_CSV) as fh:
        return {r["game"]: r for r in csv.DictReader(fh)}


def test_expected_baseline_points_pinned():
    rows = _rows()
    for game, p in _PIN.items():
        pt = float(rows[game]["point_expected"])
        assert abs(pt - p["point"]) < p["tol"], f"{game} expected {pt} drifted from {p['point']}"


def test_all_three_are_near_floor_expected_values():
    """All three chance floors are small-positive in EXPECTATION (< 0.05), and each CI
    lower bound is exactly 0 -- the metric's central property (a structure-free agent
    lands at the floor)."""
    rows = _rows()
    for game in _PIN:
        assert float(rows[game]["point_expected"]) < 0.05
        assert float(rows[game]["boot_lo"]) == 0.0


def test_romano_expected_is_not_zero():
    """Explicit candor guard: Romano's EXPECTED chance floor is materially > 0 even
    though its single base-seed draw clamped to exactly 0. Pins the finding so a future
    'Romano is 0' claim can't creep back in."""
    rows = _rows()
    assert float(rows["romano"]["point_single_base_seed"]) == 0.0        # the lucky-low draw
    assert float(rows["romano"]["point_expected"]) > 0.01                 # but E_seed is not 0
    assert float(rows["romano"]["seed_p95"]) > 0.05                       # seeds range well above 0


def test_single_base_seed_reproduces_historical_draws():
    """The committed single-seed draws (herrmann 0.086, romano/dorrough 0.000) are still
    reproduced under the base gen_seed -- guards the generation path against silent drift."""
    rows = _rows()
    for game, p in _PIN.items():
        single = float(rows[game]["point_single_base_seed"])
        assert abs(single - p["single"]) < 0.002, f"{game} single-seed draw drifted"
        assert int(rows[game]["base_gen_seed"]) == 20260728
        assert int(rows[game]["n_seeds"]) == 100
