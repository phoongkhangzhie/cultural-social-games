"""Hermetic guard for the per-model beats-chance flag (CI non-overlap logic)."""
import csv
import os
from unittest.mock import patch

from scoring import beats_chance as bc


def _write(tmp_path, base_hi, model_rows):
    """base_hi: {game: boot_hi}. model_rows: list of (model, game, col, point, lo, hi)."""
    with open(tmp_path / "phaseD-random-baseline.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "game", "score_col", "point_recomputed", "boot_lo",
                    "boot_hi", "boot_median", "ci_width"])
        for g, col in bc.GAMES:
            w.writerow(["random-uniform", g, col, 0.0, 0.0, base_hi[g], 0.0, base_hi[g]])
    with open(tmp_path / "phaseD-nulldefense-score-cis.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "game", "score_col", "point_committed", "point_recomputed",
                    "boot_lo", "boot_hi", "boot_median", "ci_width"])
        for (m, g, col, pt, lo, hi) in model_rows:
            w.writerow([m, g, col, pt, pt, lo, hi, (lo + hi) / 2, hi - lo])


def test_ci_nonoverlap_boolean(tmp_path):
    base_hi = {"herrmann": 0.11, "romano": 0.05, "dorrough": 0.04}
    rows = [
        # clears the baseline upper bound -> beats chance
        ("good", "herrmann", "S_pgg", 0.6, 0.40, 0.72),
        ("good", "romano", "S_par", 0.5, 0.45, 0.56),
        ("good", "dorrough", "S_ste", 0.5, 0.48, 0.54),
        # high point but wide CI reaching below the baseline upper bound -> does NOT beat chance
        ("wide", "herrmann", "S_pgg", 0.46, 0.00, 0.71),
        # exactly equal lower bound -> strict > required -> NOT beats
        ("edge", "romano", "S_par", 0.05, 0.05, 0.20),
        # floored -> NOT beats
        ("floor", "dorrough", "S_ste", 0.0, 0.0, 0.0),
    ]
    _write(tmp_path, base_hi, rows)
    with patch.object(bc, "_MRD", str(tmp_path)):
        out, counts, fails, n = bc.build()
    flags = {(r["model"], r["game"]): r["beats_chance"] for r in out}
    assert flags[("good", "herrmann")] is True
    assert flags[("good", "romano")] is True
    assert flags[("good", "dorrough")] is True
    assert flags[("wide", "herrmann")] is False       # 0.00 !> 0.11
    assert flags[("edge", "romano")] is False          # 0.05 !> 0.05 (strict)
    assert flags[("floor", "dorrough")] is False
    # a model missing a game -> blank/absent flag defaults to not-beats (nan lo)
    assert counts["herrmann"] == 1 and counts["romano"] == 1 and counts["dorrough"] == 1


def test_margin_is_lo_minus_base_hi(tmp_path):
    _write(tmp_path, {"herrmann": 0.10, "romano": 0.05, "dorrough": 0.04},
           [("m", "herrmann", "S_pgg", 0.5, 0.40, 0.60)])
    with patch.object(bc, "_MRD", str(tmp_path)):
        out, *_ = bc.build()
    row = next(r for r in out if r["model"] == "m" and r["game"] == "herrmann")
    assert abs(row["margin_lo_minus_baseHi"] - (0.40 - 0.10)) < 1e-9
