"""Canonical filesystem roots for the scoring stage.

Every scoring module resolves its inputs and outputs through here rather than
hardcoding a path, so a clone works from any directory and under any name. Both
roots can be redirected with an environment variable when the data lives
elsewhere (a scratch disk, a different checkout, a reviewer's machine).

    CSB_SWEEP_DIR     banked run records, one directory per model
    CSB_METRICS_DIR   the committed metric CSVs the paper reads
"""
from __future__ import annotations

import os
from pathlib import Path

# .../cultural-social-sim  (this file is code/src/scoring/paths.py)
REPO = Path(__file__).resolve().parents[3]

SWEEP_DIR = Path(os.environ.get("CSB_SWEEP_DIR") or REPO / "results" / "sweep-seed0-CLEAN")
_VAULT_METRICS = REPO / "methodology" / "metric-redesign"
# The vault layout keeps the metric CSVs beside their design notes; a standalone
# clone has no notes, so fall back to a plain top-level `metrics/`.
METRICS_DIR = Path(
    os.environ.get("CSB_METRICS_DIR")
    or (_VAULT_METRICS if _VAULT_METRICS.is_dir() else REPO / "metrics")
)


def metric(name: str) -> str:
    """Absolute path to a metric CSV by bare filename, e.g. metric('phaseD-herrmann-scored.csv')."""
    return str(METRICS_DIR / name)


__all__ = ["REPO", "SWEEP_DIR", "METRICS_DIR", "metric"]
