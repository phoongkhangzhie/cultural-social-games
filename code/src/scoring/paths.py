"""Canonical filesystem roots for the scoring stage.

Every scoring module resolves its inputs and outputs through here rather than
hardcoding a path, so a clone works from any directory and under any name. Each
root can be redirected with an environment variable when the data lives
elsewhere (a scratch disk, a different checkout, a reviewer's machine).

    CSB_SWEEP_DIR     banked run records, one directory per model
    CSB_METRICS_DIR   where the metric CSVs are read from and written to
"""
from __future__ import annotations

import os
from pathlib import Path

# the repository root (this file is code/src/scoring/paths.py)
REPO = Path(__file__).resolve().parents[3]

SWEEP_DIR = Path(os.environ.get("CSB_SWEEP_DIR") or REPO / "results")
METRICS_DIR = Path(os.environ.get("CSB_METRICS_DIR") or REPO / "metrics")


def metric(name: str) -> str:
    """Absolute path to a metric CSV by bare filename, e.g. metric('herrmann-scores.csv')."""
    return str(METRICS_DIR / name)


__all__ = ["REPO", "SWEEP_DIR", "METRICS_DIR", "metric"]
