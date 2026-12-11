"""
Scope decision (2026-07-20, Khang): seed-0-ONLY is the final scope -- seeds 1-2
are DROPPED (too long), so `run_full.py`'s `--seeds` CLI default is now `[0]`
(superseding the 2026-07-17 frozen n_seeds=3 default `[0,1,2]`). Multi-seed is
still supported explicitly via `--seeds "0 1 2"`.

Hermetic (no GPU/model-launch needed) -- inspects `main`'s ACTUAL source (not
a hand-duplicated copy of the argparse call) so this test can't silently drift
from the real CLI wiring; see engineer memory's "inspect.getsource + regex for
CLI defaults" pattern.
"""
from __future__ import annotations

import inspect
import re

import runner.run as RF


def _main_source() -> str:
    return inspect.getsource(RF.main)


def test_seeds_default_is_seed_zero_only():
    src = _main_source()
    m = re.search(r'"--seeds".*?default=(\[[\d,\s]*\])', src, re.DOTALL)
    assert m, "could not locate the --seeds argparse default in run_full.main's source"
    default = eval(m.group(1))
    assert default == [0]


def test_seeds_help_text_reflects_seed_zero_scope():
    src = _main_source()
    m = re.search(r'"--seeds".*?help=((?:"[^"]*"\s*)+)\)', src, re.DOTALL)
    assert m, "could not locate the --seeds argparse help text in run_full.main's source"
    help_text = m.group(1).lower()
    assert "pending" not in help_text
    assert "dropped" in help_text          # states the seeds-1-2 drop
    assert "seed-0-only" in help_text
