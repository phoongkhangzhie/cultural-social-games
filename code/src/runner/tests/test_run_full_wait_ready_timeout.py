"""
2026-07-18 port-collision incident, belt-and-suspenders fix: `wait_ready`'s
timeout was hardcoded at 1800s (30 min) inline at the call site. Widened to a
module-level `WAIT_READY_TIMEOUT_S = 2700` (45 min) safety margin for
cold-start / flashinfer-JIT on a fresh node, and the call site now reads that
constant rather than a bare literal -- this test pins both: the constant's
value, and that the call site actually uses it (not a re-hardcoded literal
that drifted from the constant).
"""
from __future__ import annotations

import inspect

import runner.run as RF


def test_wait_ready_timeout_widened_past_prior_1800s_ceiling():
    assert RF.WAIT_READY_TIMEOUT_S == 2700
    assert RF.WAIT_READY_TIMEOUT_S > 1800, (
        "must be strictly wider than the old 1800s ceiling that this fix addresses"
    )


def test_call_site_uses_the_named_constant_not_a_bare_literal():
    src = inspect.getsource(RF)
    assert "wait_ready(port=args.port, timeout_s=WAIT_READY_TIMEOUT_S)" in src, (
        "wait_ready call site must reference WAIT_READY_TIMEOUT_S, not a "
        "re-hardcoded literal that can silently drift from the constant"
    )
