"""Phase-D distance-to-human metric redesign — the three per-game builders.

Implements the LOCKED specs in `methodology/metric-redesign/phaseC-{herrmann,romano,
dorrough}-spec.md` as tested, composable code, additive to (never replacing) the
production `scoring/herrmann_fidelity.py` / `game_fidelity.py` scorers that feed the
shipped HFS landscape. See `phaseC-decisions.md` for the locked cross-game protocol.
"""
