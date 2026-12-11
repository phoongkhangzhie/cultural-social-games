"""Everything needed to define and play the three games.

The shared vocabulary:

    base.py      the `Game` interface the runner drives
    engine.py    conversation accumulation, `step_batch`, `Runner`
    client.py    the `Client` seam and the vLLM server client
    records.py   the scorer-compatible record builders

And the games themselves. `herrmann.py` implements the repeated public-goods
game over the mechanics in `pgg_environment.py`. `two_turn.py` implements the
act-then-expect flow shared by PCG and CSG, plus the two classes that specialise
it with their own payoff configuration, over the types and design cells in
`coop_design.py`.

Every game runs through `Runner` and is asserted byte-identical against the
recorded transcripts in `games/tests/golden/`.
"""
from __future__ import annotations
