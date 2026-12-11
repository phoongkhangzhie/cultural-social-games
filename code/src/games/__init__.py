"""
The `games/` package -- the clean, single home for the game/run/client/
records layer.

`base.py` (the `Game` ABC), `engine.py` (`Conversation`/`Runner`/`step_batch`),
`client.py` (the `Client` seam + `VLLMServerClient`), and `records.py` (the two
scorer-compatible record builders) are the shared vocabulary; `herrmann.py`,
`two_turn.py` (+ `parochialism.py`/`stereotype.py`) are the three games ported
onto the `Game` ABC, each driven by `Runner` and asserted byte-identical
against `games/tests/golden/*` (architecture.md Section 5). The pre-refactor
smoke drivers (`games/herrmann.py`,
`games/coop_game.py`) and the re-export shims at their old
module paths (`probe.conversation`, `probe.vllm_server_client`,
`cooperation.records`) have been retired (migration Steps 5-6) -- this
package is the sole home for the transport/client/records layer. Per-game
mechanics primitives (`llm/game.py`, `games/coop_game.py`,
`games/coop_parse.py`) and prompt builders (`games/pgg_verbatim_prompt.py`,
`cooperation/{prompt,verbatim_prompt}.py`) remain in their original modules
(architecture.md Section 1's deferred `mechanics/`/`prompts/` relocation,
migration Step 4 -- not part of this consolidation).
"""
from __future__ import annotations
