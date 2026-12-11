"""
The `games/` package -- the clean, single home for the game/run/client/
records layer (methodology/games-engine-architecture.md).

`base.py` (the `Game` ABC), `engine.py` (`Conversation`/`Runner`/`step_batch`),
`client.py` (the `Client` seam + `VLLMServerClient`), and `records.py` (the two
scorer-compatible record builders) are the shared vocabulary; `herrmann.py`,
`two_turn.py` (+ `parochialism.py`/`stereotype.py`) are the three games ported
onto the `Game` ABC, each driven by `Runner` and asserted byte-identical
against `games/tests/golden/*` (architecture.md Section 5). The pre-refactor
smoke drivers (`herrmann/conversation_driver.py`,
`cooperation/conversation_driver.py`) and the re-export shims at their old
module paths (`probe.conversation`, `probe.vllm_server_client`,
`cooperation.records`) have been retired (migration Steps 5-6) -- this
package is the sole home for the transport/client/records layer. Per-game
mechanics primitives (`probe/game.py`, `cooperation/game.py`,
`cooperation/parse.py`) and prompt builders (`herrmann/verbatim_prompt.py`,
`cooperation/{prompt,verbatim_prompt}.py`) remain in their original modules
(architecture.md Section 1's deferred `mechanics/`/`prompts/` relocation,
migration Step 4 -- not part of this consolidation).
"""
from __future__ import annotations
