"""
The `Game` ABC -- the shared vocabulary every game (Herrmann, Romano/
parochialism, Dorrough/stereotype) is ported onto (methodology/games-engine-
architecture.md Section 2.2).

`HerrmannGame` (`games/herrmann.py`, migration Step 2) and `TwoTurnGame` +
its `ParochialismGame`/`StereotypeGame` subclasses (`games/two_turn.py`,
`games/parochialism.py`, `games/stereotype.py`, migration Step 3) are the
concrete subclasses, each driven by `games.engine.Runner` and asserted
byte-identical against `games/tests/golden/*` (Section 4.5). The ABC's shape
here is deliberately thin so a port has nowhere to hide game-specific
behavior outside the generator body, where it reads as the natural
imperative game flow.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

from .engine import Conversation, TurnRecord


@dataclass
class Decision:
    """The shared parsed-outcome vocabulary (Section 2.2)."""
    outcome: str                       # "ok" | "refusal" | "parse_error" | "schema_error"
    value: Optional[int] = None        # scored transfer/contribution (None on non-OK -- never fabricated 0)
    action: Optional[dict] = None      # raw action dict (e.g. {"contribute": c} / {"deduct": {...}})
    reasoning: Optional[str] = None
    raw: str = ""


@dataclass
class Turn:
    """One synchronized batched step the `Runner` executes (Section 2.2)."""
    stage: str                         # "contribute" | "deduct" | "behavior" | "expectation"
    live: list[Conversation]           # which conversations decide this step
    render: Callable[[Conversation], str]                       # the user turn text for each conversation
    parse: Callable[[Conversation, str], tuple[Any, str]]       # (parsed, outcome), matches step_batch's parse_fn
    round: Optional[int] = None
    max_tokens: int = 1024
    temperature: float = 0.0

    # NOTE: `parse` returns `(parsed, outcome)` -- `step_batch`'s actual parse_fn
    # contract (games.engine.step_batch), matching how `Runner.run` wires it
    # today. Architecture.md's Section 2.2 pseudocode shows `parse` returning a
    # `Decision` directly; no game is wired onto this ABC yet (migration Step
    # 2/3), so that's aspirational until a real port needs to decide between
    # "return the raw (pr, outcome) step_batch already expects" vs. "wrap it in
    # Decision here." Flagged for whoever does that port, not resolved now.


@dataclass
class RunResult:
    """What `Runner.run(game)` returns -- the realized threads + emitted records."""
    records: list[dict]
    conversations: dict[str, Conversation]
    groups: list = field(default_factory=list)


class Game(ABC):
    """The shared vocabulary every game is ported onto. Deliberately thin:
    `build_conversations` + a `plan` generator. Everything game-specific (how
    many turns, when to adjudicate, what a record looks like) lives in the
    generator body; the transport, batching, and record plumbing are the
    engine's (`games.engine.step_batch`/`Runner`), shared by all three games."""

    name: str
    groups: list = []

    def __init__(self) -> None:
        self._records: list[dict] = []
        self._seed_manifest: list[dict] = []

    @abstractmethod
    def build_conversations(self) -> dict[str, Conversation]:
        """Partition personas into groups (Herrmann) or (persona,cell) pairs
        (coop) and seed each Conversation with system=[block2, block1] --
        persona FIRST, then game rules/output-format (2026-07-22,
        prompt-block-reorder: the persona's emic/relativism framing
        introduces the persona, so it leads the system prefix). Sets
        self.groups."""

    @abstractmethod
    def plan(self, convos: dict[str, Conversation]) -> Iterator[Turn]:
        """Yield each synchronized Turn; receive back {cid: TurnRecord} via
        .send to adjudicate before yielding the next Turn. Accumulates
        self._records as it goes."""

    @property
    def records(self) -> list[dict]:
        """The scorer-compatible records emitted during plan() (byte-compat --
        architecture.md Section 3)."""
        return self._records

    @property
    def seed_manifest(self) -> list[dict]:
        """One value-seed provenance entry per persona_id (`games.seed_manifest`,
        logging-hardening change D), populated by `build_conversations` -- a
        game that can't reach the raw Respondent at build time (see
        `TwoTurnGame`'s optional `respondents_by_pid`) leaves this `[]`, which
        is honest (no manifest to write), not a fabricated one."""
        return self._seed_manifest
