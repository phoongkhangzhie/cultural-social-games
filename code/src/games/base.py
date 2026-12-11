"""The `Game` interface every game implements.

A game owns its own mechanics; the runner only drives this contract:

    build_conversations()  seed one conversation per persona
    plan()                 yield each synchronized turn, receive the replies
    records()              the scorer-compatible rows produced along the way
    seed_manifest()        which value seed each persona was rendered from

`HerrmannGame` implements it for the repeated public-goods game; `TwoTurnGame`
implements the shared act-then-expect flow that `ParochialismGame` and
`StereotypeGame` specialise. Keeping the interface this thin means a game has
nowhere to put behaviour except the generator body, where it reads as the
game's own flow.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

from .engine import Conversation, TurnRecord


@dataclass
class Decision:
    """The parsed outcome of one decision."""
    outcome: str                       # "ok" | "refusal" | "parse_error" | "schema_error"
    value: Optional[int] = None        # scored transfer/contribution (None on non-OK -- never fabricated 0)
    action: Optional[dict] = None      # raw action dict (e.g. {"contribute": c} / {"deduct": {...}})
    reasoning: Optional[str] = None
    raw: str = ""


@dataclass
class Turn:
    """One synchronized batched step the `Runner` executes."""
    stage: str                         # "contribute" | "deduct" | "behavior" | "expectation"
    live: list[Conversation]           # which conversations decide this step
    render: Callable[[Conversation], str]                       # the user turn text for each conversation
    parse: Callable[[Conversation, str], tuple[Any, str]]       # (parsed, outcome), matches step_batch's parse_fn
    round: Optional[int] = None
    max_tokens: int = 1024
    temperature: float = 0.0

    # `parse` returns (parsed, outcome), matching what `engine.step_batch`
    # expects from its parse_fn.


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
        persona FIRST, then game rules/output-format (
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
        """The scorer-compatible records emitted during plan()."""
        return self._records

    @property
    def seed_manifest(self) -> list[dict]:
        """One value-seed entry per persona_id, populated by `build_conversations` -- a
        game that can't reach the raw Respondent at build time (see
        `TwoTurnGame`'s optional `respondents_by_pid`) leaves this `[]`, which
        is honest (no manifest to write), not a fabricated one."""
        return self._seed_manifest
