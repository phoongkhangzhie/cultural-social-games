"""
Conversation engine for multi-turn games
(methodology/games-engine-architecture.md Section 2.1).

MOVED VERBATIM from `probe/conversation.py` (migration Step 1; the shim there
has since been removed, migration Step 6 -- `games.engine` is the only import
path now): `Message`, `TurnRecord`, `Conversation`, the two provider-payload
seams, and `step_batch` are unchanged in behavior. One addition new to this
module: a thin `Runner` that drives a `Game`'s `plan()` generator (architecture.md
Section 2.1), so no game re-implements the yield/execute/send loop --
`HerrmannGame` (Step 2) and `TwoTurnGame`/`ParochialismGame`/`StereotypeGame`
(Step 3) all run through it.

Replaces the single-shot `PromptBundle` transport for games whose real design is a
genuine multi-turn thread: a persona's own prior decisions live as its own prior
ASSISTANT turns in the context window -- never re-injected/narrated by us. New
externally-observable information (what the game screen would show) arrives as a
fresh USER turn.

The line the spec holds (build-spec Section 0): "a user turn may carry what the
game reveals to the subject; it must never carry back the subject's own action
or a paraphrase of the subject's own history." This module is the transport that
makes that possible -- it is deliberately silent on GAME content (that lives in
each game's own prompt-rendering module); it only accumulates and replays the
thread.

The one seam every game + provider goes through:
  * `conversation_to_openai_messages` / `conversation_to_anthropic_payload` --
    payload builders (build-spec Section 2.2).
  * `step_batch` -- one synchronized batched turn across a set of LIVE
    conversations (build-spec Section 5.1). Herrmann calls it per (condition,
    round, stage); Romano/Dorrough call it exactly twice.
  * `Runner` -- drives a `Game.plan()` generator end to end (architecture.md
    Section 2.1); games ported onto the `Game` ABC (Step 2/3) use this instead
    of hand-rolling the loop themselves.
"""
from __future__ import annotations
import json
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from llm.client import ModelResponse

if TYPE_CHECKING:
    from .base import Game, RunResult


@dataclass
class Message:
    role: str        # "user" | "assistant"
    content: str


@dataclass
class TurnRecord:
    """Per-turn provenance -- the record-emission unit (spec Section 2.1).

    `stop_reason` (logging-hardening change B) is the TRANSPORT-level finish
    reason threaded straight from `ModelResponse.stop_reason` -- e.g. "stop"/
    "length" for a genuine model completion, or "error" when
    `VLLMServerClient._call` exhausted its retries and never got a real reply.
    `outcome` (parse-level: "ok"/"refusal"/"parse_error"/"schema_error") only
    tells you what the PARSER made of the text; without `stop_reason` a dead
    transport ("" text, retries exhausted) is indistinguishable from a model
    that genuinely replied with empty/garbage text -- both would otherwise
    just look like a parse-level refusal/schema_error. Record builders
    (`games.records`) thread this through as `transport_status`/
    `transport_status_c`/`transport_status_d` so a downstream scorer can drop
    infra-failed turns instead of miscounting them as refusals."""
    turn_index: int
    stage: str
    round: Optional[int]
    user_content: str
    raw_response: str
    parsed: Any               # game-specific parse result (e.g. llm.parse.ParseResult)
    outcome: str
    usage: Optional[dict]
    stop_reason: Optional[str] = None


@dataclass
class Conversation:
    """One persona's accumulating message thread (spec Section 2.1).

    `system` holds the two cached, byte-stable blocks -- persona FIRST, then
    game rules+examples/output-format (2026-07-22, prompt-block-reorder: the
    persona's emic/relativism framing introduces the persona, so it leads;
    each `Game.build_conversations()` seeds `system=[block2, block1]`) --
    emitted once, never re-rendered turn-to-turn (cache discipline unchanged
    from the single-shot transport). `messages` is the
    growing alternating user/assistant array; `turns` is the parallel per-turn
    provenance log. `meta` is a free-form dict for driver-level bookkeeping
    (group id, agent index, persona id, ...) -- never sent to the model.
    """
    convo_id: str
    system: list[str]
    messages: list[Message] = field(default_factory=list)
    turns: list[TurnRecord] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def append_user(self, content: str) -> None:
        self.messages.append(Message("user", content))

    def append_assistant(self, content: str) -> None:
        self.messages.append(Message("assistant", content))

    def full_thread_text(self) -> str:
        """Plain-text rendering of the WHOLE thread as of now -- used for the
        `prompt_c`/`prompt_d`/`prompt` logging fields (a superset of the old
        single-turn text, per spec Section 5.4: strictly more reconstructable)."""
        parts = list(self.system)
        for m in self.messages:
            parts.append(f"[{m.role}] {m.content}")
        return "\n\n".join(parts)


def conversation_to_openai_messages(convo: Conversation) -> list[dict]:
    """The provider seam for any OpenAI-compatible chat-completions surface (vLLM
    server, OpenAI, Azure OpenAI): one system message (the two cached blocks
    concatenated -- this family prefix-caches automatically, no cache_control
    markers needed) + the full alternating message array (last message is the
    current user turn)."""
    msgs = [{"role": "system", "content": "\n\n".join(convo.system)}]
    msgs.extend({"role": m.role, "content": m.content} for m in convo.messages)
    return msgs


def conversation_to_anthropic_payload(convo: Conversation) -> dict:
    """Anthropic seam: `system` stays the two cache_control-marked text blocks;
    `messages` is the full alternating array. Cache breakpoints stay on the two
    static system blocks; the growing `messages` array is deliberately uncached
    (it changes every turn)."""
    return {
        "system": [{"type": "text", "text": t, "cache_control": {"type": "ephemeral"}}
                   for t in convo.system],
        "messages": [{"role": m.role, "content": m.content} for m in convo.messages],
    }


def step_batch(
    client: Any,
    live: list[Conversation],
    render_user_turn: Callable[[Conversation], str],
    *,
    stage: str,
    round_number: Optional[int] = None,
    parse_fn: Optional[Callable[[Conversation, str], tuple[Any, str]]] = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> dict[str, TurnRecord]:
    """One synchronized batched turn across a set of live conversations (spec Section 5.1).

    1. append the next user turn to every conversation (`render_user_turn(convo) -> str`)
    2. batch-call all live conversations via `client.complete_conversation_batch`
    3. append each assistant response, parse it, append + return the TurnRecord

    `client` must expose `complete_conversation_batch(items: list[tuple[cid, Conversation]],
    *, temperature, max_tokens) -> dict[cid, ModelResponse]` -- the conversation-mode
    overload every real transport (vLLM server, Anthropic, OpenAI/Azure) implements
    alongside the existing bundle-mode `complete_batch` (spec Section 2.2). Because
    every item in a batch is independent, batch parallelism is unchanged; only the
    per-item payload grows into a whole conversation-so-far.

    `parse_fn(convo, raw_text) -> (parsed, outcome)` gets the CONVERSATION too (not
    just the text) so a caller can resolve context that varies per-conversation (e.g.
    this round's re-randomised member labels) when parsing. Defaults to a no-op
    passthrough (parsed=None, outcome="ok") if not supplied.

    Defensive per-cid lookup (logging-hardening change C): a well-behaved client
    always returns one `ModelResponse` per submitted cid, but `complete_batch`/
    `complete_conversation_batch` now isolate per-item exceptions (games/client.py)
    rather than letting one bad item nuke the whole batch -- so `responses` is
    trusted to be COMPLETE only in the happy path. `.get(...)` + a synthetic
    error response turns a missing cid into a logged error turn (`stop_reason=
    "missing_response"`), never a `KeyError` that would take the rest of this
    turn's already-decided cids down with it.
    """
    items: list[tuple[str, Conversation]] = []
    for convo in live:
        user_text = render_user_turn(convo)
        convo.append_user(user_text)
        items.append((convo.convo_id, convo))

    responses: dict[str, ModelResponse] = client.complete_conversation_batch(
        items, temperature=temperature, max_tokens=max_tokens)

    out: dict[str, TurnRecord] = {}
    for convo in live:
        resp = responses.get(convo.convo_id)
        if resp is None:
            resp = ModelResponse(text="", stop_reason="missing_response", usage=None, raw=None)
        text = resp.text or ""
        convo.append_assistant(text)
        if parse_fn is not None:
            parsed, outcome = parse_fn(convo, text)
        else:
            parsed, outcome = None, "ok"
        tr = TurnRecord(
            turn_index=len(convo.turns),
            stage=stage,
            round=round_number,
            user_content=convo.messages[-2].content,
            raw_response=text,
            parsed=parsed,
            outcome=outcome,
            usage=resp.usage,
            stop_reason=resp.stop_reason,
        )
        convo.turns.append(tr)
        out[convo.convo_id] = tr
    return out


class JsonlCheckpointSink:
    """Append-only JSONL checkpoint sink (logging-hardening change A): pass an
    instance as `Runner(client, checkpoint_sink=...)` so each record is durably
    written to disk as soon as the game emits it, not just at the terminal
    `RunResult`. A kill at round N (OOM / SLURM preemption / an uncaught
    exception) then leaves rounds 1..N-1 on disk -- the in-memory `game.records`
    / returned `RunResult` are UNCHANGED either way (this is purely a side
    channel), so passing `checkpoint_sink=None` (the default) makes this a
    complete no-op -- the golden-master suite (which passes no sink) is
    byte-for-byte unaffected.

    Each call appends the given records (opened + flushed + fsync'd per call,
    not buffered across calls) so a hard kill immediately after a call still
    has that call's records durable on disk."""

    def __init__(self, path: str):
        self.path = path
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    def __call__(self, records: list[dict]) -> None:
        if not records:
            return
        with open(self.path, "a", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, default=str, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())


class Runner:
    """Drives a `games.base.Game`'s `plan()` generator end to end
    (architecture.md Section 2.1): `game.build_conversations()` seeds the
    threads, then the generator is driven by `.send`-ing back each yielded
    `Turn`'s executed results, until it returns. Drives all three games --
    `HerrmannGame` (migration Step 2) and `ParochialismGame`/`StereotypeGame`
    via `TwoTurnGame` (migration Step 3) -- from `smoke_multiturn/run_smoke.py`
    (migration Step 5)."""

    def __init__(self, client: Any, *, checkpoint_sink: Optional[Callable[[list[dict]], None]] = None):
        """`checkpoint_sink(new_records: list[dict])` (logging-hardening change
        A) is called with just the NEWLY emitted records after each Turn's
        results are adjudicated -- generic across every game, because it only
        watches `game.records` grow, never touches game-specific code. Default
        `None` is a complete no-op (nothing is called; identical to the
        pre-hardening `Runner`, so the golden master is unaffected). Real runs
        pass a `JsonlCheckpointSink(path)` (or any callable)."""
        self.client = client
        self.checkpoint_sink = checkpoint_sink

    def run(self, game: "Game") -> "RunResult":
        from .base import RunResult   # local import: avoids a base<->engine cycle

        convos = game.build_conversations()
        gen = game.plan(convos)

        _flushed = 0

        def _checkpoint() -> None:
            nonlocal _flushed
            if self.checkpoint_sink is None:
                return
            new = game.records[_flushed:]
            if new:
                self.checkpoint_sink(new)
                _flushed = len(game.records)

        try:
            turn = next(gen)
        except StopIteration:
            _checkpoint()
            return RunResult(records=game.records, conversations=convos, groups=game.groups)

        while turn is not None:
            results = step_batch(
                self.client, turn.live, turn.render, stage=turn.stage,
                round_number=turn.round, parse_fn=turn.parse,
                temperature=turn.temperature, max_tokens=turn.max_tokens,
            )
            try:
                turn = gen.send(results)
            except StopIteration:
                turn = None
            _checkpoint()   # persist whatever plan() just appended, turn or terminal return alike

        return RunResult(records=game.records, conversations=convos, groups=game.groups)
