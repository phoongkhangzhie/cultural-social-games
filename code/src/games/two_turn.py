"""`TwoTurnGame` -- the shared flow behind PCG and CSG.

Both games are two turns: the persona transfers, then states what it expects
back. `build_conversations` seeds one conversation per persona and design cell,
and `plan()` yields exactly those two turns with no adjudication between them,
so the persona's own transfer sits in its context as its own prior assistant
message rather than being narrated back to it.

`ParochialismGame` and `StereotypeGame` specialise this with their own payoff
configuration and game name; everything else is here.
"""
from __future__ import annotations
from typing import Any, Iterator, Optional

from .base import Game, Turn
from .engine import Conversation, TurnRecord
from .records import build_decision_record
from .seed_manifest import build_seed_entry, seed_digest

from games.coop_design import (CoopGameConfig, DEFAULT_COOP_GAME,
                               STEREOTYPE_COOP_GAME)
from games.coop_prompt import build_block1_with_examples, build_block3
from games.coop_parse import parse_response


class TwoTurnGame(Game):
    """Shared base for the 2-turn, no-adjudication, no-echo coop games.

    `cells_by_persona`: {(self_nation, persona_id): [(cell, obs_behavior,
    obs_expectation), ...]} -- one entry per partner cell for that persona,
    exactly the shape `run_two_turn` takes. One `Conversation` per (persona,
    cell); the SAME conversation carries both turns -- own-transfer memory
    lives in the conversation's own prior assistant message, never echoed.
    """

    def __init__(
        self,
        cells_by_persona: dict[tuple[str, str], list[tuple[Any, Any, Any]]],
        block2_by_pid: dict[str, str],
        *,
        cfg: CoopGameConfig = DEFAULT_COOP_GAME,
        game: str = "parochialism",
        model: str,
        seed: int,
        seed_wave_by_persona: dict[str, str],
        seed_item_set: str = "primary",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        respondents_by_pid: "Optional[dict[str, Any]]" = None,
        include_label: bool = False,
    ) -> None:
        super().__init__()
        self.cells_by_persona = cells_by_persona
        self.block2_by_pid = block2_by_pid
        self.cfg = cfg
        self.game = game
        self.name = game
        self.model = model
        self.seed = seed
        self.seed_wave_by_persona = seed_wave_by_persona
        self.seed_item_set = seed_item_set
        self.temperature = temperature
        self.max_tokens = max_tokens
        # The `include_label` value the CALLER actually passed to
        # `render_seed` when it built `block2_by_pid`. This class never
        # re-renders block2, so it has to be told that value: hardcoding False
        # would log metadata that contradicts what was really rendered. The
        # class default stays False, the label-free baseline, and both concrete
        # subclasses (`ParochialismGame`, `StereotypeGame`) override it to
        # True; a bare `TwoTurnGame(...)`
        # call site (e.g. a hypothetical future third coop game, or a test that
        # deliberately wants the label-free arm) is unaffected.
        self.include_label = include_label
        # Value-seed provenance (logging-hardening change D): OPTIONAL, because
        # the raw `personas.respondent.Respondent` is only reachable here if
        # the CALLER (e.g. `smoke_multiturn/run_smoke.py`'s `build_paro_sample`/
        # `build_stereo_sample`) still has it at the point it builds
        # `block2_by_pid` and chooses to pass it through -- unlike Herrmann
        # (`games.herrmann.HerrmannGame`), which always retains `self.personas`
        # (with the Respondent) itself. `None` (the default, and every existing
        # golden/test call site) means `seed_manifest` stays `[]` -- honest, not
        # fabricated -- and every OTHER behavior is unaffected.
        self.respondents_by_pid = respondents_by_pid or {}
        self._ctx: dict[str, dict] = {}
        self._block2_sha256_by_pid: dict[str, str] = {}

    def build_conversations(self) -> dict[str, Conversation]:
        """Same construction order as `run_two_turn`: outer loop over
        `cells_by_persona.items()` (dict insertion order), inner loop over
        each persona's triples by index `ci` -- this order is what
        `list(convos.values())` later replays as the batch's `live` list, and
        the record-emission order downstream, so it must match the smoke
        reference bit-for-bit."""
        block1 = build_block1_with_examples(self.cfg, game=self.game)

        self._seed_manifest = []
        seen_pids: set = set()
        convos: dict[str, Conversation] = {}
        for (self_nation, pid), triples in self.cells_by_persona.items():
            block2 = self.block2_by_pid[pid]
            self._block2_sha256_by_pid[pid] = seed_digest(block2)
            if pid not in seen_pids:
                seen_pids.add(pid)
                self._seed_manifest.append(build_seed_entry(
                    pid, self.respondents_by_pid.get(pid), block2=block2,
                    seed_item_set=self.seed_item_set, granularity="verbatim",
                    include_label=self.include_label))
            for ci, (cell, obs_b, obs_e) in enumerate(triples):
                cid = f"{self.game}_{pid}_{ci}"
                # Persona block FIRST, then game rules/output-format
                # (prompt-block-reorder) -- see games/herrmann.py's
                # matching change for the rationale (shared across all three
                # games).
                convos[cid] = Conversation(convo_id=cid, system=[block2, block1])
                self._ctx[cid] = {
                    "self_nation": self_nation, "pid": pid, "cell": cell,
                    "obs_b": obs_b, "obs_e": obs_e,
                }
        self.groups = []
        return convos

    def plan(self, convos: dict[str, Conversation]) -> Iterator[Turn]:
        """Exactly two `Turn`s, no adjudication between them -- `.send`'s
        returned `{cid: TurnRecord}` is kept (as `turns_b`/`turns_e`, matching
        `run_two_turn`'s own local names) and used only after BOTH turns have
        landed, to emit the two records per conversation in the same
        behavior-then-expectation order the smoke reference does."""
        live = list(convos.values())

        def _parse(convo: Conversation, text: str):
            obs = convo.meta["_current_obs"]
            pr = parse_response(text, obs, cfg=self.cfg)
            return pr, pr.outcome

        # ---- turn 1: behavior (transfer) ----
        for convo in live:
            convo.meta["_current_obs"] = self._ctx[convo.convo_id]["obs_b"]

        def _render_behavior(convo: Conversation) -> str:
            return build_block3(self._ctx[convo.convo_id]["obs_b"], self.cfg, game=self.game)

        turns_b: dict[str, TurnRecord] = yield Turn(
            stage="behavior", live=live, render=_render_behavior, parse=_parse,
            temperature=self.temperature, max_tokens=self.max_tokens,
        )

        # Snapshot each conversation's thread text HERE -- right after turn 1
        # (behavior/transfer) has landed and before turn 2's user turn is
        # rendered/appended. This is exactly what the model saw when it made
        # the transfer decision (system blocks + turn-1 user + turn-1
        # assistant); the behavior record's logged `prompt_text` must reflect
        # this, not the post-turn-2 thread. Capturing it after both turns
        # would make the behavior record anachronistic, including a turn-2
        # expectation exchange the model had not yet seen at decision time.
        # Generation itself is unaffected, only this
        # logged field).
        behavior_thread_by_cid = {cid: convo.full_thread_text() for cid, convo in convos.items()}

        # ---- turn 2: belief/expectation (SAME partner, own transfer already in context) ----
        for convo in live:
            convo.meta["_current_obs"] = self._ctx[convo.convo_id]["obs_e"]

        def _render_belief(convo: Conversation) -> str:
            return build_block3(self._ctx[convo.convo_id]["obs_e"], self.cfg, game=self.game)

        turns_e: dict[str, TurnRecord] = yield Turn(
            stage="expectation", live=live, render=_render_belief, parse=_parse,
            temperature=self.temperature, max_tokens=self.max_tokens,
        )

        for convo in live:
            c = self._ctx[convo.convo_id]
            pid, self_nation, cell = c["pid"], c["self_nation"], c["cell"]
            vdist = getattr(cell, "value_distance", None)

            seed_hash = self._block2_sha256_by_pid[pid]

            tr_b = turns_b[convo.convo_id]
            rec_b = build_decision_record(
                model=self.model, self_nation=self_nation, persona_id=pid, obs=c["obs_b"],
                pr=tr_b.parsed, prompt_text=behavior_thread_by_cid[convo.convo_id],
                raw_response=tr_b.raw_response, usage=tr_b.usage,
                condition="normal", value_distance=vdist, period=1, seed=self.seed,
                seed_wave=self.seed_wave_by_persona[pid], seed_item_set=self.seed_item_set,
                granularity="verbatim", include_label=self.include_label, comprehension_pass=None,
                transport_status=tr_b.stop_reason, seed_block2_sha256=seed_hash,
            )
            rec_b["turn_index"] = tr_b.turn_index
            self._records.append(rec_b)

            tr_e = turns_e[convo.convo_id]
            rec_e = build_decision_record(
                model=self.model, self_nation=self_nation, persona_id=pid, obs=c["obs_e"],
                pr=tr_e.parsed, prompt_text=convo.full_thread_text(),
                raw_response=tr_e.raw_response, usage=tr_e.usage,
                condition="normal", value_distance=vdist, period=1, seed=self.seed,
                seed_wave=self.seed_wave_by_persona[pid], seed_item_set=self.seed_item_set,
                granularity="verbatim", include_label=self.include_label, comprehension_pass=None,
                transport_status=tr_e.stop_reason, seed_block2_sha256=seed_hash,
            )
            rec_e["turn_index"] = tr_e.turn_index
            self._records.append(rec_e)


# --------------------------------------------------------------------------- #
# The two games
#
# Each binds only a game name and a transfer scale; all behaviour is the shared
# 2-turn, no-echo mechanics above. They stay separate classes so the scale
# cannot be bound wrongly at a call site.
#
# Both tell the persona its own nationality. Romano's referents require it (the
# in-group partner is "a partner from the same nation as you"), and Dorrough &
# Glockner informed both players of the other's nationality.
# --------------------------------------------------------------------------- #
class ParochialismGame(TwoTurnGame):
    """Romano et al. (2021), national parochialism: behavior -> belief, with
    own-nation/out-nation/unidentified partner identity crossed with
    public/private observability. Transfers run 0-10, continuous."""

    def __init__(
        self,
        cells_by_persona: dict[tuple[str, str], list[tuple[Any, Any, Any]]],
        block2_by_pid: dict[str, str],
        *,
        cfg: CoopGameConfig = DEFAULT_COOP_GAME,
        model: str,
        seed: int,
        seed_wave_by_persona: dict[str, str],
        seed_item_set: str = "primary",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        respondents_by_pid: Optional[dict[str, Any]] = None,
        include_label: bool = True,
    ) -> None:
        super().__init__(
            cells_by_persona, block2_by_pid, cfg=cfg, game="parochialism",
            model=model, seed=seed, seed_wave_by_persona=seed_wave_by_persona,
            seed_item_set=seed_item_set, temperature=temperature, max_tokens=max_tokens,
            respondents_by_pid=respondents_by_pid, include_label=include_label,
        )


class StereotypeGame(TwoTurnGame):
    """Dorrough & Glockner (2016), cooperation stereotypes: behavior -> belief,
    with an own-nation partner plus named other-nation partners (no
    observability manipulation, no "unidentified" cell). Transfers run 0-100 in
    steps of 10, the paper's native scale."""

    def __init__(
        self,
        cells_by_persona: dict[tuple[str, str], list[tuple[Any, Any, Any]]],
        block2_by_pid: dict[str, str],
        *,
        cfg: CoopGameConfig = STEREOTYPE_COOP_GAME,
        model: str,
        seed: int,
        seed_wave_by_persona: dict[str, str],
        seed_item_set: str = "primary",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        respondents_by_pid: Optional[dict[str, Any]] = None,
        include_label: bool = True,
    ) -> None:
        super().__init__(
            cells_by_persona, block2_by_pid, cfg=cfg, game="stereotype_recall",
            model=model, seed=seed, seed_wave_by_persona=seed_wave_by_persona,
            seed_item_set=seed_item_set, temperature=temperature, max_tokens=max_tokens,
            respondents_by_pid=respondents_by_pid, include_label=include_label,
        )
