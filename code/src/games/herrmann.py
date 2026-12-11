"""
`HerrmannGame` -- Herrmann's repeated public-goods-with-punishment game ported
onto the `Game` ABC (methodology/games-engine-architecture.md Section 2.3,
migration Step 2).

Ports the flow of `herrmann.conversation_driver.run_herrmann_multiturn` (the
pre-refactor smoke reference, retired at migration Step 5 once this port was
proven byte-identical) into `build_conversations` + a `plan()` generator
driven by `games.engine.Runner`.
The group-sync adjudication (project income / 3x-received / 0-floor is the
SCORERS' job, out of scope here -- architecture.md Section 7; this module only
emits the raw per-(agent,period) records the scorers consume) that the old
driver expressed via `convo.meta["_pending_c_tr"]` stashing and closures over
mutable `vector_by_gid`/`recv_last` dicts is now plain LOCAL generator state
across `yield` points -- no magic meta keys, no closure-over-mutation
(architecture.md Section 2.1's rationale for the generator design).

HAZARD (architecture.md Section 4.4): RNG draw order/count must match this
module's OWN documented sequence, or the golden master breaks (regenerate +
field-diff on any intentional change, per H-B2 below). The single shared
`random.Random` instance is consumed, in order:
  1. `build_fixed_groups(personas, cfg, rng)` -- group formation (once).
  2. `rng.shuffle(order)`, once per group, for every N round > 1 (rounds
     2..n_rounds, in group order), PLUS one more shuffle per group at the
     N->P transition turn (H-B2 fix, 2026-07-16, faithfulness-panel pass 2:
     period `n_rounds`'s own N-condition result screen, SOM p.19 steps 6->7,
     is shown right before the transition announcement -- same shuffle
     pattern as every other N period's screen, just one turn later).
  3. `rng.shuffle(order)`, once per group, for every P round > 1 (rounds
     2..n_rounds, in group order) -- P round 1 (rendered by the transition
     turn) consumes NO additional rng beyond the one in (2) above
     (round_label_permutation is a pure hash function of (seed, cond, rnd,
     gid), never the mutable rng).
This module's `plan()` must issue those shuffles in that exact sequence -- do
not reorder the group/round loops relative to this documented sequence.
"""
from __future__ import annotations
import random
from typing import Iterator, Optional

from llm.game import GameConfig, DEFAULT_GAME, Observation, MemberView
from llm.parse import parse_response, OK
from llm.run_single_shot import _safe_cid

from games import pgg_verbatim_prompt as VP
from games.pgg_environment import build_fixed_groups, round_label_permutation

from .base import Game, Turn
from .engine import Conversation, TurnRecord
from .records import herrmann_record
from .seed_manifest import build_seed_entry, seed_digest

# The item-set literal used by every Herrmann call site today: `build_fixed_groups`
# is always called with `seed_items=None` (full battery -- no HerrmannGame
# constructor param plumbs a restricted set through), so "full" is the FAITHFUL
# label for `seed_item_set`, not a guess (logging-hardening change E).
_SEED_ITEM_SET = "full"

# H2 fix (2026-07-16, faithfulness-panel): SOM p.15 ("General explanation for the
# second experiment") -- "Each participant receives a lump-sum payment of 25
# Guilders at the beginning of the [second] experiment." The P-condition's
# cumulative running total (SOM p.13/p.17's "Your total income including this
# period") starts from this lump sum, matching `verbatim_prompt.build_p_transition_
# turn`'s existing "you start the second experiment with a lump-sum of 25 points"
# sentence -- ONE literal, not two independently-invented ones.
P_LUMP_SUM = 25


def _income_split(contribs: list[int], idx: int, cfg: GameConfig) -> tuple[float, float]:
    """(retained_income, project_income) for agent `idx` given this round's group
    contributions -- the same formula `games.pgg_environment._adjudicate_contrib`
    sums into one payoff number, split here because the SOM's per-period result
    screen (p.13 N / p.16-17 P) shows the two components as SEPARATE named
    fields ("Income from retained tokens" / "Income from the project")."""
    retained = cfg.endowment - contribs[idx]
    project = sum(contribs) * cfg.multiplier / cfg.n_players
    return retained, project


def _mk_convo(gid: str, agent, cfg: GameConfig, n_rounds: int) -> Conversation:
    convo = Conversation(
        convo_id=_safe_cid("herrmann", gid, "p", str(agent.idx)),
        # Persona block FIRST, then game rules/output-format (2026-07-22,
        # prompt-block-reorder): the emic/relativism framing introduces the
        # persona, so the persona must lead the system prefix -- the game
        # instructions follow it, matching the new "Play the game below..."
        # trailer (personas.render.PERSPECTIVE_CLOSER) which now points
        # FORWARD to what immediately follows it in the thread.
        system=[agent.block2, VP.build_n_system_block(cfg, n_rounds=n_rounds)],
    )
    convo.meta = {
        "gid": gid, "agent_idx": agent.idx, "persona_id": agent.persona_id,
        # logging-hardening change D: binds every record from this convo to
        # the EXACT rendered persona text, independent of the seed manifest file.
        "block2_sha256": seed_digest(agent.block2),
    }
    return convo


def _contribute_obs() -> Observation:
    # A minimal Observation -- parse_response only reads `.stage` for the
    # contribute branch; the rest of the fields are not consulted.
    return Observation(stage="contribute", round_number=0, total_rounds=None,
                       my_id="", my_contribution=None, others=[])


def _parse_contribute(cfg: GameConfig):
    obs = _contribute_obs()

    def _fn(convo: Conversation, text: str):
        pr = parse_response(text, obs, cfg)
        return pr, pr.outcome

    return _fn


def _make_deduct_parser(round_labels: dict, cfg: GameConfig):
    def _fn(convo: Conversation, text: str):
        gid = convo.meta["gid"]
        idx = convo.meta["agent_idx"]
        labs = round_labels[gid]
        others = [MemberView(labs[j], 0) for j in range(len(labs)) if j != idx]
        obs = Observation(stage="deduct", round_number=0, total_rounds=None,
                          my_id=labs[idx], my_contribution=None, others=others)
        pr = parse_response(text, obs, cfg)
        return pr, pr.outcome

    return _fn


def _extract_c(tr: TurnRecord, cfg: GameConfig) -> tuple[Optional[int], int]:
    """(scored contribution or None, game-continuation value)."""
    pr = tr.parsed
    if tr.outcome == OK and pr.action and "contribute" in pr.action:
        c = max(0, min(cfg.endowment, int(pr.action["contribute"])))
        return c, c
    return None, 0


class HerrmannGame(Game):
    """4-persona fixed-group repeated PGG-with-deduction, N-then-P, synchronized
    rounds (architecture.md Section 2.3). Same behavior, same record schema, same
    RNG draw order as `herrmann.conversation_driver.run_herrmann_multiturn` --
    proven by `games/tests/test_golden_herrmann.py`'s byte-identity assertion."""

    name = "herrmann"

    def __init__(self, personas, *, cfg: GameConfig = DEFAULT_GAME, n_rounds: int = 10,
                 temperature: float = 0.0, max_tokens: int = 1024,
                 model: Optional[str] = None, seed: int = 0,
                 rng: Optional[random.Random] = None, groups: Optional[list] = None,
                 include_label: bool = True,
                 dispatch_gids: Optional[set] = None) -> None:
        """`dispatch_gids` (2026-07-18, application-level GROUP-sharding scope
        addition, supersedes the abandoned vLLM `--data-parallel-size` path --
        see `runner/run_full.py`'s module docstring): an optional subset of
        this pool's group ids to actually DISPATCH (build convos for, run Turns
        on, emit records for). `None` (the default) dispatches every group --
        byte-identical to before this parameter existed.

        RNG-IDENTITY HAZARD (ties into the module docstring's HAZARD note):
        `self.groups` is ALWAYS the FULL group list (`build_fixed_groups` run
        over the FULL persona set, same as an unsharded run) -- a sharded
        dispatch must NOT rebuild groups from a persona subset, or group
        FORMATION itself would differ from the unsharded run. `plan()` below
        still loops `for g in self.groups` for every `rng.shuffle()` call
        (dispatch or not) -- the shared RNG must be consumed the SAME number
        of times, in the SAME group order, every round, regardless of which
        groups are actually dispatched, or a later dispatched group's shuffle
        would silently draw from a DIFFERENT RNG state than the unsharded run
        produced for that same group (its own multi-round trajectory would
        stop matching bit-for-bit). Only `build_conversations` (which groups
        get real `Conversation`s) and the record-emission loops in `plan()`
        (which groups' turns actually get looked up/recorded) are filtered by
        `dispatch_gids` -- never the shuffle loops themselves."""
        super().__init__()
        self.personas = personas
        self.cfg = cfg
        self.n_rounds = n_rounds
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.model = model
        self.seed = seed
        self.rng = rng or random.Random(seed)
        self._groups_override = groups
        self.groups: list = []
        self.dispatch_groups: list = []
        self._dispatch_gids = set(dispatch_gids) if dispatch_gids is not None else None
        # include_label defaults to True (2026-07-16, faithfulness-panel pass 3,
        # universal-default scope addition, Khang's ruling): a values-seeded
        # persona should know which society it's from, and a constant seeding
        # recipe across all three games (Herrmann, Romano, Dorrough -- the
        # latter two already default True per R-D1/D2-completion) removes a
        # cross-game confound (persona construction is the controlled
        # variable). `include_label=True, label=None` -> `render_seed` renders
        # the respondent's own congruent society as an identity line in the
        # PERSONA BLOCK ONLY (block2 -- "You are from {country}."); it is
        # passed straight through to `build_fixed_groups` below, which is the
        # actual call site that builds each agent's `block2` -- this class
        # never re-renders it. Herrmann's GAME instructions (`verbatim_prompt`'s
        # block0/1, the PGG rules) take no `include_label` argument at all and
        # stay nationality-neutral exactly as the paper had them -- only the
        # persona identity line moves, never the game text.
        self.include_label = include_label

    @staticmethod
    def _cid(gid: str, idx: int) -> str:
        return _safe_cid("herrmann", gid, "p", str(idx))

    def build_conversations(self) -> dict[str, Conversation]:
        if self._groups_override is not None:
            groups = self._groups_override
        else:
            groups = build_fixed_groups(self.personas, self.cfg, self.rng,
                                        include_label=self.include_label)
        self.groups = groups   # FULL list -- see __init__'s RNG-IDENTITY HAZARD note

        if self._dispatch_gids is None:
            dispatch_groups = groups
        else:
            all_gids = {g.gid for g in groups}
            unknown = self._dispatch_gids - all_gids
            if unknown:
                raise ValueError(f"HerrmannGame: dispatch_gids {unknown} not among "
                                 f"this pool's {len(groups)} group ids -- {sorted(all_gids)}")
            dispatch_groups = [g for g in groups if g.gid in self._dispatch_gids]
        self.dispatch_groups = dispatch_groups
        self._dispatch_gid_set = {g.gid for g in dispatch_groups}

        # Value-seed provenance (logging-hardening change D): `self.personas`
        # (the [(persona_id, pool, Respondent), ...] passed to the constructor)
        # is the ONLY place the real Respondent is still reachable -- once
        # `build_fixed_groups` chunks it into `Agent(idx, persona_id, label,
        # block2)` the Respondent itself is dropped. Look it up by persona_id
        # here, before it's gone, so every emitted record can join to a real
        # seed-provenance row (or an honest all-None one if a `_groups_override`
        # test path supplies groups whose persona_ids aren't in `self.personas`).
        # Restricted to DISPATCH groups only -- a shard's own seed manifest
        # should describe only the personas it actually renders/records.
        respondent_by_pid = {pid: r for pid, _pool, r in self.personas}
        self._wave_by_pid: dict[str, Optional[str]] = {}
        self._seed_manifest = []
        for g in dispatch_groups:
            for a in g.agents:
                r = respondent_by_pid.get(a.persona_id)
                self._wave_by_pid[a.persona_id] = getattr(r, "wave", None)
                self._seed_manifest.append(build_seed_entry(
                    a.persona_id, r, block2=a.block2, seed_item_set=_SEED_ITEM_SET,
                    granularity="verbatim", include_label=self.include_label))

        convos: dict[str, Conversation] = {}
        for g in dispatch_groups:
            for a in g.agents:
                convos[self._cid(g.gid, a.idx)] = _mk_convo(g.gid, a, self.cfg, self.n_rounds)
        return convos

    def plan(self, convos: dict[str, Conversation]) -> Iterator[Turn]:
        cfg = self.cfg
        n = cfg.n_players
        n_rounds = self.n_rounds
        groups = self.groups   # FULL list -- every rng.shuffle() loop below MUST
                               # iterate this, not self.dispatch_groups, or the
                               # shared RNG desyncs from the unsharded sequence.
        dispatch = self._dispatch_gid_set   # which groups actually have convos/records
        live = list(convos.values())
        cid = self._cid

        # ---------------- N condition: n_rounds contribute-only turns ----------- #
        last_contrib = {g.gid: [None] * n for g in groups}
        # H2 fix (2026-07-16): per-(gid, idx) last-period income feedback, fed
        # into the NEXT round's contribute turn (round 1 has nothing prior, same
        # as `last_contrib`/`vector_by_gid` above). `cumulative` runs across the
        # WHOLE N condition; reset to the P lump sum at the N->P boundary.
        last_income = {g.gid: [None] * n for g in groups}
        cumulative = {g.gid: [0.0] * n for g in groups}

        for rnd in range(1, n_rounds + 1):
            vector_by_gid: dict[str, list[int]] = {}
            if rnd > 1:
                for g in groups:
                    order = list(range(n))
                    self.rng.shuffle(order)   # unlabeled re-shuffled DISPLAY order
                    vector_by_gid[g.gid] = [last_contrib[g.gid][j] for j in order]

            def _render(convo: Conversation, rnd=rnd, vector_by_gid=vector_by_gid) -> str:
                gid = convo.meta["gid"]
                idx = convo.meta["agent_idx"]
                inc = last_income[gid][idx]
                return VP.build_contribute_turn(
                    rnd, n_rounds, is_p=False,
                    contribution_vector=vector_by_gid.get(gid), cfg=cfg,
                    retained_income_last=inc[0] if inc else None,
                    project_income_last=inc[1] if inc else None,
                    period_income_last=inc[2] if inc else None,
                    cumulative_income_last=inc[3] if inc else None)

            turns = yield Turn(stage="contribute", live=live, render=_render,
                                parse=_parse_contribute(cfg), round=rnd,
                                max_tokens=self.max_tokens, temperature=self.temperature)

            cur_contrib = {g.gid: [0] * n for g in groups}
            for g in groups:
                if g.gid not in dispatch:
                    continue    # not this shard's group -- no convo/turn exists for it
                for a in g.agents:
                    convo = convos[cid(g.gid, a.idx)]
                    tr = turns[convo.convo_id]
                    c_scored, c_cont = _extract_c(tr, cfg)
                    cur_contrib[g.gid][a.idx] = c_cont
                    self._records.append(herrmann_record(
                        condition="N", city=g.city, group=g.gid, agent=a.persona_id,
                        period=rnd, contribution=c_scored, deduct=None, received_total=0,
                        outcome=tr.outcome, deduct_outcome=None,
                        raw_c=tr.raw_response, raw_d=None,
                        usage_c=tr.usage, usage_d=None,
                        prompt_c=convo.full_thread_text(), prompt_d=None,
                        turn_index=tr.turn_index, model=self.model, seed_mode="normal",
                        seed=self.seed, granularity="verbatim", include_label=self.include_label,
                        seed_wave=self._wave_by_pid.get(a.persona_id),
                        seed_item_set=_SEED_ITEM_SET,
                        seed_block2_sha256=convo.meta["block2_sha256"],
                        transport_status_c=tr.stop_reason, transport_status_d=None))
            # H2 fix: compute this round's income split + cumulative, ready for
            # the NEXT round's render (or discarded if this was the last N round).
            for g in groups:
                for a in g.agents:
                    retained, project = _income_split(cur_contrib[g.gid], a.idx, cfg)
                    period_income = retained + project
                    cumulative[g.gid][a.idx] += period_income
                    last_income[g.gid][a.idx] = (retained, project, period_income,
                                                 cumulative[g.gid][a.idx])
            last_contrib = cur_contrib

        # ---------------- N -> P transition (native, same thread) --------------- #
        # An ordinary contribute Turn (round=1, transition wording) using the SAME
        # step_batch primitive as every other round; its TurnRecord is stashed as
        # P round 1's pending contribute.
        # H-B2 fix (2026-07-16, faithfulness-panel pass 2): period `n_rounds`'s own
        # N-condition result screen (contribution vector + income feedback) was
        # never shown -- the model made the P round-1 restart contribution BLIND,
        # with no round-`n_rounds` contribution vector or income screen, though a
        # real subject saw both (SOM p.19 steps 6->7). Consumes ONE MORE
        # `rng.shuffle` per group (see the module docstring's RNG-order HAZARD) to
        # produce the same "randomly ordered list" display every other N period
        # gets; `last_income[gid][idx]` already holds period `n_rounds`'s income
        # split from the loop above.
        transition_vector_by_gid: dict[str, list[int]] = {}
        for g in groups:
            order = list(range(n))
            self.rng.shuffle(order)
            transition_vector_by_gid[g.gid] = [last_contrib[g.gid][j] for j in order]

        def _render_transition(convo: Conversation) -> str:
            gid = convo.meta["gid"]
            idx = convo.meta["agent_idx"]
            inc = last_income[gid][idx]
            return VP.build_p_transition_turn(
                cfg, n_rounds=n_rounds,
                contribution_vector=transition_vector_by_gid.get(gid),
                retained_income_last=inc[0] if inc else None,
                project_income_last=inc[1] if inc else None,
                period_income_last=inc[2] if inc else None,
                cumulative_income_last=inc[3] if inc else None)

        turns = yield Turn(stage="contribute", live=live, render=_render_transition,
                            parse=_parse_contribute(cfg), round=1,
                            max_tokens=self.max_tokens, temperature=self.temperature)

        pending_c_tr: dict[str, TurnRecord] = {}
        cur_contrib = {g.gid: [0] * n for g in groups}
        for g in groups:
            if g.gid not in dispatch:
                continue
            for a in g.agents:
                convo = convos[cid(g.gid, a.idx)]
                tr = turns[convo.convo_id]
                pending_c_tr[convo.convo_id] = tr
                _, c_cont = _extract_c(tr, cfg)
                cur_contrib[g.gid][a.idx] = c_cont
        last_contrib = cur_contrib

        # ---------------- P condition: n_rounds x (contribute, deduct) ---------- #
        recv_last = {g.gid: [0] * n for g in groups}
        # H2 fix (2026-07-16): P-condition per-(gid, idx) last-period income
        # feedback (SOM p.16-17's income screen), fed into round>1's contribute
        # turn. `cumulative` restarts from the lump sum at the N->P boundary
        # (SOM p.15) -- a FRESH counter, not carried over from N's cumulative.
        last_income_p = {g.gid: [None] * n for g in groups}
        cumulative_p = {g.gid: [float(P_LUMP_SUM)] * n for g in groups}

        for rnd in range(1, n_rounds + 1):
            if rnd > 1:
                vector_by_gid = {}
                for g in groups:
                    order = list(range(n))
                    self.rng.shuffle(order)
                    vector_by_gid[g.gid] = [last_contrib[g.gid][j] for j in order]

                def _render(convo: Conversation, rnd=rnd, vector_by_gid=vector_by_gid) -> str:
                    gid = convo.meta["gid"]
                    idx = convo.meta["agent_idx"]
                    inc = last_income_p[gid][idx]
                    return VP.build_contribute_turn(
                        rnd, n_rounds, is_p=True,
                        contribution_vector=vector_by_gid.get(gid),
                        received_last=recv_last[gid][idx], cfg=cfg,
                        retained_income_last=inc[0] if inc else None,
                        project_income_last=inc[1] if inc else None,
                        costs_assigned_last=inc[2] if inc else None,
                        period_income_last=inc[3] if inc else None,
                        cumulative_income_last=inc[4] if inc else None)

                turns = yield Turn(stage="contribute", live=live, render=_render,
                                    parse=_parse_contribute(cfg), round=rnd,
                                    max_tokens=self.max_tokens, temperature=self.temperature)
                for convo in live:
                    pending_c_tr[convo.convo_id] = turns[convo.convo_id]

                cur_contrib = {g.gid: [0] * n for g in groups}
                for g in groups:
                    if g.gid not in dispatch:
                        continue
                    for a in g.agents:
                        convo = convos[cid(g.gid, a.idx)]
                        _, c_cont = _extract_c(pending_c_tr[convo.convo_id], cfg)
                        cur_contrib[g.gid][a.idx] = c_cont
                last_contrib = cur_contrib

            # ---- deduct stage (every P round, including round 1) ----
            round_labels = {g.gid: round_label_permutation(self.seed, "P", rnd, g.gid, n)
                            for g in groups}

            def _render_deduct(convo: Conversation, round_labels=round_labels,
                               last_contrib=last_contrib) -> str:
                gid = convo.meta["gid"]
                idx = convo.meta["agent_idx"]
                labs = round_labels[gid]
                others = [(labs[j], last_contrib[gid][j]) for j in range(n) if j != idx]
                return VP.build_deduct_turn(others, cfg=cfg)

            dturns = yield Turn(stage="deduct", live=live, render=_render_deduct,
                                 parse=_make_deduct_parser(round_labels, cfg), round=rnd,
                                 max_tokens=self.max_tokens, temperature=self.temperature)

            label_to_idx = {g.gid: {round_labels[g.gid][j]: j for j in range(n)} for g in groups}
            recv_now = {g.gid: [0] * n for g in groups}
            deducts = {g.gid: [dict() for _ in range(n)] for g in groups}
            for g in groups:
                if g.gid not in dispatch:
                    continue
                for a in g.agents:
                    convo = convos[cid(g.gid, a.idx)]
                    d_tr = dturns[convo.convo_id]
                    pr = d_tr.parsed
                    d: dict[str, int] = {}
                    if d_tr.outcome == OK and pr.action and "deduct" in pr.action:
                        for lab, pts in pr.action["deduct"].items():
                            j = label_to_idx[g.gid].get(lab)
                            p = max(0, min(cfg.max_deduct_per_target, int(pts)))
                            if j is not None and j != a.idx and p > 0:
                                d[g.agents[j].persona_id] = p
                                recv_now[g.gid][j] += p
                    deducts[g.gid][a.idx] = d

            for g in groups:
                if g.gid not in dispatch:
                    continue
                for a in g.agents:
                    convo = convos[cid(g.gid, a.idx)]
                    c_tr = pending_c_tr[convo.convo_id]
                    d_tr = dturns[convo.convo_id]
                    c_scored, _ = _extract_c(c_tr, cfg)
                    self._records.append(herrmann_record(
                        condition="P", city=g.city, group=g.gid, agent=a.persona_id,
                        period=rnd, contribution=c_scored,
                        deduct=deducts[g.gid][a.idx], received_total=recv_now[g.gid][a.idx],
                        outcome=c_tr.outcome, deduct_outcome=d_tr.outcome,
                        raw_c=c_tr.raw_response, raw_d=d_tr.raw_response,
                        usage_c=c_tr.usage, usage_d=d_tr.usage,
                        prompt_c=convo.full_thread_text(), prompt_d=convo.full_thread_text(),
                        turn_index=c_tr.turn_index, model=self.model, seed_mode="normal",
                        seed=self.seed, granularity="verbatim", include_label=self.include_label,
                        seed_wave=self._wave_by_pid.get(a.persona_id),
                        seed_item_set=_SEED_ITEM_SET,
                        seed_block2_sha256=convo.meta["block2_sha256"],
                        transport_status_c=c_tr.stop_reason, transport_status_d=d_tr.stop_reason))

            # H2 fix: this round's income split + deduction costs/reduction +
            # clamped period income + cumulative -- ready for the NEXT round's
            # render (SOM p.16-17's exact clamp: max(0, first_stage - impact*
            # received) - costs_assigned; see games.pgg_environment's deep-reaudit
            # item 1 for the same clamp already applied on the legacy path).
            for g in groups:
                for a in g.agents:
                    retained, project = _income_split(last_contrib[g.gid], a.idx, cfg)
                    costs_assigned = sum(deducts[g.gid][a.idx].values()) * cfg.deduct_cost
                    income_reduction = recv_now[g.gid][a.idx] * cfg.deduct_impact
                    period_income_p = max(0.0, retained + project - income_reduction) - costs_assigned
                    cumulative_p[g.gid][a.idx] += period_income_p
                    last_income_p[g.gid][a.idx] = (retained, project, costs_assigned,
                                                   period_income_p, cumulative_p[g.gid][a.idx])

            recv_last = recv_now
