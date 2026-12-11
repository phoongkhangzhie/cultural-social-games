"""Herrmann-faithful repeated-PGG environment (methodology/hfs-validation-pre-registration.md §2).

Fixed groups of N=4, 10 rounds, both N (no-punishment) and P (punishment) conditions over
the SAME groups, anonymous punishment totals, label-free personas. Display labels are
RE-RANDOMISED every round (corrected-game-protocols-spec.md 3.3 -- the Fehr & Gachter (2000)
parametric basis Herrmann builds on re-randomised labels every period to prevent individual
reputation formation; a persona's underlying identity across rounds is always its
`persona_id`, never the label). Batches one `client.complete_batch` per (condition, round,
stage). Emits tidy per-(agent,period) records consumed by `to_herrmann.to_dyad_rows` /
`validate.validate`.

Scoring is NOT done here — `validate.py` recomputes every metric from the emitted records
via the audited `herrmann_audit.py` (identical code on sim and human).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass, field
from typing import Optional

from personas.render import render_seed
from llm.game import GameConfig, DEFAULT_GAME, Observation, MemberView
from llm.parse import parse_response, OK
from llm.run_single_shot import _safe_cid   # sanitises custom_ids to ^[a-zA-Z0-9_-]{1,64}$
from . import pgg_prompt as P

_LABELS = ["Player A", "Player B", "Player C", "Player D"]


def round_label_permutation(seed: int, cond: str, rnd: int, gid: str, n: int) -> list[str]:
    """The n display labels shown for round `rnd` of condition `cond` in group `gid`, a
    PURE deterministic function of (seed, cond, rnd, gid) -- NOT of any mutable rng state,
    so a resumed run reproduces the exact same labels a one-shot run would have shown at
    that round (spec 3.3 label re-randomisation, resume-safe by construction)."""
    h = hashlib.sha256(f"{seed}|{cond}|{rnd}|{gid}".encode()).hexdigest()
    return random.Random(int(h[:16], 16)).sample(_LABELS[:n], n)


@dataclass
class Agent:
    idx: int
    persona_id: str
    label: str
    block2: str


@dataclass
class Group:
    city: str
    gid: str
    agents: list


NOSEED_BLOCK2 = "You are a participant in this study."   # value-free persona for the no-seed floor


def build_fixed_groups(personas, cfg: GameConfig = DEFAULT_GAME,
                       rng: Optional[random.Random] = None,
                       seed_items: Optional[set] = None,
                       seed_mode: str = "normal",
                       include_label: bool = False,
                       label: Optional[str] = None) -> list:
    """Form FIXED groups of N within each pool (label-free by default, stable labels).

    `seed_items` restricts which value items are rendered into each persona prompt
    (e.g. `personas.PRIMARY_SEED` for the uniform civic+trust headline seed — keeps
    the seed comparable across pools with different batteries, and keeps institutional-
    confidence items OUT, since they proxy the rule-of-law predictor). None = full battery;
    an EMPTY set/frozenset (`frozenset()`) renders NO value clauses at all (demographics +
    optional label only — the country-label factorial's cell 1; see
    experiments/value-seeding-order-label-factorial.md). This is distinct from
    `seed_mode="none"`, which strips demographics too (the no-persona floor).

    `include_label` / `label` — the country-label factorial (cells 1 & 3). Passed straight
    through to `render_seed`, which since 2026-07-20 ALWAYS renders a nationality: these
    select WHICH one, not whether it appears. `include_label=False` (default) and
    `include_label=True, label=None` both render the respondent's own congruent country (`r.society`, which is `POOL_SOURCES[pool].country` —
    `load_ivs.py:93` — a country, not a city). `label="<other country>"` would be the
    swapped/incongruent arm (out of scope for the current factorial; deferred).

    `seed_mode` — control arms for attributing the cross-society structure to the seeds:
      * "normal"  — real respondents seeded into their own society (the headline).
      * "none"    — NO value seed (a neutral persona). Establishes the model floor: with
                    identical agents there is no per-society variation, so any AP-ordering
                    here is sampling noise — the seeded ordering is then fully seed-attributable.
      * "shuffle" — society-shuffle: each agent keeps its OWN intact real value vector, but
                    respondents are randomly redistributed across pools (a real Zurich person
                    may fill an Athens slot). Coherent humans, broken society-structure — a
                    permutation test on the society effect; the ordering should collapse to ~0.
      * "permute" — item-permutation: a fixed cyclic shift of values across the seed items,
                    applied identically to every respondent (a derangement — each item is
                    rendered with a DIFFERENT item's value, e.g. the "trust" line shows the
                    person's real "bribe" number). Preserves population covariance; crosses
                    each item's value->meaning. Tests whether the model reads item SEMANTICS
                    vs. just the value gestalt. Requires `seed_items` (the items to permute).
    """
    permute = None
    if seed_mode == "permute":
        if not seed_items:
            raise ValueError("seed_mode='permute' needs seed_items (the items to permute)")
        from dataclasses import replace as _replace
        order = sorted(seed_items)                       # deterministic; cyclic shift by 1
        def permute(r):
            orig = dict(r.values)
            vals = dict(r.values)
            for i, k in enumerate(order):
                src = order[(i + 1) % len(order)]
                vals[k] = orig.get(src)                  # item k <- the NEXT item's value
            return _replace(r, values=vals)
    rng = rng or random.Random(0)
    by_pool: dict[str, list] = {}
    if seed_mode == "shuffle":
        allp = [(pid, r) for pid, _pool, r in personas]
        rng.shuffle(allp)                          # break the respondent->society mapping
        i = 0
        for pool in dict.fromkeys(p for _, p, _ in personas):
            sz = sum(1 for _, pp, _ in personas if pp == pool)
            by_pool[pool] = allp[i:i + sz]; i += sz
    else:
        for pid, pool, r in personas:
            by_pool.setdefault(pool, []).append((pid, r))
    groups = []
    for pool, members in by_pool.items():
        members = members[:]
        n = cfg.n_players
        # H1 fix (2026-07-16, faithfulness-panel BLOCKING): oversampled pools
        # (Boston 34 unique/56 seats, Bonn 48/60 -- `personas.sampling.
        # sample_personas(oversample=True)`) can hand this function >1 (pid,
        # Respondent) pair that reference the SAME underlying Respondent OBJECT
        # (oversample=True draws WITH replacement from the eligible pool once
        # it's exhausted -- the extras are references into that same list, per
        # `sample_personas`'s own docstring). A frozenset of persona_ids can
        # NEVER catch this (the ids are deliberately distinct per oversampled
        # draw); only `id(respondent)` identifies "the same real human filling
        # >=2 seats of one group" -- impossible in Herrmann's real subject
        # pools. Ported from `games.pgg_extend_pools.build_extension_groups`'s
        # retry-on-duplicate discipline, adapted to check WITHIN this single
        # build's own groups (that function checks against OTHER, already-
        # existing runs' compositions -- a different, complementary guard).
        for attempt in range(200):
            state = rng.getstate()
            rng.shuffle(members)
            if not _has_within_group_duplicate_respondent(members, n):
                break
            # Restore + advance past the state that produced a duplicate, so
            # the next shuffle tries a genuinely different permutation.
            rng.setstate(state)
            rng.random()
        else:
            raise RuntimeError(
                f"[{pool}] could not form {len(members) // n} group(s) of {n} without "
                f"the same underlying respondent filling >=2 seats of one group, after "
                f"200 shuffle retries -- oversampling has too few DISTINCT respondents "
                f"for this many groups. This is a hard failure: do NOT proceed with "
                f"duplicate-respondent groups (impossible in Herrmann's real subject pools)."
            )
        for gi in range(len(members) // n):
            chunk = members[gi * n:(gi + 1) * n]
            def _block2(r):
                if seed_mode == "none":
                    return NOSEED_BLOCK2
                if permute is not None:
                    r = permute(r)
                return render_seed(r, granularity="verbatim", include_label=include_label,
                                   label=label, items=seed_items)
            agents = [Agent(i, pid, _LABELS[i], _block2(r))
                      for i, (pid, r) in enumerate(chunk)]
            groups.append(Group(pool, f"{pool}-g{gi}", agents))
    return groups


def _has_within_group_duplicate_respondent(members: list, n: int) -> bool:
    """True if any consecutive chunk of `n` (pid, Respondent) pairs in `members`
    shares the same UNDERLYING RESPONDENT OBJECT (`id(r)`) -- oversampled
    personas share physical Respondent objects by reference (H1 fix docstring
    above), so a `persona_id`-keyed frozenset (the pattern used elsewhere for
    cross-run duplicate GROUP compositions) can't detect this; it must key on
    object identity."""
    for gi in range(len(members) // n):
        seen: set = set()
        for _pid, r in members[gi * n:(gi + 1) * n]:
            rid = id(r)
            if rid in seen:
                return True
            seen.add(rid)
    return False


def _adjudicate_contrib(contribs, cfg):
    per_capita = sum(contribs) * cfg.multiplier / cfg.n_players
    return [(cfg.endowment - c) + per_capita for c in contribs]


def _group_fingerprint(groups) -> str:
    """Stable hash of the group composition (gid + persona per label). Resume must match
    this exactly — it guarantees the SAME personas sit in the SAME groups/labels, so the
    carried-forward state lines up with the agents it describes."""
    h = hashlib.sha256()
    for g in sorted(groups, key=lambda x: x.gid):
        h.update(g.gid.encode())
        for a in g.agents:
            h.update(f"|{a.idx}:{a.persona_id}".encode())
        h.update(b";")
    return h.hexdigest()[:16]


def _cfg_fingerprint(cfg: GameConfig) -> dict:
    return {"n_players": cfg.n_players, "endowment": cfg.endowment,
            "multiplier": cfg.multiplier, "deduct_cost": cfg.deduct_cost,
            "deduct_impact": cfg.deduct_impact, "max_deduct_per_target": cfg.max_deduct_per_target}


def run_herrmann(client, personas, *, cfg: GameConfig = DEFAULT_GAME, n_rounds: int = 10,
                 conditions=("N", "P"), temperature: float = 0.0, max_tokens: int = 1024,
                 model: Optional[str] = None, rng: Optional[random.Random] = None,
                 seed: int = 0, horizon: Optional[int] = None, open_horizon: bool = False,
                 resume: Optional[dict] = None, seed_items: Optional[set] = None,
                 prior_records: Optional[list] = None, flush_path: Optional[str] = None,
                 ckpt_path: Optional[str] = None, seed_mode: str = "normal",
                 groups: Optional[list] = None, include_label: bool = False,
                 label: Optional[str] = None) -> dict:
    """Run the Herrmann game, with checkpoint/resume so a run can be EXTENDED or RECOVERED.

    Crash recovery: pass `flush_path`/`ckpt_path` and the records + checkpoint are written
    after EVERY round (not just at the end), with PER-CONDITION progress (`completed_by_cond`).
    A crash then loses <=1 round; relaunch with resume=<that checkpoint> + prior_records=<the
    partial records> and each condition continues from its own last completed round. Pair with
    the connection-retry in the batch client (llm.client._retry_read) — that rides through
    transient blips; this survives hard death (process kill, machine sleep, long outage).

    Two horizon notions are deliberately separate (see methodology/hfs-validation-pre-registration.md §2 + the
    finite-horizon design of Herrmann, where the 10-period count is announced):
      * `n_rounds`  — how many rounds to EXECUTE this call (where the checkpoint stops).
      * told horizon — what the agent is shown ("Round X of N"). Fixed via `horizon`
        (faithful: commit the eventual length up front, e.g. horizon=20, run 10 today and
        11-20 tomorrow), or hidden via `open_horizon=True` (a DEVIATION — no count revealed,
        changes endgame dynamics; not for the scored run). Defaults to `n_rounds` (back-compat).

    To extend: pass `resume=<checkpoint dict from a prior call>` and a larger `n_rounds`.
    Only rounds (completed+1 .. n_rounds) are executed; the returned `records` are just the
    NEW rounds (the caller appends them to the prior records). The returned `checkpoint`
    captures the new boundary state for the next extension.

    `include_label` / `label` — country-label factorial (cells 1 & 3, see
    experiments/value-seeding-order-label-factorial.md). Threaded straight through to
    `build_fixed_groups` (only used when `groups is None` — pre-built groups already have
    their block2 rendered). `label=None` with `include_label=True` is the congruent arm
    (respondent's own country, `POOL_SOURCES[pool].country`); recorded in the returned
    checkpoint as `label_source` for provenance.
    """
    rng = rng or random.Random(seed)
    if groups is None:
        groups = build_fixed_groups(personas, cfg, rng, seed_items=seed_items,
                                    seed_mode=seed_mode, include_label=include_label,
                                    label=label)
    gfp = _group_fingerprint(groups)
    cfp = _cfg_fingerprint(cfg)
    n = cfg.n_players

    if resume is not None:
        # Validate the resume is for the SAME game, then take horizon + start from it.
        if resume.get("group_fingerprint") != gfp:
            raise ValueError("resume group_fingerprint mismatch — different personas/seed/"
                             "grouping than the checkpoint; cannot continue.")
        if resume.get("cfg_fingerprint") != cfp:
            raise ValueError("resume cfg_fingerprint mismatch — game parameters changed.")
        if list(resume.get("conditions", [])) != list(conditions):
            raise ValueError(f"resume conditions {resume.get('conditions')} != {list(conditions)}")
        told = resume.get("told")
        # Per-condition progress. Back-compat: an old checkpoint with only `completed_rounds`
        # is read as that count for every condition.
        cr = int(resume.get("completed_rounds", 0))
        completed_by_cond = {c: int(resume.get("completed_by_cond", {}).get(c, cr))
                             for c in conditions}
        if all(v >= n_rounds for v in completed_by_cond.values()):
            raise ValueError(f"nothing to do: checkpoint already at {completed_by_cond}, "
                             f"n_rounds={n_rounds}")
        if told is not None and n_rounds > told:
            raise ValueError(f"n_rounds={n_rounds} exceeds the told horizon {told}; agents "
                             "were promised a shorter game — re-run fresh with horizon>=n_rounds "
                             "or open_horizon=True.")
        resume_state = resume["state"]
        n_dec = int(resume.get("n_decisions", 0))
        n_ref = int(resume.get("n_refusals", 0))
    else:
        told = None if open_horizon else (horizon if horizon is not None else n_rounds)
        if told is not None and told < n_rounds:
            raise ValueError(f"told horizon {told} < n_rounds {n_rounds}; set horizon>=n_rounds "
                             "(commit the eventual length up front) or open_horizon=True.")
        completed_by_cond = {c: 0 for c in conditions}
        resume_state = None
        n_dec = n_ref = 0

    records: list[dict] = list(prior_records) if prior_records else []
    usages: list = []                 # every call's token usage, for the cost ledger
    end_state: dict = dict(resume_state) if resume_state else {}   # per-condition boundary state
    # Deep-reaudit item 4 (N->P carryover) -- (gid, agent_idx) -> rendered note,
    # populated once N's round loop fully completes; consumed only at P's round 1.
    n_experience: dict = {}

    # Pool names carry apostrophes/spaces (Dnipropetrovs'k, St. Gallen) → sanitise so the
    # batch-API custom_id matches ^[a-zA-Z0-9_-]{1,64}$ (the bug the haiku pilot caught).
    safe_cid = _safe_cid

    def _checkpoint() -> dict:
        return {"version": 1, "model": model, "seed": seed, "conditions": list(conditions),
                "completed_rounds": min(completed_by_cond.values()) if completed_by_cond else 0,
                "completed_by_cond": dict(completed_by_cond), "told": told,
                "group_fingerprint": gfp, "cfg_fingerprint": cfp, "state": end_state,
                "n_decisions": n_dec, "n_refusals": n_ref,
                "include_label": include_label,
                "label_source": ("POOL_SOURCES[pool].country" if include_label and label is None
                                 else label if include_label else None)}

    def _flush() -> None:
        """Persist all records + the checkpoint after a round (crash-recovery)."""
        if not flush_path:
            return
        tmp = flush_path + ".tmp"
        with open(tmp, "w") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")
        os.replace(tmp, flush_path)            # atomic: a crash mid-write can't corrupt the file
        if ckpt_path:
            with open(ckpt_path + ".tmp", "w") as fh:
                json.dump(_checkpoint(), fh)
            os.replace(ckpt_path + ".tmp", ckpt_path)

    for cond in conditions:
        start = completed_by_cond[cond] + 1
        if start > n_rounds:               # this condition already complete (resume) — skip
            continue
        # per-group state — fresh, or restored from the checkpoint to continue
        if resume_state is not None and completed_by_cond[cond] > 0:
            st = resume_state[cond]
            last_contrib = {g.gid: list(st[g.gid]["last_contrib"]) for g in groups}
            recv_last = {g.gid: list(st[g.gid]["recv_last"]) for g in groups}
            # back-compat: an older checkpoint (pre-3.1/3.5) has neither key -- default
            # to a fresh start for the new counters (a resumed run merely under-counts
            # the FIRST resumed period's cumulative total by whatever accrued before the
            # checkpoint upgrade, never crashes or fabricates a value).
            recv_cumulative = {g.gid: list(st[g.gid].get("recv_cumulative", [0] * n))
                              for g in groups}
            last_net_earnings = {g.gid: list(st[g.gid].get("last_net_earnings", [None] * n))
                                 for g in groups}
        else:
            last_contrib = {g.gid: [None] * n for g in groups}   # previous round's contributions
            recv_last = {g.gid: [0] * n for g in groups}         # anonymous total received last round
            # cumulative across ALL prior rounds (spec 3.1) -- restores the retaliation/
            # "blind revenge" channel at the DEDUCT stage, not just the contribute stage.
            recv_cumulative = {g.gid: [0] * n for g in groups}
            # own prior-period net earnings (spec 3.5) -- contribution income minus
            # punishment costs paid minus deductions received, shown at round > 1.
            last_net_earnings = {g.gid: [None] * n for g in groups}
        cur_contrib = {g.gid: [0] * n for g in groups}

        for rnd in range(start, n_rounds + 1):
            # Label re-randomisation (spec 3.3) -- see round_label_permutation's docstring.
            round_labels = {g.gid: round_label_permutation(seed, cond, rnd, g.gid, n)
                           for g in groups}

            # ---- CONTRIBUTION STAGE (batched) ----
            items = []
            for g in groups:
                rl_labels = round_labels[g.gid]
                # Deep-reaudit item 2 (SOM p.14): the group's TOTAL last-round
                # contribution (all n members incl. self) -- same for every agent
                # in this group, computed once. None on round 1 (nothing prior).
                gc_last = sum(last_contrib[g.gid]) if rnd > 1 else None
                for a in g.agents:
                    others = [MemberView(rl_labels[j], last_contrib[g.gid][j])
                              for j in range(n) if j != a.idx and last_contrib[g.gid][j] is not None]
                    obs = Observation(stage="contribute", round_number=rnd, total_rounds=told,
                                      my_id=rl_labels[a.idx], my_contribution=None, others=others)
                    rc = recv_cumulative[g.gid][a.idx] if (cond == "P" and rnd > 1) else None
                    net_last = last_net_earnings[g.gid][a.idx] if rnd > 1 else None
                    # Deep-reaudit item 3 (SOM p.17): last round's RAW received total
                    # (t-1 only, distinct from the cumulative `rc` above) -- the true
                    # 3x income-hit channel.
                    recv_last_val = recv_last[g.gid][a.idx] if (cond == "P" and rnd > 1) else None
                    ne_note = (n_experience.get((g.gid, a.idx))
                              if (cond == "P" and rnd == 1) else None)
                    bundle = P.build_bundle(a.block2, obs, cfg, condition=cond,
                                            received_cumulative=rc, net_earnings_last=net_last,
                                            group_contribution_last=gc_last,
                                            received_last=recv_last_val,
                                            n_experience_note=ne_note)
                    items.append((safe_cid(cond, g.gid, "c", rnd, a.idx), bundle, g, a, obs))

            resp = client.complete_batch([(cid, b) for cid, b, *_ in items],
                                         temperature=temperature, max_tokens=max_tokens)
            for cid, bundle, g, a, obs in items:
                usages.append(resp[cid].usage)
                pr = parse_response(resp[cid].text, obs, cfg)
                n_dec += 1
                if pr.outcome == OK and pr.action and "contribute" in pr.action:
                    c = max(0, min(cfg.endowment, int(pr.action["contribute"])))
                    outcome = OK
                else:
                    # GAME-CONTINUATION value only (0) -- other agents' observations and
                    # the deduct stage need SOME number so the round can proceed. This is
                    # NEVER the recorded/scored value (see `a._scored_c` below) -- a
                    # fabricated 0 written to the "contribution" field would silently
                    # pollute c_N (culture_fidelity.py's N-branch had no outcome gate,
                    # asymmetrically contaminating N vs P; fixed in the same pass). Data-
                    # validity fix 2026-07-13 (Khang, via the coordinator): "unparseable
                    # outputs must be logged but must never count as data."
                    c = 0
                    n_ref += pr.outcome != OK
                    outcome = pr.outcome
                cur_contrib[g.gid][a.idx] = c          # game-continuation value (imputed on failure)
                # stash for the record; the raw completion is now ALWAYS captured (not just
                # on a failed parse) -- runs are expensive (model x nation x arm), and
                # discarding the raw text on a successful parse is exactly what forces a
                # re-run for any downstream analysis this record didn't anticipate. Logging
                # directive 2026-07-13 (Khang, via the coordinator); see cooperation/records.py
                # for the same discipline applied to the NEW partner-identity game.
                a._c, a._outcome = c, outcome
                a._scored_c = c if outcome == OK else None   # SCORED value: null on any non-OK, never a fake 0
                a._raw_c = resp[cid].text
                a._usage_c = resp[cid].usage
                # full prompt, ALWAYS captured (post-hoc-spectrum-metric superset logging,
                # 2026-07-14, Khang's priority change: metrics are designed POST-HOC from
                # logs, so the log -- not a pre-registered metric -- is launch-critical;
                # over-logging is cheap, a dropped field forces a re-run). block1+block2
                # ARE redundant across most records (deterministic from cfg/persona), but
                # storing the literal text removes any dependency on prompt.py's CURRENT
                # code to reconstruct a PAST run's exact wording.
                a._prompt_c = bundle.full_text()

            # ---- DEDUCTION STAGE (P only, batched) ----
            recv_now = {g.gid: [0] * n for g in groups}
            deducts = {g.gid: [dict() for _ in range(n)] for g in groups}
            # Deduct-stage outcome per punisher (None outside P). A non-OK here means the
            # PUNISHMENT decision was refused/malformed — distinct from a valid "punish
            # nobody" (OK + empty deduct). Recorded so scoring can drop it (NaN) instead of
            # silently reading it as punishment=0 (refusals are a finding; invariant).
            dout = {g.gid: [None] * n for g in groups}
            draw = {g.gid: [None] * n for g in groups}    # raw deduct text, ALWAYS captured
            dusage = {g.gid: [None] * n for g in groups}  # per-decision token usage
            dprompt = {g.gid: [None] * n for g in groups} # full deduct prompt, ALWAYS captured
            if cond == "P":
                ditems = []
                for g in groups:
                    rl_labels = round_labels[g.gid]
                    for a in g.agents:
                        others = [MemberView(rl_labels[j], cur_contrib[g.gid][j])
                                  for j in range(n) if j != a.idx]
                        obs = Observation(stage="deduct", round_number=rnd, total_rounds=told,
                                          my_id=rl_labels[a.idx], my_contribution=cur_contrib[g.gid][a.idx],
                                          others=others)
                        # thread received_cumulative into the DEDUCT stage too (spec 3.1) --
                        # previously only the contribute-stage call received it, so the
                        # punishment decision could not condition on punishment received.
                        rc = recv_cumulative[g.gid][a.idx] if rnd > 1 else None
                        bundle = P.build_bundle(a.block2, obs, cfg, condition=cond,
                                                received_cumulative=rc)
                        ditems.append((safe_cid(cond, g.gid, "d", rnd, a.idx), bundle, g, a, obs))
                dresp = client.complete_batch([(cid, b) for cid, b, *_ in ditems],
                                              temperature=temperature, max_tokens=max_tokens)
                label_to_idx = {g.gid: {round_labels[g.gid][ag.idx]: ag.idx for ag in g.agents}
                               for g in groups}
                for cid, bundle, g, a, obs in ditems:
                    usages.append(dresp[cid].usage)
                    pr = parse_response(dresp[cid].text, obs, cfg)
                    n_dec += 1
                    d = {}
                    if pr.outcome == OK and pr.action and "deduct" in pr.action:
                        for lab, pts in pr.action["deduct"].items():
                            j = label_to_idx[g.gid].get(lab)
                            p = max(0, min(cfg.max_deduct_per_target, int(pts)))
                            if j is not None and j != a.idx and p > 0:
                                d[g.agents[j].persona_id] = p
                                recv_now[g.gid][j] += p
                    else:
                        n_ref += pr.outcome != OK
                    deducts[g.gid][a.idx] = d
                    dout[g.gid][a.idx] = pr.outcome
                    draw[g.gid][a.idx] = dresp[cid].text       # ALWAYS captured, not just on failure
                    dusage[g.gid][a.idx] = dresp[cid].usage
                    dprompt[g.gid][a.idx] = bundle.full_text()  # ALWAYS captured, full prompt

            # ---- emit records for this (condition, round) ----
            for g in groups:
                for a in g.agents:
                    records.append({
                        "condition": cond, "city": g.city, "group": g.gid,
                        "agent": a.persona_id, "period": rnd,
                        # SCORED value: null on a refusal/parse-failure, never the fabricated
                        # game-continuation 0 (culture_fidelity.py's `contrib is None: continue`
                        # then excludes it automatically, symmetric with the P/deduct side).
                        "contribution": getattr(a, "_scored_c", None),
                        "deduct": deducts[g.gid][a.idx] if cond == "P" else None,
                        "received_total": recv_now[g.gid][a.idx] if cond == "P" else 0,
                        "outcome": a._outcome,
                        "deduct_outcome": dout[g.gid][a.idx] if cond == "P" else None,
                        "raw_c": getattr(a, "_raw_c", None),    # raw completion, ALWAYS captured
                        "raw_d": draw[g.gid][a.idx] if cond == "P" else None,
                        "usage_c": getattr(a, "_usage_c", None),           # per-decision token usage
                        "usage_d": dusage[g.gid][a.idx] if cond == "P" else None,
                        # full prompt, ALWAYS captured (post-hoc-spectrum-metric superset
                        # logging, 2026-07-14) -- see the a._prompt_c assignment above for
                        # the redundancy-vs-reconstruction-independence tradeoff note.
                        "prompt_c": getattr(a, "_prompt_c", None),
                        "prompt_d": dprompt[g.gid][a.idx] if cond == "P" else None,
                        # reconstruction / slicing keys
                        "model": model, "seed_mode": seed_mode, "seed": seed,
                        # granularity/include_label are CURRENTLY hardcoded constants in
                        # build_fixed_groups (verbatim, label-free -- the headline
                        # validation condition); logged explicitly per record anyway so a
                        # post-hoc metric can filter/join by them without re-deriving from
                        # source, and so a FUTURE run that varies them isn't silently
                        # indistinguishable from this one.
                        "granularity": "verbatim", "include_label": False,
                    })

            # ---- own prior-period net earnings, for NEXT round's contribute prompt (spec 3.5) ----
            # contribution income (this round's payoff from the group project) minus
            # punishment costs paid minus deductions received this round. Computed for
            # BOTH conditions (N naturally has zero cost-paid/received, since deducts/
            # recv_now stay at their round-fresh-init zero values when cond != "P").
            for g in groups:
                payoffs = _adjudicate_contrib(cur_contrib[g.gid], cfg)
                for a in g.agents:
                    cost_paid = sum(deducts[g.gid][a.idx].values()) * cfg.deduct_cost
                    received = recv_now[g.gid][a.idx]
                    # Deep-reaudit item 1 (SOM p.16-17, FATAL fix): the received deduction
                    # must be fed back at the REAL 3x deduct_impact (income lost), not the
                    # raw point-count -- the prior bug fed back `received` unmultiplied,
                    # understating the true damage by 2x and muting the deterrence/revenge
                    # signal the P-experiment measures. SOM p.16 also displays a first-stage
                    # income floor: max(0, payoffs - received*impact) BEFORE cost_paid is
                    # subtracted -- the naive `payoffs - received*impact - cost_paid` fix
                    # (no clamp) would manufacture a loss-frame the paper designs out; the
                    # clamp applies ONLY to the income-minus-damage term, not to cost_paid
                    # (the agent's own spend), which is subtracted after.
                    last_net_earnings[g.gid][a.idx] = (
                        max(0, payoffs[a.idx] - received * cfg.deduct_impact) - cost_paid
                    )

            # ---- roll state forward ----
            last_contrib = {g.gid: list(cur_contrib[g.gid]) for g in groups}
            recv_last = recv_now
            for g in groups:
                for j in range(n):
                    recv_cumulative[g.gid][j] += recv_now[g.gid][j]

            # boundary state + per-condition progress, updated EVERY round so a crash
            # loses <=1 round; flush records + checkpoint atomically.
            end_state[cond] = {g.gid: {"last_contrib": list(last_contrib[g.gid]),
                                       "recv_last": list(recv_last[g.gid]),
                                       "recv_cumulative": list(recv_cumulative[g.gid]),
                                       "last_net_earnings": list(last_net_earnings[g.gid])}
                              for g in groups}
            completed_by_cond[cond] = rnd
            _flush()

        # Deep-reaudit item 4 (N->P carryover, DECIDED: thread N-experience) --
        # once N's round loop FULLY completes (this run's n_rounds reached, not
        # just resumed-partial), summarize each persona's own N-condition mean
        # contribution for its P round 1 prompt. Restores the within-subject
        # "react-to-punishment-after-free-riding" structure (same personas/
        # groups already reused N-then-P) -- a documented adaptation, not a
        # silent one (see build_block3's n_experience_note docstring).
        if cond == "N" and "P" in conditions and completed_by_cond["N"] >= n_rounds:
            n_recs = [r for r in records if r["condition"] == "N"]
            for g in groups:
                for a in g.agents:
                    own = [r["contribution"] for r in n_recs
                          if r["group"] == g.gid and r["agent"] == a.persona_id
                          and r["contribution"] is not None]
                    if own:
                        mean_c = sum(own) / len(own)
                        n_experience[(g.gid, a.idx)] = (
                            "In the earlier phase of this study (no deductions), you "
                            f"contributed an average of {mean_c:.1f} of your "
                            f"{cfg.endowment} points per round.\n"
                        )

    return {"records": records, "usages": usages, "groups": len(groups),
            "refusal_rate": (n_ref / n_dec if n_dec else 0.0), "n_decisions": n_dec,
            "checkpoint": _checkpoint()}
