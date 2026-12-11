#!/usr/bin/env python3
"""
Production full-design-scale driver for the corrected 3-game sweep
.

Scales `smoke_multiturn.run_smoke`'s PROVEN server-mode path (real vLLM SERVER via
`launch_server_for_model`, `VLLMServerClient`, the `games.engine.Runner` + `Game` ABC path,
`JsonlCheckpointSink` + seed-manifest logging-hardening) from tiny-smoke caps to the FULL
registered design (`runner.design`): 14-pool/real-per-city-N/4-agent/10-round
Herrmann, 40-self-nation/real-per-nation-N parochialism (partner drawn from Romano's
fixed 15/16-available Outgroup-1/2 roster), 5-self-nation/real-per-nation-N/6-partner
stereotype-recall.

Multi-seed (2026-07-16, Khang's correction): temperature stays 0 (greedy, required for
eval reproducibility) -- so the per-seed axis is NOT a generation-sampling seed, it is the
GAME RNG seed already threaded through `HerrmannGame(seed=...)`/`build_paro_sample_full
(seed=...)`/`build_stereo_sample_full(seed=...)`: persona subsampling, Herrmann group
formation, and display-order shuffles. Each seed is an independent, fully-reproducible
design instantiation at temp=0. ONE server launch drives ALL requested seeds (no
restart-per-seed cost); each seed's records/checkpoint/seed-manifest/provenance land in
their own `<out-dir>/seed_<n>/` subdir.

S1/S2 fix (2026-07-16, faithfulness-panel BLOCKING): the per-nation/per-city N is now
the REAL, non-uniform table from each paper's own SI/SOM by default (`full_scale.
HERRMANN_N_PER_POOL_REAL`, `romano_full_n`, `dorrough_full_n`) -- a bare
invocation with no `--n-per-*` flags no longer silently uses a uniform placeholder.
Parochialism and stereotype_recall get SEPARATE per-nation tables/flags (`--n-per-
nation-paro*` / `--n-per-nation-stereo*`) -- the two papers disagree on N for the 5
overlapping nations.

Full replication per seed, ALL THREE games (2026-07-17, Khang's design change,
supersedes the Framing-2 `round(real_N / n_seeds)` aggregate-match): every seed
draws the FULL real per-nation/per-city N -- consistent with Herrmann, which was
always full-replication-per-seed. `--seeds` remains CONFIGURABLE; the FROZEN
seed list is now [0,1,2] (n_seeds=3, methodology/seed-repetition-pre-reg.md
Section 5, exact) -- a bare invocation with no `--seeds` flag runs these 3
seeds. `romano_full_n`/`dorrough_full_n` no longer take an `n_seeds` parameter
-- the per-seed N is invariant to how many seeds this invocation runs; only the
persona-subsample draw (WHICH respondents) varies by seed.

One process = one (model, game-subset, shard) combination. Intended to be launched
from a per-model SLURM job (`code/run_full_model.sbatch`) that already picked the
conda env by family and the node/GPU by the sphinx-then-jag[32-39] policy; this
script itself only drives the already-selected GPU, launches ONE plain tp-only
vLLM server, runs the requested game(s) at full scale for every requested seed,
writes a provenance manifest per seed, and tears the server down once.

Application-level sharding (2026-07-18, `--shard-index`/`--shard-count`) --
REPLACES an abandoned vLLM `--data-parallel-size` DP fan-out design from
earlier the same day: a DP>1 server never reached `wait_ready`'s ready state
within a 1800s ceiling on this cluster's pinned vLLM 0.19.0 (confirmed live:
qwen3.5-4b's DP=1 herrmann run completed in 22m36s; the SAME model's DP=4 run
never came up within the remaining time budget) -- a single-node, finicky,
unresolved readiness bug, not worth chasing further. Instead: N INDEPENDENT
SLURM jobs per game, each a normal plain tp-only (DP=1) vLLM server -- proven
to work -- each processing a DISJOINT SHARD of that ONE game's work, merged
afterward (`runner.merge`). This scales past DP's old single-node
ceiling trivially (just submit more shard jobs, spread across nodes by the
scheduler) and sidesteps the readiness bug entirely (no server is ever asked
to be more than tp-parallel). Identity-preservation:
  * parochialism/stereotype_recall have NO shared mutable RNG across
    (persona, cell) decisions (`games.two_turn.TwoTurnGame.plan()`) -- a
    disjoint key-slice of the FULLY-built `cells_by_persona` (built with the
    unsharded seed/rng sequence) reproduces that subset byte-identically.
  * herrmann's groups share ONE `random.Random` instance for the per-round
    display-order shuffle (`games/herrmann.py`'s module docstring HAZARD) --
    sharding is by GROUP, and `HerrmannGame(dispatch_gids=...)` still
    consumes that shared RNG over the FULL, unsharded group list every round
    (dispatch/record only the shard's own groups) so each group's own
    multi-round trajectory is untouched by which OTHER groups are (or
    aren't) dispatched alongside it. See `games/tests/test_herrmann_group_
    sharding.py` for the hermetic identity proof.

Usage (on a GPU node, inside the right conda env for the model's family):
    python -m runner.run \\
        --model-path /nlp/scr/phoongkz/models/qwen3-1.7b --model-name qwen3-1.7b \\
        --wvs /path/to/Trends_VS_1981_2022_Stata_v4_1.dta \\
        --evs /path/to/ZA7503_v3-0-0.dta \\
        --tp 1 --max-model-len 32768 --seeds 0 1 2 \\
        --out-dir /nlp/scr/phoongkz/sweep_out/qwen3-1.7b
"""
from __future__ import annotations
import argparse
import json
import multiprocessing
import os
import random
import subprocess
import sys
import time
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # run as a script too

from llm.vllm_server_launch import launch_server_for_model, wait_ready, shutdown_server
from llm.run_config import get_run_config
from personas.build import build_personas
from llm.game import DEFAULT_GAME

from games.client import VLLMServerClient
from games.engine import JsonlCheckpointSink, Runner
from games.herrmann import HerrmannGame
from games.parochialism import ParochialismGame
from games.stereotype import StereotypeGame
from games.seed_manifest import write_seed_manifest, build_seed_entry

from games.pgg_environment import build_fixed_groups

from runner.design import (
    build_herrmann_personas_full, build_paro_sample_full, build_stereo_sample_full,
    build_herrmann_personas_frozen, build_paro_sample_frozen, build_stereo_sample_frozen,
    HERRMANN_N_ROUNDS, HERRMANN_N_PER_POOL_REAL, romano_full_n, dorrough_full_n,
)
from runner.provenance import capture_hardware_provenance

# Shard = (shard_index, shard_count) -- application-level sharding (2026-07-18,
# supersedes the abandoned vLLM `--data-parallel-size` fan-out; see this
# module's own docstring further down + `games/herrmann.py`'s dispatch_gids
# docstring for the identity-preservation rationale). `None` (the default
# everywhere below) means "no sharding" -- byte-identical to before this
# concept existed. `shard_count<=1` is normalized to `None` by `_normalize_shard`.
Shard = Optional[tuple]

# vLLM server readiness timeout (2026-07-18 port-collision incident
# belt-and-suspenders fix, D-071 follow-on): the PRIMARY fix for shard
# co-location failures is giving every shard job a unique port
# (`submit_model_chain.sh`) -- this timeout bump is a secondary safety
# margin for the cold-start / flashinfer-JIT case on a genuinely fresh node,
# not a substitute for that fix. Was 1800s; widened to 2700s (45 min).
WAIT_READY_TIMEOUT_S = 2700


def _normalize_shard(shard_index: Optional[int], shard_count: Optional[int]) -> Shard:
    if shard_count is None or shard_count <= 1:
        return None
    if shard_index is None or not (0 <= shard_index < shard_count):
        raise ValueError(f"shard_index must be in [0, {shard_count}) when shard_count="
                         f"{shard_count} -- got shard_index={shard_index!r}")
    return (shard_index, shard_count)


def _shard_suffix(shard: Shard) -> str:
    """Filename infix for a sharded output -- e.g. `_shard1of4` -- empty string
    when unsharded, so every existing (non-sharded) filename is UNCHANGED."""
    if shard is None:
        return ""
    idx, cnt = shard
    return f"_shard{idx}of{cnt}"


def _shard_slice(items: list, shard: Shard) -> list:
    """Deterministic, disjoint, complete interleaved partition -- `items[idx::cnt]`
    for shard `(idx, cnt)`; the identity (union across every shard_index in
    [0, cnt) recovers `items` exactly, no overlap) holds for ANY ordered list,
    independent of what's IN it -- this is used both for Herrmann's group-gid
    list and for a coop game's `cells_by_persona` key list."""
    if shard is None:
        return items
    idx, cnt = shard
    return items[idx::cnt]

# Canonical game order (2026-07-18, game-split scope addition) -- the ORDER a
# full/sequential run has always executed them in (herrmann, parochialism,
# stereotype_recall). `--games` (main()) defaults to this full set so the
# existing serial single-job path is BYTE-IDENTICAL to before this change --
# see `run_one_seed`'s docstring for the exact-preservation guarantee.
ALL_GAMES = ("herrmann", "parochialism", "stereotype_recall")


def _load_n_table(path):
    """`--n-per-pool-table`/`--n-per-nation-*-table`: an optional JSON file
    {"<pool_or_nation>": N, ...} -- an EXPLICIT override of the real per-city/
    per-nation table (e.g. a re-extraction, or a deliberately different design).
    None (not passed) falls through to the uniform-scalar override, then to the
    REAL grounded table (S1 fix, 2026-07-16, faithfulness-panel: the real table
    is now the effective LAUNCH DEFAULT, not an opt-in)."""
    if path is None:
        return None
    with open(path) as fh:
        return json.load(fh)


def _log(msg: str) -> None:
    print(f"[run_full] {msg}", flush=True)


def _default_personas_frozen() -> Optional[str]:
    """`--personas-frozen`'s CLI default -- reads `CSB_PERSONAS_FROZEN` from
    the environment at call time (never at import time, so a test can
    monkeypatch the env var and call this directly without needing to reload
    the module). `None` (unset/empty) means the pre-existing RNG-sample path
    -- byte-identical to before this flag existed."""
    return os.environ.get("CSB_PERSONAS_FROZEN") or None


def _should_force_exit_offline(backend: str, completed: bool) -> bool:
    """Pure gate for the offline post-completion hang backstop (2026-07-19,
    intermittent non-termination investigation -- see
    `_force_exit_offline_backstop`'s docstring for the full incident + root-
    cause discussion). Only ever True for `--backend offline` AND only once
    every record for this invocation is confirmed durably written (`completed`
    is set to True near the end of `main`'s try body, after the seed loop and
    every manifest write -- never inside `finally`, which also runs on the
    exception path where forcing an exit would be unsafe)."""
    return backend == "offline" and completed


def _force_exit_offline_backstop() -> None:
    """Offline-backend post-completion hang backstop (2026-07-19 investigation).

    Observed LIVE on the cluster: running gemma-2-27b offline (tp=2), 3 of 4
    herrmann shards finished generating -- their complete records were
    fsync'd to disk (JsonlCheckpointSink checkpoints every batch;
    `_write_jsonl_atomic` fsyncs+renames the final per-seed/per-game file) --
    but the SLURM jobs never exited, sitting at 100% GPU for ~6 hours with
    stdout looping "Rendering conversations 0%...5%..." / "Processed prompts
    0/N at 0.00 toks/s" forever. INTERMITTENT: the same run's gemma-4-31b
    shards completed and exited cleanly -- pointing to a race in vLLM's
    in-process tensor-parallel engine teardown (a background worker/
    EngineCore process not reliably exiting), not a deterministic bug in this
    codebase's own game loop -- `games/engine.py::Runner.run` already
    terminates deterministically via `StopIteration`, and
    `VLLMOfflineClient.close()` / `shutdown_vllm` (`llm/vllm_backend.py`)
    were only ever designed for GPU-memory RELEASE between models sharing one
    process, never a guaranteed full-process teardown -- so a stuck
    background process is left to Python's normal interpreter shutdown, which
    JOINS any non-daemon multiprocessing child before the process can exit; a
    wedged child blocks that join forever.

    This is a DEFENSIVE BACKSTOP -- NOT a pinned root cause. It is
    deliberately safe to be this aggressive because it only ever runs after
    `_should_force_exit_offline` has confirmed every record for this
    invocation is durably on disk AND `offline_client.close()` has already
    run (in `main`'s `finally`). Best-effort-terminates any lingering
    multiprocessing children first (in case that alone lets a clean exit
    happen), then unconditionally `os._exit(0)` -- skips atexit handlers,
    child-process joins, and GC `__del__` calls entirely, so a wedged vLLM
    worker/EngineCore process can no longer hold this job's SLURM allocation
    open for hours after the real work is done."""
    for child in multiprocessing.active_children():
        try:
            child.terminate()
        except Exception:
            pass
    _log("offline backend: all records durably written; forcing process exit "
        "(post-completion hang backstop -- see _force_exit_offline_backstop "
        "docstring) ...")
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(0)


def resolve_n_tables(args) -> tuple:
    """(n_per_nation_paro, n_per_nation_stereo, n_per_pool) -- S1/S2 resolution
    (2026-07-16, faithfulness-panel BLOCKING): explicit table file > explicit
    uniform scalar > the REAL grounded table (the new launch default, replacing
    the old uniform-68/20 placeholders). Parochialism and stereotype_recall
    resolve INDEPENDENTLY (S2) -- never a single shared value.

    Full replication per seed (2026-07-17, Khang's design change): `romano_full_n`/
    `dorrough_full_n` return each nation's FULL real N, undivided -- no longer a
    function of `len(args.seeds)` (a seed count no longer trades off per-seed N;
    see `runner.design.romano_full_n`'s docstring). `args.seeds` is still
    read elsewhere (the seed LIST to run), just not consulted here.

    Pulled out of `main()` as a pure function of `args` so it's unit-testable
    without invoking the GPU-launch path (`args` only needs the 6
    `n_per_nation_{paro,stereo}[-table]` / `n_per_pool[-table]` attributes,
    e.g. via `argparse.Namespace(...)`)."""
    n_per_nation_paro = (_load_n_table(args.n_per_nation_paro_table)
                        or args.n_per_nation_paro
                        or romano_full_n())
    n_per_nation_stereo = (_load_n_table(args.n_per_nation_stereo_table)
                          or args.n_per_nation_stereo
                          or dorrough_full_n())
    n_per_pool = (_load_n_table(args.n_per_pool_table)
                or args.n_per_pool
                or HERRMANN_N_PER_POOL_REAL)
    return n_per_nation_paro, n_per_nation_stereo, n_per_pool


# Per-game max_model_len defaults (2026-07-19, grounded in measured max
# prompt/output token counts over the full record set, tokenized with the
# model tokenizer, chars/tok ~= 3.85):
#   herrmann            -- max ~9,100-13,100 tokens (verbose-reasoning MoE
#                          qwen3-30b-a3b was the observed high end at ~13.1K).
#                          16384 gives ~3K headroom over that max.
#   parochialism         -- max input+output = 967 tokens over 105,600 records
#                          (Romano).
#   stereotype_recall     -- max input+output = 972 tokens over 12,300 records
#                          (Dorrough).
# Romano+Dorrough (434K of the 454K total records) were being run at the old
# uniform 16384 -- ~94% of the KV budget unused, throttling concurrency ~8x.
# 2048 is a ~2.1x safety margin over the observed 972-token max; do NOT
# default below 2048 without re-measuring (variance across the full model
# roster + a real safety cushion, not just the single measured max).
#
# herrmann RAISED 16384 -> 28672 (2026-07-20, rich-persona context-overflow
# regression fix -- see DEVLOG "HERRMANN CONTEXT-OVERFLOW REGRESSION" +
# engineer memory "context-length regression" entry for the full writeup).
# The 2026-07-19 measurement above was against the THIN persona; the rich
# frozen-persona block2 (sociodemographic + Inglehart-Welzel value block +
# anthropological frame + perspective closer, personas/render.py) is a
# much longer FIXED system-prompt component, and herrmann's Conversation
# (games/herrmann.py) genuinely accumulates the full multi-turn thread every
# period (games/engine.py's `full_thread_text()` -- confirmed by directly
# driving HerrmannGame.plan() through games.engine.Runner with the real
# rich personas from data/personas-frozen.jsonl and a fake client calibrated
# off the real thin-sweep qwen3-1.7b raw_c median (451 chars): reconstructed
# prompt_c token counts (real Qwen3/Qwen2.5/Llama-3.1/Gemma-2 tokenizers,
# measured chars/tok ~= 3.9-4.3 for this rich content, NOT the old 3.85
# generic estimate) climb from ~1.15K tokens at N round 1 to ~9.0K tokens at
# P round 10 under median-length responses alone, and the punishment (P)
# condition grows ~2x faster than N (two turns/period -- contribute+deduct
# -- vs one). The real broken run's OWN measured char lengths (DEVLOG, qwen3-
# 1.7b canary, 19,520 herrmann rows): OK median 10,442 / max 31,336 chars;
# ERROR median 25,704 / max 97,406 chars. Converting the reported ABSOLUTE
# MAX (97,406 chars) via the measured real-tokenizer ratios above gives
# ~22.8K (Llama-3.1) to ~24.5K (Gemma-2) tokens depending on tokenizer --
# 28672 covers that with a ~4-6K token margin PLUS the full 1024-token
# max_tokens generation budget herrmann actually uses
# (`HerrmannGame.__init__`'s `max_tokens: int = 1024` default, unmodified by
# `run_full.py`'s herrmann call site).
#
# OPEN QUESTION (flagged, not resolved by this raise): converting the
# reported ERROR MEDIAN (25,704 chars) via the same measured ratios gives
# only ~6.0-6.7K tokens -- well under the OLD 16384 ceiling with 1024 tokens
# of generation room to spare (15,360 available). The median failing record
# is NOT explained by a simple "this one request's prompt exceeds
# max_model_len" story; only the reported tail (the ABSOLUTE max) clearly
# does. Two live hypotheses, NEITHER verified against the real broken run's
# raw text (not available locally -- only synced canary summary stats):
#   (a) real rich-persona per-turn assistant responses are genuinely ~2-3x
#       more verbose than the thin-sweep median calibration used above
#       (plausible: the anthropological framing explicitly asks for
#       insider/emic reasoning every turn), which would make MOST P-round-3+
#       records approach the ceiling, not just a rare tail; or
#   (b) a vLLM batch-scheduling/KV-cache-contention effect (independent of
#       any single request's own prompt length) is producing some of the
#       "error" outcomes when many long-context conversations are live
#       concurrently -- in which case raising max_model_len alone will fix
#       the tail but NOT the bulk of the ~40% failure rate, and the real
#       lever would be `max_num_seqs`/`gpu_memory_utilization` tuning
#       instead (or in addition).
# Recommend verifying against a small real sample of the actual broken run's
# raw prompt_c/raw_c text (not just the summary stats) before trusting that
# this raise alone clears the ~40% failure rate at full scale -- re-run a
# SMALL shard first and inspect transport_status_c before relaunching every
# tier.
#
# parochialism/stereotype_recall RAISED 2048 -> 4096 (2026-07-20, 2nd rich-
# persona context-overflow regression -- see DEVLOG "COOP-GAME context
# overflow" + engineer memory "coop context-overflow" entry for the full
# writeup). The herrmann fix above did NOT touch these two games; the same
# rich frozen-persona block2 (sociodemographic + IW value block +
# anthropological frame + closer -- IDENTICAL render_seed() call as herrmann's)
# overflowed their unchanged 2048 default -> EMPTY generation (not a
# recoverable action-wrapper -- confirmed via `transport_status`/empty
# `raw_response`) on ~49% of parochialism and ~53% of stereotype_recall
# records for gemma-3-1b-it (DEVLOG hard numbers, rich re-run canary).
#
# Unlike herrmann, these two games are 2-turn (behavior -> expectation), NOT
# multi-round-accumulating (`games/two_turn.py`'s `TwoTurnGame` -- one
# Conversation carries exactly 2 turns, no herrmann-style per-period growth)
# -- so the context need here is BOUNDED, not open-ended, and can be sized
# from a closed-form worst case rather than an empirical tail.
#
# Measured (this session, `measure_coop_tokens.py`, NOT committed -- a one-off
# investigation script) via the REAL code path: real persona block2 text read
# back from `data/personas-frozen.jsonl` (byte-identity-checked against the
# frozen artifact by `load_frozen_units`, same personas herrmann's fix used),
# real block1 (`games.coop_verbatim_prompt.build_block1_with_examples`), real
# block3 for the worst-case-legitimate Observation (out_nation, public
# observability, the FULL named 8-country Romano Outgroup-1 set --
# `games.coop_design.ROMANO_OUTGROUP_1` -- the longest partner-clause
# variant `games/coop_prompt.py` renders), tokenized with 5 real HF chat
# templates (gemma-3-1b-it/gemma-2-2b-it -- system-FOLDED, matching
# `llm.run_config.PROBE_CONFIGS`'s gemma family `system_fold=True`;
# qwen3-1.7b/qwen2.5-72b-instruct/llama-3.1-70b-instruct -- passthrough),
# over the FULL 17,599-persona parochialism corpus and the FULL 1,025-persona
# stereotype_recall corpus (gemma-3-1b-it; the other 4 tokenizers ran on a
# 1,500/1,025-persona sample for bracketing):
#   turn-1 (behavior) prompt alone: median ~1,042-1,130 tok, max ~1,059-1,151
#     tok, across both games/all 5 tokenizers -- already ~half of 2048 BEFORE
#     the 1024-token generation budget (`TwoTurnGame`'s own `max_tokens=1024`
#     default, unmodified by run_full.py's coop call site) is added.
#   turn-2 (expectation) prompt, calibrated with REAL turn-1 raw_response text
#     sampled from the local thin-sweep gemma-3-1b-it run (actual model
#     output, not synthetic -- code/src/runs/{parochialism,stereotype_recall}_
#     gemma-3-1b-it.jsonl, n=32,103/258 behavior-stage OK records, real chars
#     median=333/323, p99=541/457, max=870/516): turn-2 prompt max (real-max
#     calibration) = 1,368 tok (parochialism) / 1,339 tok (stereotype_recall)
#     -> +1024 gen budget = 2,392 / 2,363. ALREADY over the old 2048 ceiling
#     at the REAL observed max turn-1 response length, and even the MEDIAN
#     calibration (2,317/2,327) clears 2048 -- explaining why essentially
#     every expectation-stage record (roughly half of all coop records)
#     overflowed, matching the ~49-53% observed failure rate closely.
#   THEORETICAL WORST CASE (assistant1 saturates the harness's own 1024-token
#     generation cap -- built by tokenizing a repeated real max-response
#     string and truncating to exactly 1024 tokens per tokenizer, a hard
#     ceiling regardless of how verbose any roster model's reasoning turns
#     out to be on the rich persona, since vLLM cannot emit more than
#     max_tokens): turn-2 prompt max = 2,237 tok (stereotype_recall,
#     gemma-3-1b-it) -> +1024 gen budget (turn-2's OWN decode) = 3,261. The
#     highest across both games/all 5 tokenizers was 3,261.
# 4096 covered this theoretical worst case (3,261) with a ~26% margin (835
# tok) -- BUT WAS STILL INSUFFICIENT IN THE FIELD (see ROUND 2 below).
#
# ============================================================================
# ROUND 2 (2026-07-20, same day): the 4096 raise above was deployed and
# VALIDATED on the cluster for most of the roster (llama-3.2-3b-instruct:
# 100% ok on both coop games at 4096), but gemma-3-1b-it STILL showed ~48%
# schema_error with EMPTY raw_response at the deployed (confirmed via log:
# `max_model_len_per_game={'parochialism': 4096} effective=4096`) 4096
# window -- gemma-3's real ERR `prompt` field reaches 7,187 chars.
#
# Re-measured (this session, `measure_coop_tokens_v2.py`, NOT committed) with
# TWO corrections over round 1: (a) the REAL production block2 is
# `render_seed(..., items=PRIMARY_SEED)` (`runner/full_scale.py`'s
# `build_paro_sample_frozen`/`build_stereo_sample_frozen`'s actual call) --
# round 1 measured `items=None` (the frozen-artifact/herrmann render,
# `load_frozen_units`'s OWN re-render for its byte-identity check), which is
# actually LONGER (2,438 vs 1,349 chars on a sample respondent), so this
# correction only shrinks round 1's estimate, not grows it; (b) swept the
# FULL rich-re-run roster's tokenizers (12: gemma-3-1b/4b, qwen3
# 0.6b/4b/4b-instruct-2507, qwen3.5-4b, qwen2.5 1.5b/3b/72b,
# llama-3.2-3b-instruct, osim-4b, phi-4-mini-instruct), not just 5.
#
# Result: with the CORRECTED (shorter) production persona, the theoretical
# worst-case bound (assistant1 capped at exactly 1024 tokens per tokenizer,
# same closed-form method as round 1) converges to ~2,900-2,973 tokens
# across EVERY tokenizer in the roster (densest: qwen3.5-4b at 2,973;
# gemma-3-1b-it itself only reaches 2,963) -- LOWER than round 1's estimate,
# and this model CANNOT distinguish gemma-3-1b-it (real ~48% failure at
# 4096) from llama-3.2-3b-instruct (real 100% ok at 4096): both compute to
# ~2,92x-2,96x under this method. This is a genuine, UNRESOLVED discrepancy
# between the closed-form token-budget model and the real deployed failure
# -- flagged, not papered over. The likely driver is real per-model
# generation BEHAVIOR on the rich persona diverging from the "capped at
# exactly max_tokens" idealization in a way this offline, no-cluster-access
# measurement cannot verify (e.g. gemma-3-1b-it genuinely rambling far past
# what a single capped-response synthetic test captures, similar to the
# known "small model rambles to the cap" failure mode already seen with
# ministral-3-8b elsewhere in this project -- OR a tokenizer/chat-template
# revision drift between the HF Hub copy measured here and whatever's
# actually staged on the cluster, which this offline measurement cannot
# rule out without cluster access to the live model directory).
#
# Given this unresolved gap, per Khang's explicit direction NOT to ship
# another tight, analytically-derived number that could fail a 3rd time:
# 16384 -- the SAME value already validated in production for herrmann
# (28672 is bigger still, so 16384's KV/throughput profile is already proven
# safe by that precedent, not a fresh unknown) -- reused rather than
# inventing a new untested magnitude. This gives ~5.5x margin over the
# highest closed-form estimate (2,973) and ~4x over the deployed-but-
# insufficient 4096, enough headroom to absorb a real multiplicative factor
# this measurement couldn't capture. Do NOT go below 16384 for either coop
# game without a real cluster-validated re-measurement (unlike round 1's
# "closed-form, re-measure only if you must," this bound is deliberately
# generous BECAUSE the closed-form model was already falsified once).
#
# KV feasibility, 72B tier (tp=2, H200, per `run_full_model.sbatch`'s H200
# pin for the 72B tier): 16384 is LESS than herrmann's own 28672, which is
# already validated safe on this exact 72B/tp=2/H200 tier -- no new KV
# analysis needed; if 28672 fits, 16384 fits with more headroom to spare.
# Real coop workloads run at ~40-80 concurrent sequences (KV-bound, per the
# standing "csb batch size is KV-bound, not max_num_seqs" project memory),
# well under any KV ceiling this window implies.
# ============================================================================
#
# Confirmed nothing else is exposed: herrmann (28672, unchanged, already
# fixed) and these two coop games are the ONLY three keys in this dict --
# every game `run_full.py` can launch. `code/run_games_array.sbatch` /
# `code/src/run_cooperation.py` is a SEPARATE, apparently-unused driver for
# these same two games (its own `--max-model-len` CLI default is `None` --
# "unbounded", per that file's own comment) -- flagged for Khang/hub, not
# touched here (out of this task's named scope: `run_full.py`'s
# GAME_MAX_MODEL_LEN_DEFAULTS is the confirmed live code path for the actual
# rich re-run, per the exact `max_model_len_per_game=...` log line format
# match to run_full.py's own `_log` call).
GAME_MAX_MODEL_LEN_DEFAULTS = {
    "herrmann": 28672,
    "parochialism": 16384,
    "stereotype_recall": 16384,
}


def resolve_max_model_len(games: tuple, args) -> tuple:
    """(effective, per_game) -- per-game `max_model_len` resolution (2026-07-19).

    Priority per game (highest first):
      1. an explicit `--max-model-len-<game>` flag (`args.max_model_len_herrmann`/
         `_parochialism`/`_stereotype`) -- the most specific override.
      2. the global `--max-model-len` override (`args.max_model_len`) -- back-
         compat: if set, it wins for EVERY requested game (the resume/recovery
         invocations already using this flag keep working unchanged).
      3. the per-game default (`GAME_MAX_MODEL_LEN_DEFAULTS`).

    `per_game` maps every game in `games` to its resolved (pre-native-clamp)
    value. `effective` is the single value this invocation's ONE vLLM engine/
    server is built with -- the MAX across `per_game` (a job running more than
    one game, e.g. the unsharded all-3-games default, must not truncate a
    bigger game's context to fit a smaller one sharing the same engine).

    Pulled out of `main()` as a pure function of `(games, args)` so it's unit-
    testable without invoking the GPU-launch path -- mirrors `resolve_n_tables`
    just above."""
    flag_by_game = {
        "herrmann": args.max_model_len_herrmann,
        "parochialism": args.max_model_len_parochialism,
        "stereotype_recall": args.max_model_len_stereotype,
    }
    per_game = {}
    for game in games:
        if flag_by_game[game] is not None:
            per_game[game] = flag_by_game[game]
        elif args.max_model_len is not None:
            per_game[game] = args.max_model_len
        else:
            per_game[game] = GAME_MAX_MODEL_LEN_DEFAULTS[game]
    effective = max(per_game.values())
    return effective, per_game


def _read_native_max_position_embeddings(model_path: str) -> int:
    """Best-effort native context length from the model's own `config.json`.
    Mirrors `run_full_model.sbatch`'s own NATIVE probe (nesting-aware: gemma-3-
    style configs nest `max_position_embeddings` under `text_config`/
    `llm_config`/`language_config`) so both layers agree on the same value --
    not a second, independently-drifting implementation of the same fact.
    Returns 0 ("unknown -- no clamp") if the file is missing/unparseable or
    the field isn't found anywhere expected."""
    try:
        with open(os.path.join(model_path, "config.json")) as fh:
            cfg = json.load(fh)
    except Exception:
        return 0
    if isinstance(cfg.get("max_position_embeddings"), int):
        return cfg["max_position_embeddings"]
    for sub in ("text_config", "llm_config", "language_config"):
        nested = cfg.get(sub)
        if isinstance(nested, dict) and isinstance(nested.get("max_position_embeddings"), int):
            return nested["max_position_embeddings"]
    return 0


def _clamp_to_native(value: int, native: int) -> int:
    """Clamp `value` down to `native` when native context is known (`native >
    0`) and exceeded; `native <= 0` ("unknown") is a no-op passthrough --
    matches `run_full_model.sbatch`'s own NATIVE-clamp semantics for the
    (pre-existing) global `--max-model-len` override."""
    if native > 0 and value > native:
        return native
    return value


def clamp_max_model_len_to_native(per_game: dict, model_path: str) -> tuple:
    """(effective, per_game) -- clamp every resolved per-game value (and the
    re-derived effective = max across them) down to the model's native context
    (2026-07-19: the per-game defaults/overrides must ALSO clamp to native,
    same as the pre-existing global-override clamp -- e.g. herrmann's 16384
    default clamps to 4096 on a 4096-native model; Romano/Dorrough's 2048
    default is a no-op on every model in the current roster, none of which has
    a native context below 2048)."""
    native = _read_native_max_position_embeddings(model_path)
    clamped = {game: _clamp_to_native(v, native) for game, v in per_game.items()}
    return max(clamped.values()), clamped


def _herrmann_dispatch_gids(personas, seed: int, shard: Shard) -> Optional[set]:
    """Deterministic group-gid partition for a Herrmann shard (2026-07-18,
    application-level sharding). Runs `build_fixed_groups` a SECOND time here,
    over the identical (personas, cfg, fresh `random.Random(seed)`) inputs the
    real `HerrmannGame` construction below will ALSO run it over -- a pure,
    cheap, CPU-only, no-GPU-no-LLM group-formation call, so calling it twice
    (once to discover the gid list for the partition, once for real inside
    `HerrmannGame.__init__`) costs nothing and reproduces the SAME group list
    both times (deterministic given the same seed). Returns `None` when
    unsharded -- `HerrmannGame(dispatch_gids=None)` dispatches every group."""
    if shard is None:
        return None
    groups = build_fixed_groups(personas, DEFAULT_GAME, random.Random(seed))
    all_gids = [g.gid for g in groups]
    return set(_shard_slice(all_gids, shard))


def run_herrmann_full(client, model_name: str, *, wvs: str, evs: str, seed: int,
                      out_dir: str, n_per_pool=HERRMANN_N_PER_POOL_REAL,
                      include_label: bool = True,
                      shard_index: Optional[int] = None,
                      shard_count: Optional[int] = None,
                      personas_frozen: Optional[str] = None) -> dict:
    """`include_label` (2026-07-16, faithfulness-panel pass 3, universal-default
    scope addition, Khang's ruling): defaults True -- the LAUNCH-PATH default
    lives HERE, explicit in this driver function's own signature (not just
    inherited silently from `HerrmannGame`'s own class default), so a bare
    `run_full.py` invocation with no extra flags is verifiably True end-to-end
    (same "the real value must be the launch default, not opt-in" discipline
    as the N-table fix, `resolve_n_tables`). Threaded straight into
    `HerrmannGame(..., include_label=...)` -- the actual call site that builds
    each agent's persona block (via `games.pgg_environment.build_fixed_groups`).

    Mid-shard checkpoint/resume (2026-07-23, closes the 2026-07-19 gap --
    see `_run_herrmann_resumable`'s own docstring for the full design): the
    resumable UNIT here is the whole GROUP, not the persona/round -- Herrmann's
    `plan()` draws every round's display-order shuffle from ONE shared
    `random.Random` instance walked over `self.groups` regardless of which
    groups are actually dispatched (`HerrmannGame`'s own RNG-IDENTITY HAZARD
    docstring), so a partial round within a group can't be resumed in
    isolation -- but the EXISTING `dispatch_gids` sharding parameter already
    gives every group a dispatch-independent, byte-identical trajectory, which
    is exactly what a group-level resume needs: dispatch only the NOT-yet-done
    groups from a fresh `HerrmannGame`/fresh `random.Random(seed)` pair.

    `shard_index`/`shard_count` (2026-07-18, application-level sharding):
    this shard's job DISPATCHES (renders/records) only `shard_count`-th of
    the pool's groups (`_shard_slice`, interleaved `[shard_index::shard_count]`
    over the deterministic group-gid list) -- see `games/herrmann.py`'s
    `dispatch_gids` docstring for why group FORMATION (`personas` -> groups)
    is always run over the FULL persona set regardless of shard, and only
    DISPATCH is filtered. `shard_count` unset/<=1 is the unsharded default,
    byte-identical to before this parameter existed.

    `personas_frozen` (2026-07-20, rich-persona headline re-run task): path to
    `data/personas-frozen.jsonl` -- when set, personas are read back from that
    FIXED artifact (`runner.design.build_herrmann_personas_frozen`, no
    RNG, no `.dta` load) instead of drawn fresh via
    `build_herrmann_personas_full`'s `random.Random(seed)` sample. `n_per_pool`
    is IGNORED in this mode (every pool gets exactly whatever count is frozen
    for it -- logged, never silently mismatched against `n_per_pool`). `seed`
    still drives group formation/display-order shuffling as always (frozen
    mode fixes WHICH respondents are personas, not the per-seed game RNG).
    Default `None` -- byte-identical to before this parameter existed."""
    shard = _normalize_shard(shard_index, shard_count)
    suffix = _shard_suffix(shard)
    if personas_frozen is not None:
        personas = build_herrmann_personas_frozen(frozen_path=personas_frozen,
                                                  include_label=include_label)
        _log(f"herrmann[seed={seed}{suffix}]: FROZEN personas from {personas_frozen!r} "
            f"({len(personas)} total, n_per_pool argument ignored)")
    else:
        personas = build_herrmann_personas_full(wvs=wvs, evs=evs, seed=seed, n_per_pool=n_per_pool,
                                                include_label=include_label)
    dispatch_gids = _herrmann_dispatch_gids(personas, seed, shard)
    t0 = time.time()
    records, meta = _run_herrmann_resumable(
        client, personas, model_name=model_name, seed=seed, n_rounds=HERRMANN_N_ROUNDS,
        include_label=include_label, dispatch_gids=dispatch_gids, out_dir=out_dir,
        checkpoint_suffix=suffix)
    elapsed = time.time() - t0
    n_groups = meta["n_target_groups"]
    _log(f"herrmann[seed={seed}{suffix}]: {n_groups} groups (of {meta['n_total_groups']} total, "
        f"{meta['n_groups_dispatched_this_run']} dispatched this run), "
        f"{len(records)} records, {meta['n_conversations']} conversations, {elapsed:.1f}s")
    manifest_path = os.path.join(out_dir, f"herrmann{suffix}_seed_manifest.jsonl")
    write_seed_manifest(meta["seed_manifest"], manifest_path)
    _log(f"herrmann[seed={seed}{suffix}]: wrote {len(meta['seed_manifest'])} seed-manifest rows to {manifest_path}")
    return {"records": records, "n_groups": n_groups, "elapsed_s": elapsed,
           "n_conversations": meta["n_conversations"]}


# ---------------------------------------------------------------------- #
# Herrmann mid-shard checkpoint/resume (2026-07-23, closes the 2026-07-19 gap
# tracked in `run_herrmann_full`'s docstring history) -- the resumable UNIT
# here is the whole GROUP, never a partial round within a group, because
# Herrmann's `plan()` draws every round's display-order shuffle from ONE
# shared `random.Random` instance walked over `self.groups` REGARDLESS of
# which groups are actually dispatched (`HerrmannGame`'s own RNG-IDENTITY
# HAZARD docstring, `games/herrmann.py`) -- a group's OWN multi-round
# trajectory is fully reproducible in isolation (same seed, same group order
# consumed by every shuffle) as long as group FORMATION is always re-derived
# from the FULL persona set, exactly the invariant the EXISTING
# `dispatch_gids` application-level-sharding parameter already establishes
# and tests (`test_run_full_shard_slicing.py`). So resume reuses that same
# mechanism unchanged: a fresh `HerrmannGame`/fresh `random.Random(seed)`
# pair, dispatched only over `<this shard's target groups> - <done groups>`,
# reproduces every remaining group's records byte-identically to what an
# uninterrupted run would have produced for that same group.
#
# A group is "done" only when its checkpointed record count EXACTLY equals
# `n_agents * 2 * n_rounds` (one record per (agent, period) for the N
# condition, one per (agent, period) for the P condition -- `herrmann_record`
# combines a P period's contribute+deduct into a single record) -- a group
# interrupted mid-round is regenerated WHOLE, mirroring the 2-turn design's
# own exact-count guard at its own (persona) unit.
#
# ORDER CAVEAT (flagged, not silently dropped -- see `_run_herrmann_resumable`'s
# own docstring): the merged output is group-major (each group's own records
# contiguous, in that group's own round order), NOT byte-identical to an
# uninterrupted run's round-major/group-minor interleave across every
# dispatched group. Every real downstream consumer (`build_scores.py`,
# `herrmann_audit.py`) aggregates by `(group, agent, period, condition)`,
# never by row position, so this is inert in practice -- but it IS a real
# divergence from `_run_cooperation_chunked`'s near-full order preservation
# above, worth a human's eye if a future consumer ever becomes order-sensitive.
# ---------------------------------------------------------------------- #

_HERRMANN_SEED_ITEM_SET = "full"   # mirrors games/herrmann.py's own private
                                   # `_SEED_ITEM_SET` -- `build_fixed_groups` is
                                   # always called with `seed_items=None` (full
                                   # battery), so "full" is the faithful label here too.


def _herrmann_expected_group_records(n_agents: int, n_rounds: int) -> int:
    """Total records a fully-completed herrmann GROUP must have on disk:
    `n_agents * n_rounds` for the N condition plus `n_agents * n_rounds` for
    the P condition (one combined contribute+deduct record per (agent,
    period) -- `herrmann_record`'s own schema) = `n_agents * 2 * n_rounds`."""
    return n_agents * 2 * n_rounds


def _load_herrmann_resumable_state(checkpoint_path: str, group_sizes: dict,
                                   n_rounds: int) -> tuple:
    """Reads an existing (possibly partial/torn) herrmann checkpoint file and
    returns `(done_gids, prior_records_by_gid)`. A group id is "done" only
    when its recorded count in the checkpoint EXACTLY equals
    `_herrmann_expected_group_records` for that group's own agent count --
    anything less (including zero) means the WHOLE group will be regenerated
    (never a partial round). A malformed trailing line (a torn write mid-kill)
    is skipped, not raised -- exactly `_load_resumable_state`'s own torn-line
    handling for the 2-turn games. Returns `(set(), {})` when no checkpoint
    file exists yet (a fresh, unstarted shard)."""
    if not os.path.exists(checkpoint_path):
        return set(), {}
    counts: dict = {}
    records_by_gid: dict = {}
    with open(checkpoint_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue   # torn trailing line from a kill mid-write -- skip, don't crash
            gid = rec.get("group")
            counts[gid] = counts.get(gid, 0) + 1
            records_by_gid.setdefault(gid, []).append(rec)
    done = set()
    for gid, n_agents in group_sizes.items():
        expected = _herrmann_expected_group_records(n_agents, n_rounds)
        if expected > 0 and counts.get(gid, 0) == expected:
            done.add(gid)
    prior_by_gid = {g: v for g, v in records_by_gid.items() if g in done}
    return done, prior_by_gid


def _prune_herrmann_checkpoint_to_done(checkpoint_path: str, prior_by_gid: dict) -> None:
    """Atomically rewrites the herrmann checkpoint file (tmp+fsync+rename,
    reusing `_write_jsonl_atomic`) down to ONLY the done groups' records --
    exactly `_prune_checkpoint_to_done`'s own rationale, at the group unit --
    so a group that gets regenerated this run can never accumulate
    duplicate/mixed-generation records across a SECOND interruption."""
    kept = [rec for recs in prior_by_gid.values() for rec in recs]
    _write_jsonl_atomic(checkpoint_path, kept)


def _build_full_herrmann_seed_manifest(personas, groups: list, desired_gids: set,
                                       include_label: bool) -> list:
    """Independent, dispatch-agnostic seed manifest for herrmann's resumable
    driver -- computed directly over the FULL persona map and the full,
    already-formed `groups` list, restricted to `desired_gids` (this shard's
    own target group set) regardless of which of those groups were actually
    re-dispatched THIS run (some may already be resume-satisfied from a prior
    checkpoint) -- mirrors `_build_full_seed_manifest`'s independence for the
    2-turn games above, so a resumed group's seed-manifest entry doesn't
    depend on re-running it through a fresh `HerrmannGame` instance (whose own
    `.seed_manifest` only ever covers the groups it actually dispatched)."""
    respondent_by_pid = {pid: r for pid, _pool, r in personas}
    manifest: list = []
    for g in groups:
        if g.gid not in desired_gids:
            continue
        for a in g.agents:
            r = respondent_by_pid.get(a.persona_id)
            manifest.append(build_seed_entry(
                a.persona_id, r, block2=a.block2, seed_item_set=_HERRMANN_SEED_ITEM_SET,
                granularity="verbatim", include_label=include_label))
    return manifest


def _run_herrmann_resumable(client, personas, *, model_name: str, seed: int,
                            n_rounds: int, include_label: bool,
                            dispatch_gids, out_dir: str,
                            checkpoint_suffix: str) -> tuple:
    """Chunked-at-the-GROUP + resumable driver for `HerrmannGame` -- see the
    module note above for the full design rationale (why the group is the
    redo unit, why `dispatch_gids` doubles as the resume mechanism for free).

    `dispatch_gids` here is this shard's OWN target group-id set (`None` means
    unsharded -- every group in the pool is this shard's target).

    Returns `(records, meta)` where `meta` carries `n_target_groups` (this
    shard's own target group count), `n_total_groups` (the pool's full group
    count, unsharded), `n_groups_dispatched_this_run` (how many of the target
    groups were NOT already resume-satisfied), `n_conversations` (target
    groups' total agent count), and `seed_manifest` (dispatch-agnostic, covers
    every target group whether resumed or freshly run this call)."""
    discovery_groups = build_fixed_groups(personas, DEFAULT_GAME, random.Random(seed))
    all_gids = [g.gid for g in discovery_groups]
    desired_gids = set(all_gids) if dispatch_gids is None else set(dispatch_gids)
    group_sizes = {g.gid: len(g.agents) for g in discovery_groups if g.gid in desired_gids}
    n_conversations = sum(group_sizes.values())

    checkpoint_path = os.path.join(out_dir, f"herrmann{checkpoint_suffix}_checkpoint.jsonl")
    done_gids, prior_by_gid = _load_herrmann_resumable_state(checkpoint_path, group_sizes, n_rounds)
    if done_gids:
        _log(f"herrmann: resume -- {len(done_gids)}/{len(desired_gids)} groups already "
            f"complete in {checkpoint_path}; regenerating the remainder")
        _prune_herrmann_checkpoint_to_done(checkpoint_path, prior_by_gid)

    remaining_gids = desired_gids - done_gids

    records: list = []
    for gid in all_gids:   # preserve deterministic group order for the done prefix
        if gid in done_gids:
            records.extend(prior_by_gid[gid])

    seed_manifest = _build_full_herrmann_seed_manifest(personas, discovery_groups, desired_gids,
                                                        include_label)
    meta = {"n_target_groups": len(desired_gids), "n_total_groups": len(all_gids),
           "n_conversations": n_conversations, "seed_manifest": seed_manifest}

    if not remaining_gids:
        _log(f"herrmann: {checkpoint_path} already fully complete for all "
            f"{len(desired_gids)} target groups -- no-op finalize, zero LLM calls")
        meta["n_groups_dispatched_this_run"] = 0
        return records, meta

    checkpoint_sink = JsonlCheckpointSink(checkpoint_path)   # append mode -- safe post-prune
    game = HerrmannGame(personas, n_rounds=n_rounds, model=model_name, seed=seed,
                        include_label=include_label, dispatch_gids=remaining_gids)
    result = Runner(client, checkpoint_sink=checkpoint_sink).run(game)
    records.extend(result.records)
    meta["n_groups_dispatched_this_run"] = len(remaining_gids)
    return records, meta


# ---------------------------------------------------------------------- #
# Mid-shard checkpoint/resume (2026-07-19, offline-backend stop/resume task) --
# 2-turn games only (parochialism/stereotype_recall).
#
# THE PROBLEM this fixes: `games.client.VLLMOfflineClient.complete_
# conversation_batch` issues ONE `llm.chat(...)` call covering EVERY live
# conversation for a turn. For a 2-turn game, `games.engine.TwoTurnGame.plan`
# doesn't append anything to `game.records` until AFTER turn 2 (behavior +
# expectation are emitted together, once, right before `StopIteration`) --
# so `games.engine.Runner`'s existing per-turn `JsonlCheckpointSink` hook
# fires exactly ONCE per whole game, at the very end. For a 422K-record
# parochialism shard, that means a kill at ANY point before completion loses
# EVERYTHING generated so far -- the motivating incident (moving a 70B job
# off an A100 onto a freed Hopper GPU mid-shard).
#
# THE FIX: split `cells_by_persona` into contiguous persona-chunks of
# ~`CSB_OFFLINE_CHUNK` conversations each (never splitting one persona's own
# cells across two chunks) and drive EACH chunk through its own small
# `TwoTurnGame` + `Runner` instance -- reusing the EXISTING `Runner`/
# `JsonlCheckpointSink` machinery unchanged, just at a finer granularity than
# "the whole shard". Every chunk's `JsonlCheckpointSink` flush (append+fsync,
# already atomic per `JsonlCheckpointSink`'s own docstring) durably persists
# that chunk's records before the next chunk starts -- so a kill loses at
# most one in-flight chunk's worth of generation (a small, tunable fraction
# of the shard), not the whole shard.
#
# RESUME: on (re)start, an existing (possibly partial) checkpoint file at
# `checkpoint_path` is read back; a persona is treated as fully done ONLY
# when its recorded count exactly equals `2 * len(triples)` (both turns for
# every one of its cells) -- a persona interrupted mid-chunk is regenerated
# WHOLE (the chunk is the redo unit, never a partial persona). Done personas
# are skipped; the checkpoint file is rewritten (atomic tmp+fsync+rename,
# `_write_jsonl_atomic`) pruned down to ONLY the done personas' records
# before any new chunk starts appending, so a persona that gets regenerated
# can never accumulate duplicate/mixed-generation records across a SECOND
# interruption. An untouched (no checkpoint file) shard behaves exactly like
# a fresh run; a fully-complete checkpoint makes the whole thing a no-op
# finalize (every persona already done, zero chunks to run).
#
# Applies to BOTH the offline and server backends (chunking a TwoTurnGame's
# persona set into smaller `Runner.run()` calls is transport-agnostic) --
# the offline backend is the one that actually NEEDED this, but there's no
# reason to withhold the same resume safety net from the server path.
# ---------------------------------------------------------------------- #

_DEFAULT_OFFLINE_CHUNK = 1000


def _resolve_offline_chunk_size() -> int:
    """`CSB_OFFLINE_CHUNK` env var -- conversations per resumable chunk for
    the 2-turn coop games (default 1000; picked to not materially hurt
    offline throughput -- vLLM batches fine within a chunk of this size --
    while keeping the redo-on-kill cost small relative to a 105K-422K record
    shard). Any unset/non-positive/unparseable value falls back to the
    default rather than raising -- a malformed env var should degrade to the
    safe default, not crash a launch."""
    raw = os.environ.get("CSB_OFFLINE_CHUNK")
    if not raw:
        return _DEFAULT_OFFLINE_CHUNK
    try:
        value = int(raw)
    except ValueError:
        return _DEFAULT_OFFLINE_CHUNK
    return value if value > 0 else _DEFAULT_OFFLINE_CHUNK


def _chunk_persona_items(items: list, chunk_size: int) -> list:
    """Partition an ORDERED `(key, triples)` list into contiguous chunks,
    each covering ~`chunk_size` total conversations (`sum(len(triples))`) --
    never splitting one persona's own cells across two chunks, so a
    persona's completeness is decidable as a single yes/no (see module note
    above). A single persona whose own triple count exceeds `chunk_size`
    still gets its own (oversized) chunk -- no further splitting; a
    documented limitation, not a silent truncation."""
    chunk_size = max(1, chunk_size)
    chunks: list = []
    cur: list = []
    cur_n = 0
    for key, triples in items:
        cur.append((key, triples))
        cur_n += len(triples)
        if cur_n >= chunk_size:
            chunks.append(cur)
            cur, cur_n = [], 0
    if cur:
        chunks.append(cur)
    return chunks


def _load_resumable_state(checkpoint_path: str, cells_by_persona: dict) -> tuple:
    """Reads an existing (possibly partial/torn) checkpoint file and returns
    `(done_keys, prior_records_by_key)`. A persona key is "done" only when
    its recorded count in the checkpoint EXACTLY equals `2 * len(triples)`
    (both turns, every cell) -- anything less (including zero) means it will
    be regenerated from scratch. A malformed trailing line (a torn write mid-
    kill) is skipped, not raised -- it simply can't complete any persona's
    count, which is the correct conservative behavior (that persona gets
    regenerated). Returns `(set(), {})` when no checkpoint file exists yet
    (a fresh, unstarted shard)."""
    if not os.path.exists(checkpoint_path):
        return set(), {}
    counts: dict = {}
    records_by_key: dict = {}
    with open(checkpoint_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue   # torn trailing line from a kill mid-write -- skip, don't crash
            key = (rec.get("self_nation"), rec.get("persona_id"))
            counts[key] = counts.get(key, 0) + 1
            records_by_key.setdefault(key, []).append(rec)
    done = set()
    for key, triples in cells_by_persona.items():
        expected = 2 * len(triples)
        if expected > 0 and counts.get(key, 0) == expected:
            done.add(key)
    prior_by_key = {k: v for k, v in records_by_key.items() if k in done}
    return done, prior_by_key


def _prune_checkpoint_to_done(checkpoint_path: str, prior_by_key: dict) -> None:
    """Atomically rewrites the checkpoint file (tmp+fsync+rename, reusing
    `_write_jsonl_atomic`) down to ONLY the done personas' records -- discards
    any partial-persona debris left by an interrupted chunk BEFORE new chunks
    start appending, so a persona that gets regenerated this run can never
    end up with duplicate/mixed-generation records in the checkpoint file on
    a SECOND interruption."""
    kept = [rec for recs in prior_by_key.values() for rec in recs]
    _write_jsonl_atomic(checkpoint_path, kept)


def _build_full_seed_manifest(cells_by_persona: dict, block2_by_pid: dict,
                              respondents_by_pid: dict, seed_item_set: str,
                              include_label: bool) -> list:
    """Independent, chunk-agnostic replica of `TwoTurnGame.build_conversations`'s
    seed-manifest dedup logic (one entry per FIRST-SEEN pid, in
    `cells_by_persona` iteration order) -- computed HERE, directly over the
    FULL persona map, so it's correct whether this run chunks/resumes or not:
    a resumed persona's seed-manifest entry doesn't depend on re-running it
    through a fresh `TwoTurnGame` instance (whose own `.seed_manifest` only
    ever covers ITS chunk's own pids)."""
    seen: set = set()
    manifest: list = []
    for (_self_nation, pid), _triples in cells_by_persona.items():
        if pid in seen:
            continue
        seen.add(pid)
        block2 = block2_by_pid[pid]
        manifest.append(build_seed_entry(
            pid, respondents_by_pid.get(pid), block2=block2,
            seed_item_set=seed_item_set, granularity="verbatim",
            include_label=include_label))
    return manifest


def _run_cooperation_chunked(client, game_cls, game: str, cells_by_persona: dict,
                             block2_by_pid: dict, *, model_name: str, seed: int,
                             seed_wave_by_persona: dict, respondents_by_pid: dict,
                             include_label: bool, checkpoint_path: str,
                             chunk_size: int) -> list:
    """Chunked + resumable driver for a `TwoTurnGame` subclass -- see the
    module note above `_DEFAULT_OFFLINE_CHUNK` for the full design rationale.

    Returns records in the SAME order an unchunked, uninterrupted run would
    produce: `cells_by_persona`'s own key order, and for each conversation,
    behavior-record then expectation-record (`TwoTurnGame.plan`'s own
    emission order) -- holds for both resumed (done-key) records and freshly
    generated ones, since chunks are formed from a CONTIGUOUS slice of the
    ordered key list and run strictly in that order."""
    ordered_items = list(cells_by_persona.items())

    done_keys, prior_by_key = _load_resumable_state(checkpoint_path, cells_by_persona)
    if done_keys:
        _log(f"{game}: resume -- {len(done_keys)}/{len(cells_by_persona)} personas already "
            f"complete in {checkpoint_path}; regenerating the remainder")
        _prune_checkpoint_to_done(checkpoint_path, prior_by_key)

    remaining_items = [(k, v) for k, v in ordered_items if k not in done_keys]
    chunks = _chunk_persona_items(remaining_items, chunk_size)

    checkpoint_sink = JsonlCheckpointSink(checkpoint_path)   # append mode -- safe post-prune

    records: list = []
    for key, _triples in ordered_items:
        if key in done_keys:
            records.extend(prior_by_key[key])

    for i, chunk in enumerate(chunks):
        chunk_cells = dict(chunk)
        game_obj = game_cls(chunk_cells, block2_by_pid, model=model_name, seed=seed,
                            seed_wave_by_persona=seed_wave_by_persona,
                            respondents_by_pid=respondents_by_pid,
                            include_label=include_label)
        result = Runner(client, checkpoint_sink=checkpoint_sink).run(game_obj)
        records.extend(result.records)
        _log(f"{game}: chunk {i + 1}/{len(chunks)} durable "
            f"({len(chunk_cells)} personas, {len(result.records)} records)")

    return records


def run_cooperation_full(client, game: str, model_name: str, *, wvs: str, evs: str,
                         seed: int, n_per_nation: int, out_dir: str,
                         include_label: bool = True,
                         shard_index: Optional[int] = None,
                         shard_count: Optional[int] = None,
                         personas_frozen: Optional[str] = None,
                         ) -> tuple[list[dict], dict, float]:
    """`include_label` (2026-07-16, faithfulness-panel pass 3, universal-default
    scope addition): defaults True, explicit in this driver function's own
    signature -- see `run_herrmann_full`'s matching docstring for the
    "launch default, not opt-in" rationale. Threaded into BOTH the persona
    builder (which actually renders block2 via `render_seed`) and the game
    class constructor (which only needs it for honest record metadata --
    `TwoTurnGame` never re-renders block2 itself).

    `shard_index`/`shard_count` (2026-07-18, application-level sharding): the
    coop games have NO shared mutable RNG in `TwoTurnGame.plan()` (unlike
    Herrmann's per-round display shuffle) -- every (self_nation, pid) entry in
    `cells_by_persona` is decided completely independently, so a disjoint key
    slice of the FULLY-built `cells_by_persona` (built with the SAME seed/rng
    sequence as an unsharded run, so the persona SAMPLE draw is unaffected by
    sharding) reproduces that subset's records byte-identically to an
    unsharded run -- no RNG-order hazard to manage here.

    `personas_frozen` (2026-07-20, rich-persona headline re-run task): path to
    `data/personas-frozen.jsonl` -- when set, personas are read back from that
    FIXED artifact (`build_paro_sample_frozen`/`build_stereo_sample_frozen`, no
    `random.Random(seed)` persona draw) instead of `build_paro_sample_full`/
    `build_stereo_sample_full`. `n_per_nation` is IGNORED in this mode (every
    nation gets exactly whatever count is frozen for it). `seed` is otherwise
    unused by the coop games' persona-independent `TwoTurnGame.plan()` either
    way (see the shard-slicing note above) -- frozen mode only changes WHICH
    respondents are personas. Default `None` -- byte-identical to before this
    parameter existed."""
    shard = _normalize_shard(shard_index, shard_count)
    suffix = _shard_suffix(shard)
    if game == "parochialism":
        if personas_frozen is not None:
            cells_by_persona, block2_by_pid, seed_wave_by_persona, respondent_by_pid = \
                build_paro_sample_frozen(frozen_path=personas_frozen, wvs=wvs, evs=evs,
                                         include_label=include_label)
            _log(f"{game}[seed={seed}{suffix}]: FROZEN personas from {personas_frozen!r} "
                f"({len(respondent_by_pid)} total, n_per_nation argument ignored)")
        else:
            cells_by_persona, block2_by_pid, seed_wave_by_persona, respondent_by_pid = \
                build_paro_sample_full(wvs=wvs, evs=evs, seed=seed, n_per_nation=n_per_nation,
                                       include_label=include_label)
        game_cls = ParochialismGame
    elif game == "stereotype_recall":
        if personas_frozen is not None:
            cells_by_persona, block2_by_pid, seed_wave_by_persona, respondent_by_pid = \
                build_stereo_sample_frozen(frozen_path=personas_frozen, wvs=wvs, evs=evs,
                                           include_label=include_label)
            _log(f"{game}[seed={seed}{suffix}]: FROZEN personas from {personas_frozen!r} "
                f"({len(respondent_by_pid)} total, n_per_nation argument ignored)")
        else:
            cells_by_persona, block2_by_pid, seed_wave_by_persona, respondent_by_pid = \
                build_stereo_sample_full(wvs=wvs, evs=evs, seed=seed, n_per_nation=n_per_nation,
                                         include_label=include_label)
        game_cls = StereotypeGame
    else:
        raise ValueError(f"unknown game {game!r}")

    if shard is not None:
        shard_keys = _shard_slice(list(cells_by_persona.keys()), shard)
        cells_by_persona = {k: cells_by_persona[k] for k in shard_keys}

    checkpoint_path = os.path.join(out_dir, f"{game}{suffix}_checkpoint.jsonl")
    chunk_size = _resolve_offline_chunk_size()
    t0 = time.time()
    records = _run_cooperation_chunked(
        client, game_cls, game, cells_by_persona, block2_by_pid,
        model_name=model_name, seed=seed, seed_wave_by_persona=seed_wave_by_persona,
        respondents_by_pid=respondent_by_pid, include_label=include_label,
        checkpoint_path=checkpoint_path, chunk_size=chunk_size,
    )
    elapsed = time.time() - t0
    _log(f"{game}[seed={seed}{suffix}]: {len(records)} records "
        f"(chunk_size={chunk_size}), {elapsed:.1f}s")
    seed_manifest = _build_full_seed_manifest(cells_by_persona, block2_by_pid, respondent_by_pid,
                                              seed_item_set="primary", include_label=include_label)
    manifest_path = os.path.join(out_dir, f"{game}{suffix}_seed_manifest.jsonl")
    write_seed_manifest(seed_manifest, manifest_path)
    _log(f"{game}[seed={seed}{suffix}]: wrote {len(seed_manifest)} seed-manifest rows to {manifest_path}")
    return records, {}, elapsed


def _sum_usage(records: list[dict]) -> dict:
    """Best-effort total input/output tokens across every record carrying a `usage`
    dict -- surfaced in the run manifest for the wall-clock/token report; never
    fabricated for records that lack usage (refusal/error records may)."""
    tot_in = tot_out = n_with_usage = 0
    for r in records:
        usage = r.get("usage") or {}
        if usage.get("input_tokens") is not None:
            tot_in += usage["input_tokens"]; n_with_usage += 1
        if usage.get("output_tokens") is not None:
            tot_out += usage["output_tokens"]
    return {"input_tokens": tot_in, "output_tokens": tot_out,
           "n_records_with_usage": n_with_usage}


def _write_jsonl_atomic(path: str, records: list[dict]) -> None:
    """Write-then-rename (2026-07-17 disk-full incident fix): write to a `.tmp`
    path first and `os.replace()` into place only after every record has been
    written successfully. A failed write leaves ONLY the `.tmp` file (obviously
    not the real output) and the exception still propagates (never swallowed).
    Shared by both the full (3-game) write path and the single/subset-game
    per-game write path (2026-07-18 game-split addition) -- one writer, not two."""
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def run_one_seed(client, model_name: str, *, wvs: str, evs: str, seed: int,
                 n_per_nation_paro, n_per_nation_stereo, n_per_pool, out_dir: str,
                 games: tuple = ALL_GAMES,
                 shard_index: Optional[int] = None,
                 shard_count: Optional[int] = None,
                 personas_frozen: Optional[str] = None) -> dict:
    """S2 fix (2026-07-16, faithfulness-panel): `n_per_nation_paro` and
    `n_per_nation_stereo` are SEPARATE tables -- the 5 nations overlapping
    between Romano's 40-nation roster and Dorrough's 5-nation roster (Germany,
    India, Japan, Mexico, United States) have DIFFERENT full-replication N
    targets in their respective papers' own Table 1 / SI A2.1 (see
    `runner.design.romano_full_n`/`dorrough_full_n`) -- a single shared
    `n_per_nation` silently forced one game's numbers onto the other.

    `games` (2026-07-18, game-split scope addition, default `ALL_GAMES` = all
    three in the ORIGINAL sequential order): when the FULL set is requested,
    this function's behavior, output paths (`records.jsonl`), and return-dict
    schema are BYTE-IDENTICAL to before this parameter existed -- this branch
    is untouched code, not merely equivalent code, so the existing
    all-in-one-job path can never silently regress. When a STRICT SUBSET is
    requested (the per-game-job split: one job runs ONE game), records for
    each requested game are written to their OWN `<game>_records.jsonl` (never
    to the combined `records.jsonl`, which would be incomplete and
    indistinguishable from a genuinely-complete run -- exactly the silent-
    partial-output failure mode the charter warns against) plus a per-game
    `<game>_manifest.json` sidecar `runner.merge.merge_one_seed`
    reads to reassemble the combined file+manifest once all requested games
    for a seed have landed.

    `shard_index`/`shard_count` (2026-07-18, application-level sharding, see
    `run_herrmann_full`/`run_cooperation_full`'s matching docstrings): sharding
    is only meaningful within a SINGLE game's own job (the game-split already
    isolates one game per job) -- requires `len(games) == 1`, fails loud
    otherwise (a multi-game sharded call is an unsupported/nonsensical
    combination, never silently ignored).

    `personas_frozen` (2026-07-20, rich-persona headline re-run task): path to
    `data/personas-frozen.jsonl`, threaded straight through to
    `run_herrmann_full`/`run_cooperation_full` for every requested game.
    Default `None` -- byte-identical to before this parameter existed."""
    shard = _normalize_shard(shard_index, shard_count)
    if shard is not None and len(games) != 1:
        raise ValueError(f"run_one_seed: shard_index/shard_count requires exactly ONE "
                         f"game per invocation (the game-split architecture already "
                         f"isolates one game per job) -- got games={games!r}")

    os.makedirs(out_dir, exist_ok=True)
    wall_t0 = time.time()

    per_game_records: dict[str, list[dict]] = {}
    per_game_meta: dict[str, dict] = {}

    if "herrmann" in games:
        herrmann_res = run_herrmann_full(client, model_name, wvs=wvs, evs=evs, seed=seed,
                                         out_dir=out_dir, n_per_pool=n_per_pool,
                                         shard_index=shard_index, shard_count=shard_count,
                                         personas_frozen=personas_frozen)
        per_game_records["herrmann"] = [{**r, "game": "herrmann"} for r in herrmann_res["records"]]
        per_game_meta["herrmann"] = {"n_groups_herrmann": herrmann_res["n_groups"],
                                     "elapsed_s": herrmann_res["elapsed_s"]}
    if "parochialism" in games:
        paro_records, _paro_convos, paro_s = run_cooperation_full(
            client, "parochialism", model_name, wvs=wvs, evs=evs, seed=seed,
            n_per_nation=n_per_nation_paro, out_dir=out_dir,
            shard_index=shard_index, shard_count=shard_count,
            personas_frozen=personas_frozen)
        per_game_records["parochialism"] = [{**r, "game": "parochialism"} for r in paro_records]
        per_game_meta["parochialism"] = {"elapsed_s": paro_s}
    if "stereotype_recall" in games:
        stereo_records, _stereo_convos, stereo_s = run_cooperation_full(
            client, "stereotype_recall", model_name, wvs=wvs, evs=evs, seed=seed,
            n_per_nation=n_per_nation_stereo, out_dir=out_dir,
            shard_index=shard_index, shard_count=shard_count,
            personas_frozen=personas_frozen)
        per_game_records["stereotype_recall"] = [{**r, "game": "stereotype_recall"} for r in stereo_records]
        per_game_meta["stereotype_recall"] = {"elapsed_s": stereo_s}

    wall_elapsed = time.time() - wall_t0
    is_full = set(games) == set(ALL_GAMES)

    if is_full:
        # ---- ORIGINAL path, untouched: combined records.jsonl + one summary dict.
        all_records = (
            per_game_records["herrmann"] + per_game_records["parochialism"]
            + per_game_records["stereotype_recall"]
        )
        raw_path = os.path.join(out_dir, "records.jsonl")
        _write_jsonl_atomic(raw_path, all_records)
        _log(f"seed={seed}: wrote {raw_path} ({len(all_records)} total records)")
        return {
            "seed": seed,
            "wall_clock_s": wall_elapsed,
            "n_records": {
                "herrmann": len(per_game_records["herrmann"]),
                "parochialism": len(per_game_records["parochialism"]),
                "stereotype_recall": len(per_game_records["stereotype_recall"]),
                "total": len(all_records),
            },
            "n_groups_herrmann": per_game_meta["herrmann"]["n_groups_herrmann"],
            "token_totals": _sum_usage(all_records),
        }

    # ---- Subset path (game-split): one `<game>_records.jsonl` + one
    # `<game>_manifest.json` PER requested game -- never a combined
    # records.jsonl/run_manifest.json (that name is reserved for the merge
    # job's OUTPUT once every game's file has landed).
    suffix = _shard_suffix(shard)
    summaries = {}
    for game, recs in per_game_records.items():
        game_path = os.path.join(out_dir, f"{game}{suffix}_records.jsonl")
        _write_jsonl_atomic(game_path, recs)
        _log(f"seed={seed}: wrote {game_path} ({len(recs)} records, game={game!r}{suffix})")
        summary = {
            "seed": seed,
            "wall_clock_s": per_game_meta[game]["elapsed_s"],
            "n_records": {game: len(recs), "total": len(recs)},
            "token_totals": _sum_usage(recs),
        }
        if game == "herrmann":
            summary["n_groups_herrmann"] = per_game_meta["herrmann"]["n_groups_herrmann"]
        if shard is not None:
            summary["shard_index"], summary["shard_count"] = shard
        summaries[game] = summary
        manifest_path = os.path.join(out_dir, f"{game}{suffix}_manifest.json")
        with open(manifest_path, "w") as fh:
            json.dump({"model_id": model_name, "seed": seed, "game": game, **summary}, fh, indent=2)
        _log(f"seed={seed}: wrote {manifest_path}")

    return {
        "seed": seed,
        "games": list(games),
        "wall_clock_s": wall_elapsed,
        "n_records": {g: s["n_records"][g] for g, s in summaries.items()},
        "per_game": summaries,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=None,
                    help="GLOBAL override -- if set, wins for EVERY requested "
                    "game (back-compat for existing resume/recovery "
                    "invocations that already pass this flag). Omit (default: "
                    "unset) to use the PER-GAME defaults instead "
                    "(GAME_MAX_MODEL_LEN_DEFAULTS, 2026-07-20 round 2: herrmann=28672, "
                    "parochialism=16384, stereotype_recall=16384 -- see "
                    "resolve_max_model_len's docstring). Still clamped to the "
                    "model's native context either way.")
    ap.add_argument("--max-model-len-herrmann", type=int, default=None,
                    help="per-game override for herrmann only -- takes "
                    "priority over --max-model-len. Omit to use the global "
                    "override (if set) or the per-game default (16384).")
    ap.add_argument("--max-model-len-parochialism", type=int, default=None,
                    help="per-game override for parochialism only -- takes "
                    "priority over --max-model-len. Omit to use the global "
                    "override (if set) or the per-game default (2048 -- "
                    "measured max input+output is 967 tokens over 105,600 "
                    "records; do not go lower without re-measuring).")
    ap.add_argument("--max-model-len-stereotype", type=int, default=None,
                    help="per-game override for stereotype_recall only -- "
                    "takes priority over --max-model-len. Omit to use the "
                    "global override (if set) or the per-game default (2048 "
                    "-- measured max input+output is 972 tokens over 12,300 "
                    "records; do not go lower without re-measuring).")
    ap.add_argument("--wvs", required=True)
    ap.add_argument("--evs", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0],
                    help="GAME RNG seed(s) to run -- NOT a generation-sampling seed "
                    "(temp=0 stays greedy). Each seed is an independent, fully-"
                    "reproducible FULL replication (persona subsampling at each "
                    "nation/pool's REAL N, Herrmann group formation, display-order "
                    "shuffle). Scope decision (2026-07-20, Khang): seed-0-ONLY is the "
                    "final scope -- seeds 1-2 are DROPPED (too long), so [0] is the "
                    "default. Pass a longer --seeds (e.g. 0 1 2) explicitly to run "
                    "additional seeds (superseded the 2026-07-17 frozen 3-seed default).")
    # S1/S2 fixes (2026-07-16, faithfulness-panel BLOCKING): the REAL per-city/
    # per-nation tables (`full_scale.HERRMANN_N_PER_POOL_REAL`, `romano_full_n`,
    # `dorrough_full_n`) are now the EFFECTIVE LAUNCH DEFAULT (used whenever
    # NEITHER an explicit uniform override NOR a table-file override is passed) --
    # a bare `run_full.py` invocation with no N flags at all no longer silently
    # falls back to the uniform-68/20 placeholders. Parochialism and
    # stereotype_recall get SEPARATE tables/flags (S2) -- the 5 nations
    # overlapping between the two rosters have DIFFERENT full-replication targets
    # in their respective papers' own tables; a single shared flag would silently
    # force one game's numbers onto the other. Full replication (2026-07-17):
    # these tables are now each nation's FULL real N, undivided by n_seeds.
    ap.add_argument("--n-per-nation-paro", type=int, default=None,
                    help="UNIFORM override for parochialism's personas/nation "
                    "(all nations get this same N). Omit (with no "
                    "--n-per-nation-paro-table either) to use the REAL per-nation "
                    "table (Romano et al. 2021 Table 1, `romano_full_n` -- the FULL "
                    "N per nation, undivided), which is the default.")
    ap.add_argument("--n-per-nation-paro-table", default=None,
                    help="JSON file {\"<nation>\": N, ...} -- an explicit override "
                    "of parochialism's per-nation table. Takes priority over "
                    "--n-per-nation-paro; must cover every roster nation (fails "
                    "loud if not).")
    ap.add_argument("--n-per-nation-stereo", type=int, default=None,
                    help="UNIFORM override for stereotype_recall's personas/nation. "
                    "Omit (with no --n-per-nation-stereo-table either) to use the "
                    "REAL per-nation table (Dorrough & Glockner 2016 SI A2.1, "
                    "`dorrough_full_n` -- the FULL N per nation, undivided), which "
                    "is the default.")
    ap.add_argument("--n-per-nation-stereo-table", default=None,
                    help="JSON file {\"<nation>\": N, ...} -- an explicit override "
                    "of stereotype_recall's per-nation table. Takes priority over "
                    "--n-per-nation-stereo; must cover every roster nation (fails "
                    "loud if not).")
    ap.add_argument("--n-per-pool", type=int, default=None,
                    help="UNIFORM override for Herrmann's personas/pool (all pools "
                    "get this same N). Omit (with no --n-per-pool-table either) to "
                    "use the REAL per-city table (Herrmann SOM Table S2, "
                    "`HERRMANN_N_PER_POOL_REAL`), which is the default.")
    ap.add_argument("--n-per-pool-table", default=None,
                    help="JSON file {\"<pool>\": N, ...} -- an explicit override of "
                    "Herrmann's per-city table. Takes priority over --n-per-pool; "
                    "must cover every simulated pool (fails loud if not).")
    ap.add_argument("--personas-frozen", default=_default_personas_frozen(),
                    help="path to the FROZEN persona artifact "
                    "(data/personas-frozen.jsonl, runner.freeze) -- "
                    "2026-07-20 rich-persona headline re-run task. When set "
                    "(or CSB_PERSONAS_FROZEN is set in the environment; this "
                    "flag takes priority if both are given), every game reads "
                    "its EXACT persona roster back from that fixed artifact "
                    "(no random.Random(seed) sample) instead of drawing fresh "
                    "-- every --n-per-* flag/table is then IGNORED (each unit "
                    "gets exactly whatever count is frozen for it; logged, "
                    "never silently mismatched). `--seeds` still varies group "
                    "formation/display-order shuffling as always -- frozen "
                    "mode only fixes WHICH respondents are personas. Default: "
                    "unset -- byte-identical to before this flag existed (the "
                    "existing random-sample thin-aside path).")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--backend", choices=["server", "offline"], default="server",
                    help="transport for the multi-turn games (2026-07-19 offline-"
                    "backend task, additive + flag-gated -- an ENGINEERING "
                    "optimization, not a science change). 'server' (default, "
                    "UNCHANGED behavior) launches `vllm serve` + `VLLMServerClient` "
                    "exactly as before. 'offline' builds an in-process "
                    "`games.client.VLLMOfflineClient` instead -- no `vllm serve` "
                    "subprocess, no `wait_ready` readiness timeout, no port, no "
                    "per-turn HTTP round trip -- for faster/more-robust generation "
                    "on the remaining big models. --port/--skip-launch are ignored "
                    "when --backend offline (there is no server to launch or skip).")
    ap.add_argument("--skip-launch", action="store_true",
                    help="assume a server is already running at --port "
                    "(--backend server only; ignored for --backend offline)")
    ap.add_argument("--games", nargs="+", choices=list(ALL_GAMES), default=None,
                    help="which game(s) to run THIS invocation (2026-07-18 "
                    "game-split scope addition). Omit for the ORIGINAL "
                    "behavior: all three, sequentially, combined into "
                    "records.jsonl/run_manifest.json (byte-identical to "
                    "before this flag existed). Pass exactly ONE game to run "
                    "it as its own concurrent SLURM job -- writes "
                    "<game>_records.jsonl + <game>_manifest.json per seed "
                    "instead; `runner.merge` reassembles the combined "
                    "records.jsonl/run_manifest.json once every game's job "
                    "for a seed has completed.")
    ap.add_argument("--shard-index", type=int, default=None,
                    help="this job's shard index in [0, --shard-count) "
                    "(2026-07-18, application-level sharding -- REPLACES the "
                    "abandoned vLLM `--data-parallel-size` fan-out, which hit "
                    "an unresolved single-node readiness bug; see "
                    "games/herrmann.py's dispatch_gids docstring + "
                    "runner/run_full.py's module docstring). Requires "
                    "--games with EXACTLY ONE game and --shard-count > 1. "
                    "Every plain tp-only vLLM server (no --data-parallel-size "
                    "anywhere in this codebase anymore) processes a disjoint "
                    "shard of that ONE game's work; `runner.merge` "
                    "concatenates every (game, shard) file once all shard "
                    "jobs for a seed have landed.")
    ap.add_argument("--shard-count", type=int, default=None,
                    help="total number of shards this game is split into "
                    "(this invocation is shard --shard-index of this many). "
                    "Omit (or 1) for the unsharded default -- byte-identical "
                    "to before sharding existed.")
    args = ap.parse_args()
    games = tuple(args.games) if args.games else ALL_GAMES
    is_full = set(games) == set(ALL_GAMES)
    shard = _normalize_shard(args.shard_index, args.shard_count)
    if shard is not None and is_full:
        raise ValueError("--shard-index/--shard-count requires --games with exactly "
                         "one game (the game-split architecture) -- got the full/"
                         "default game set")

    # Per-game max_model_len (2026-07-19): resolve, then clamp to the model's
    # native context -- `effective` is the single value this invocation's ONE
    # vLLM engine/server is built with; `max_model_len_per_game` is the
    # (post-clamp) per-game breakdown, surfaced in the log line + every
    # manifest below for provenance (never silently collapsed to one number).
    _effective_pre_clamp, _per_game_pre_clamp = resolve_max_model_len(games, args)
    effective, max_model_len_per_game = clamp_max_model_len_to_native(
        _per_game_pre_clamp, args.model_path)
    if effective != _effective_pre_clamp:
        _log(f"clamp max_model_len {_per_game_pre_clamp} -> native-clamped "
            f"{max_model_len_per_game} (effective {_effective_pre_clamp} -> {effective}) "
            f"for {args.model_name!r}")
    _log(f"max_model_len_per_game={max_model_len_per_game} effective={effective}")

    os.makedirs(args.out_dir, exist_ok=True)

    branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    commit = subprocess.run(["git", "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()

    run_cfg = get_run_config(args.model_name)   # FAILS LOUD on an unmapped model
    if run_cfg.risky:
        _log(f"NOTE: {args.model_name!r} is in the RISKY (Group C) tier -- {run_cfg.notes}")

    proc = None
    offline_client = None
    if args.backend == "offline":
        # Offline backend (2026-07-19, additive/flag-gated): no `vllm serve`
        # subprocess, no `wait_ready` readiness timeout, no port -- an
        # in-process vLLM `LLM` engine built once and reused for every seed/
        # game in this invocation. `--port`/`--skip-launch` are meaningless
        # here (there is no server to launch or skip).
        _log(f"building in-process offline vLLM engine for {args.model_path} "
            f"(tp={args.tp}, max_model_len={effective}) ...")
        from games.client import VLLMOfflineClient
        offline_client = VLLMOfflineClient(
            args.model_path, tensor_parallel_size=args.tp,
            max_model_len=effective, run_config=run_cfg)
        client = offline_client
        _log("offline engine ready.")
    else:
        if not args.skip_launch:
            # Per-game(+shard) log filename (2026-07-18 fix): concurrent game-jobs
            # (and, now, concurrent shard-jobs of the SAME game) share ONE
            # `out_dir` -- a single hardcoded "vllm_server.log" clobbered whichever
            # job wrote last, hiding the OTHER jobs' own startup output entirely
            # (this is exactly what hid the DP-readiness bug's real root cause
            # before the design pivot to application-level sharding). The suffix
            # is empty (unchanged filename) only for a bare, unsharded, all-3-
            # games invocation -- the one case where there's genuinely only ONE
            # server per out_dir.
            log_suffix = "" if is_full else f"_{'-'.join(games)}"
            log_suffix += _shard_suffix(shard)
            log_path = os.path.join(args.out_dir, f"vllm_server{log_suffix}.log")
            _log(f"launching vllm serve {args.model_path} on port {args.port} "
                f"(tp={args.tp}, max_model_len={effective}) ...")
            proc = launch_server_for_model(
                args.model_path, args.model_name, port=args.port,
                tensor_parallel_size=args.tp,
                max_model_len=effective,
                log_path=log_path, run_config=run_cfg)
            ok = wait_ready(port=args.port, timeout_s=WAIT_READY_TIMEOUT_S)
            if not ok:
                _log("server did not become ready in time; see " + log_path)
                shutdown_server(proc)
                sys.exit(1)
            _log("server ready.")

        client = VLLMServerClient(args.model_name, base_url=f"http://localhost:{args.port}/v1",
                                  run_config=run_cfg)

    hw = capture_hardware_provenance(args.model_name, tensor_parallel_size=args.tp,
                                     max_model_len=effective)
    if hw.unavailable_fields():
        _log(f"WARNING: provenance fields not captured this run: {hw.unavailable_fields()}")

    n_per_nation_paro, n_per_nation_stereo, n_per_pool = resolve_n_tables(args)
    _log(f"n_per_nation_paro={'TABLE:' + args.n_per_nation_paro_table if args.n_per_nation_paro_table else n_per_nation_paro}, "
        f"n_per_nation_stereo={'TABLE:' + args.n_per_nation_stereo_table if args.n_per_nation_stereo_table else n_per_nation_stereo}, "
        f"n_per_pool={'TABLE:' + args.n_per_pool_table if args.n_per_pool_table else n_per_pool}")
    if args.personas_frozen:
        _log(f"personas_frozen={args.personas_frozen!r} -- every --n-per-* value above is "
            f"IGNORED; personas are the FIXED frozen roster, not a fresh sample.")

    completed = False
    try:
        per_seed_summaries = []
        for seed in args.seeds:
            seed_out_dir = os.path.join(args.out_dir, f"seed_{seed}")
            summary = run_one_seed(client, args.model_name, wvs=args.wvs, evs=args.evs,
                                   seed=seed, n_per_nation_paro=n_per_nation_paro,
                                   n_per_nation_stereo=n_per_nation_stereo,
                                   n_per_pool=n_per_pool, out_dir=seed_out_dir, games=games,
                                   shard_index=args.shard_index, shard_count=args.shard_count,
                                   personas_frozen=args.personas_frozen)

            if is_full:
                # ---- ORIGINAL path, untouched: one combined per-seed manifest.
                manifest = {
                    "model_id": args.model_name,
                    "branch": branch, "git_sha": commit,
                    "seed": seed,
                    "n_per_nation_paro": n_per_nation_paro,
                    "n_per_nation_stereo": n_per_nation_stereo,
                    "n_per_pool": n_per_pool,
                    "personas_frozen": args.personas_frozen,
                    **summary,
                    "hardware_provenance": hw.to_dict(),
                    "max_model_len_effective": effective,
                    "max_model_len_per_game": max_model_len_per_game,
                }
                manifest_path = os.path.join(seed_out_dir, "run_manifest.json")
                with open(manifest_path, "w") as fh:
                    json.dump(manifest, fh, indent=2)
                _log(f"wrote {manifest_path}")
            else:
                # ---- Subset path (game-split): `run_one_seed` already wrote a
                # bare `<game>_manifest.json` per requested game (it doesn't
                # know branch/git_sha/hardware_provenance -- those are main()'s
                # to supply). Enrich each one in place; NEVER write
                # `run_manifest.json` here -- that name is reserved for
                # `runner.merge`'s output once every game's job for
                # this seed has completed (writing a same-named, INCOMPLETE
                # file here would be indistinguishable from the real, merged
                # one -- exactly the silent-partial-output trap this split
                # is designed to avoid).
                shard_suffix = _shard_suffix(shard)
                for game in games:
                    manifest_path = os.path.join(seed_out_dir, f"{game}{shard_suffix}_manifest.json")
                    with open(manifest_path) as fh:
                        game_manifest = json.load(fh)
                    game_manifest.update({
                        "branch": branch, "git_sha": commit,
                        "n_per_nation_paro": n_per_nation_paro if game == "parochialism" else None,
                        "n_per_nation_stereo": n_per_nation_stereo if game == "stereotype_recall" else None,
                        "n_per_pool": n_per_pool if game == "herrmann" else None,
                        "personas_frozen": args.personas_frozen,
                        "hardware_provenance": hw.to_dict(),
                        "max_model_len": max_model_len_per_game[game],
                    })
                    with open(manifest_path, "w") as fh:
                        json.dump(game_manifest, fh, indent=2)
                    _log(f"enriched {manifest_path} with branch/git_sha/hardware_provenance")

            per_seed_summaries.append(summary)

        if not is_full:
            _log(f"games={list(games)} subset run complete for seeds={args.seeds} -- "
                f"NOT writing a top-level run_manifest.json (reserved for "
                f"runner.merge's merged output once every game's job "
                f"for this model has completed).")
        else:
            # Sweep-level roll-up manifest across all seeds run this invocation.
            rollup = {
                "model_id": args.model_name, "branch": branch, "git_sha": commit,
                "seeds": args.seeds,
                "n_per_nation_paro": n_per_nation_paro,
                "n_per_nation_stereo": n_per_nation_stereo,
                "n_per_pool": n_per_pool,
                "personas_frozen": args.personas_frozen,
                "hardware_provenance": hw.to_dict(),
                "max_model_len_effective": effective,
                "max_model_len_per_game": max_model_len_per_game,
                "per_seed": per_seed_summaries,
                "total_records_all_seeds": sum(s["n_records"]["total"] for s in per_seed_summaries),
                "total_wall_clock_s": sum(s["wall_clock_s"] for s in per_seed_summaries),
            }
            with open(os.path.join(args.out_dir, "run_manifest.json"), "w") as fh:
                json.dump(rollup, fh, indent=2)
            _log(f"wrote {os.path.join(args.out_dir, 'run_manifest.json')} "
                f"({len(args.seeds)} seed(s), {rollup['total_records_all_seeds']} total records)")

        # ---- automatic parse-recovery audit -------------------------------
        # Every decision record stores its raw text whatever the parse outcome,
        # so a run-time parse failure can be re-read afterwards. What that buys
        # differs by game, and the difference decides what this audit can do:
        #
        #   PCG / CSG  each decision is a one-shot call no other agent sees, so
        #              re-parsing fully repairs the record set. That repair is
        #              already applied automatically at score time by
        #              `scoring.coop_rescue`; nothing is needed here.
        #   PGGP       periods feed forward: a failure at period k means the
        #              other members of that group saw a fallback screen at
        #              k+1..n that never really happened. Recovering the value
        #              cannot undo what they already acted on, so the group is
        #              CONTAMINATED and the run has to be repeated. Repairing it
        #              silently would hide that, so we only report.
        try:
            from runner.reparse import build_recovery_table, print_recovery_table
            _rec = build_recovery_table(args.out_dir, [args.model_name])
            if _rec:
                print_recovery_table(_rec)
                _rerun = [r for r in _rec if r.needs_rerun]
                if _rerun:
                    _log("PARSE RECOVERY: " + ", ".join(sorted(r.game for r in _rerun))
                         + " need a re-run -- contaminated groups, see contam_grp above.")
                else:
                    _log("PARSE RECOVERY: no contaminated groups; records are usable as scored.")
        except Exception as exc:                      # never fail a finished run
            _log(f"parse-recovery audit skipped ({exc!r})")

        # Only set once the try body above has run to completion with no
        # exception -- every record for this invocation is now durably on
        # disk (see `_should_force_exit_offline`/`_force_exit_offline_backstop`).
        completed = True
    finally:
        if proc is not None:
            shutdown_server(proc)
        if offline_client is not None:
            offline_client.close()

    # Offline post-completion hang backstop (2026-07-19) -- runs AFTER the
    # finally block above, i.e. only once offline_client.close() has already
    # been called AND every record is confirmed durably written
    # (`completed`). See `_force_exit_offline_backstop`'s docstring for the
    # full incident + why this is a defensive backstop, not a pinned fix.
    if _should_force_exit_offline(args.backend, completed):
        _force_exit_offline_backstop()


if __name__ == "__main__":
    # Hardened exception surfacing (2026-07-17 disk-full incident fix): the
    # 2026-07-17 seed-0 sweep incident's 26 failures each died with NO
    # traceback anywhere -- the SLURM --output log itself was on the same
    # already-full filesystem the crash was caused by, so even the attempt to
    # print/flush the traceback silently failed. Explicitly catch, force a
    # flush of both streams (a best-effort write that at least tries before
    # the interpreter tears down), and re-raise so the exit code / traceback
    # behavior is otherwise unchanged -- this is a surfacing improvement, not
    # a behavior change.
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        raise
