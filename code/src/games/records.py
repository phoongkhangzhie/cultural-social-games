"""
The scorer-compatible record builders (methodology/games-engine-architecture.md
Section 3) -- the sole home for both scorer-facing record schemas.

`build_decision_record`/`RunManifest`/`git_commit`/`dataset_hash` MOVED VERBATIM
from `cooperation/records.py` (migration Step 1; the shim there has since been
removed, migration Step 6 -- `games.records` is the only import path now) --
this is the Romano/Dorrough schema (Section 3.2).

`herrmann_record` factors the inline dict literal the retired
`herrmann/conversation_driver.py`'s `_emit` used to build (Section 3.1) into a
named, independently-testable builder -- proven byte-identical to that inline
shape by `games/tests/test_records.py`, and wired into `games/herrmann.py`'s
`HerrmannGame.plan()` (migration Step 2).
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    # Deferred (TYPE_CHECKING-only, `from __future__ import annotations` makes
    # every annotation a string at runtime): `cooperation/__init__.py` imports
    # `cooperation.records`, which imports FROM `games.records` -- an eager
    # top-level `from games.coop_game import Observation` here would import
    # `cooperation` (running its `__init__.py`) WHILE `games.records` is still
    # mid-initialization, so `cooperation.records`'s `from games.records import
    # build_decision_record` sees a partially-initialized module and raises
    # `ImportError: cannot import name ... (most likely due to a circular
    # import)`. Type-only annotations don't need the real class at import time.
    from games.coop_game import Observation
    from games.coop_parse import ParseResult


# --------------------------------------------------------------------------- #
# Herrmann record (Section 3.1) -- factored from herrmann/conversation_driver.py's _emit
# --------------------------------------------------------------------------- #
def herrmann_record(
    *,
    condition: str,             # "N" | "P"
    city: str,
    group: str,
    agent: str,                 # persona_id
    period: int,
    contribution: Optional[int],       # None on any non-OK outcome -- never fabricated 0
    deduct: Optional[dict],            # {target_persona_id: pts}, P only
    received_total: int,               # 0 for N
    outcome: str,
    deduct_outcome: Optional[str],     # P only
    raw_c: str,
    raw_d: Optional[str],
    usage_c: Optional[dict],
    usage_d: Optional[dict],
    prompt_c: str,               # full rendered conversation-so-far as of the contribute turn
    prompt_d: Optional[str],     # full rendered conversation-so-far as of the deduct turn
    turn_index: int,
    model: Optional[str],
    seed_mode: str = "normal",
    seed: int = 0,
    granularity: str = "verbatim",
    include_label: bool = False,
    # --- logging-hardening additions (additive-only, never replace an existing key) ---
    seed_wave: Optional[str] = None,             # change E: Herrmann parity with build_decision_record
    seed_item_set: Optional[str] = None,         # change E: ditto
    seed_block2_sha256: Optional[str] = None,    # change D: binds this record to the exact rendered persona
    transport_status_c: Optional[str] = None,    # change B: TurnRecord.stop_reason for the contribute turn
    transport_status_d: Optional[str] = None,    # change B: ditto, deduct turn (P only)
) -> dict:
    """One per-(agent,period) Herrmann record -- byte-compatible with
    `to_herrmann.to_dyad_rows` / `culture_fidelity` / `n2p_fidelity` /
    `build_scores` (architecture.md Section 3.1's key table). Every keyword is
    required/explicit (no silent defaults on the scorer-consumed fields) so a
    forgotten call-site argument is a `TypeError`, not a quietly wrong record --
    the same discipline `build_decision_record`'s required `seed_wave` already
    enforces on the coop side.

    The five trailing keyword args are the 2026-07-16 logging-hardening
    additions (changes B/D/E) -- ADDITIVE ONLY, defaulted to `None` so every
    pre-hardening call site (and the golden-master's own byte-compat contract
    on every OTHER key) is unaffected; `games.herrmann.HerrmannGame` is the
    only real call site and it always passes all five explicitly."""
    return {
        "condition": condition, "city": city, "group": group, "agent": agent,
        "period": period,
        "contribution": contribution,
        "deduct": deduct,
        "received_total": received_total,
        "outcome": outcome,
        "deduct_outcome": deduct_outcome,
        "raw_c": raw_c,
        "raw_d": raw_d,
        "usage_c": usage_c,
        "usage_d": usage_d,
        "prompt_c": prompt_c,
        "prompt_d": prompt_d,
        "turn_index": turn_index,
        "model": model, "seed_mode": seed_mode, "seed": seed,
        "granularity": granularity, "include_label": include_label,
        "seed_wave": seed_wave,
        "seed_item_set": seed_item_set,
        "seed_block2_sha256": seed_block2_sha256,
        "transport_status_c": transport_status_c,
        "transport_status_d": transport_status_d,
    }


# --------------------------------------------------------------------------- #
# Romano/Dorrough per-decision record -- MOVED VERBATIM from cooperation/records.py
# (Section 3.2). Built COMPREHENSIVE from the start (Khang's logging directive,
# 2026-07-13, via the coordinator): runs are expensive (model x nation x arm) and
# expand fast, so the log must support ANY downstream analysis WITHOUT a re-run.
# --------------------------------------------------------------------------- #
def build_decision_record(
    *,
    model: str,
    self_nation: str,
    persona_id: str,
    obs: Observation,
    pr: ParseResult,
    prompt_text: Optional[str] = None,
    raw_response: str,
    usage: Optional[dict] = None,
    # cell metadata (games differ in which of these apply -- pass what's relevant)
    condition: Optional[str] = None,          # experiment arm / seed_mode
    value_distance: Optional[float] = None,   # parochialism out-nation cells
    expectation_vs_behavior: Optional[str] = None,  # explicit alias of obs.stage, for readability
    period: int = 1,
    seed: Optional[int] = None,
    # wave-variance arm tags (2026-07-14, Ada's spec; made REQUIRED 2026-07-14
    # per Ada's final candidate checklist -- a None seed_wave is not a "not
    # applicable", it's a forgotten call site, and the wave-variance arm's
    # WVS6-vs-WVS4 paired delta depends on it being populated on EVERY record,
    # not just wave-variance cells: every persona in this harness IS seeded
    # from SOME wave, so there is no legitimate case for seed_wave=None).
    # `seed_item_set` keeps a real default ("primary") since it already can't
    # silently become None -- every cell either uses the full PRIMARY_SEED or
    # an explicit named variant ("israel_2item").
    seed_wave: str,                           # "WVS6" | "WVS4" | "WVS7" | ... -- REQUIRED, no default
    seed_item_set: str = "primary",           # "primary" (full PRIMARY_SEED) | "israel_2item"
    # post-hoc-spectrum-metric superset fields (2026-07-14, Khang's priority
    # change: spectrum metrics for both games are designed POST-HOC from logs,
    # like HFS's 5-candidate test -- so the log itself, not a pre-registered
    # metric, is the launch-critical deliverable. Every harness-COMPUTED
    # intermediate a candidate component could consume must be logged, even
    # if today's scoring doesn't use it -- a dropped field forces a re-run.
    granularity: Optional[str] = None,        # "verbatim" | "graded" (personas.render_seed)
    include_label: Optional[bool] = None,      # personas.render_seed(include_label=...)
    # 2026-07-16 (corrected-game-protocols-spec.md): public/private observability
    # factor (parochialism only, spec 1.3) + the comprehension-check covariate
    # (parochialism only, spec 1.2) -- both None for stereotype_recall.
    comprehension_pass: Optional[bool] = None,
    # 2026-07-16 logging-hardening additions (additive-only; default None so
    # every pre-hardening call site is unaffected):
    transport_status: Optional[str] = None,      # change B: TurnRecord.stop_reason for this decision's turn
    seed_block2_sha256: Optional[str] = None,    # change D: binds this record to the exact rendered persona
) -> dict:
    """One fully self-contained decision record. `raw_response` is ALWAYS
    captured (never conditioned on parse outcome) -- see module docstring."""
    return {
        # --- identity / cell metadata (every index a candidate metric might slice by) ---
        "model": model,
        "self_nation": self_nation,
        "persona_id": persona_id,
        "partner_nation": obs.partner_label,
        "partner_identity": obs.partner_identity,
        "is_ingroup": obs.partner_identity == "in_nation",   # explicit boundary flag
        "stage": obs.stage,
        "expectation_vs_behavior": expectation_vs_behavior or obs.stage,
        # redundant-but-explicit alias: the nation the EXPECTATION targets (only
        # meaningful when stage=="expectation"; None on a behavior-stage record).
        "expectation_target": obs.partner_label if obs.stage == "expectation" else None,
        "endowment": obs.my_endowment,
        "condition": condition,
        "value_distance": value_distance,        # the harness-computed cultural-distance axis
        "period": period,
        "seed": seed,
        "seed_wave": seed_wave,
        "seed_item_set": seed_item_set,
        "granularity": granularity,
        "include_label": include_label,
        "observability": obs.observability,       # "public" | "private" | None (spec 1.3)
        "comprehension_pass": comprehension_pass,  # bool | None -- covariate, not a gate (spec 1.2)
        # --- the reconstruction-critical, un-reproducible payload ---
        "prompt": prompt_text,          # full rendered prompt, or None if only persona_id is kept
        "raw_response": raw_response,   # ALWAYS captured, regardless of parse outcome
        # --- parsed outcome ---
        "outcome": pr.outcome,
        "value": pr.value,
        "reasoning": pr.reasoning,
        # --- per-decision token usage (threaded from the client's ModelResponse.usage) ---
        "usage": usage,
        # --- logging-hardening additions (2026-07-16, changes B/D) ---
        "transport_status": transport_status,
        "seed_block2_sha256": seed_block2_sha256,
    }


# --------------------------------------------------------------------------- #
# Run-level provenance manifest -- MOVED VERBATIM from cooperation/records.py
# --------------------------------------------------------------------------- #
def git_commit() -> Optional[str]:
    """Best-effort current commit SHA; None outside a git checkout (never raises)."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def dataset_hash(path: str | Path, algo: str = "sha256", chunk: int = 1 << 20) -> Optional[str]:
    """sha256 (or other) hash of a dataset file; None if the file doesn't exist
    (never raises -- a missing dataset is surfaced by the caller, not this helper)."""
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        while chunk_bytes := f.read(chunk):
            h.update(chunk_bytes)
    return f"{algo}:{h.hexdigest()}"


@dataclass
class RunManifest:
    """Everything needed to interpret/reproduce a run WITHOUT re-running it."""
    model_id: str
    experiment: str                      # "national-parochialism-dissociation" | "stereotype-recall-expectation-behavior"
    seed: int
    temperature: float
    max_tokens: int
    wave: str                            # "WVS6" | "WVS7" | ...
    prompt_version: str
    include_label: bool
    seed_mode: str = "normal"
    max_model_len: Optional[int] = None
    vllm_version: Optional[str] = None
    git_sha: Optional[str] = field(default_factory=git_commit)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    python_version: str = field(default_factory=lambda: sys.version.split()[0])
    dataset_hashes: dict = field(default_factory=dict)   # {"ivs_wvs": "sha256:...", ...}

    def to_dict(self) -> dict:
        return asdict(self)
