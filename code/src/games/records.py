"""The record builders the scorers read.

Two schemas, one per game family. `build_decision_record` emits the PCG and CSG
rows; `herrmann_record` emits the per-agent, per-period rows for PGGP. Both are
byte-stable: the scorers key on these exact shapes, and the golden transcripts
assert them.

`RunManifest`, `git_commit` and `dataset_hash` record what produced a run.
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
    from games.coop_design import Observation
    from games.coop_parse import ParseResult


# --------------------------------------------------------------------------- #
# Herrmann record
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
    seed_wave: Optional[str] = None,             # "WVS6" | "WVS4" | "WVS7" | ...
    seed_item_set: Optional[str] = None,         # "primary" | an explicit named variant
    seed_block2_sha256: Optional[str] = None,    # binds this record to the exact rendered persona
    transport_status_c: Optional[str] = None,    # TurnRecord.stop_reason for the contribute turn
    transport_status_d: Optional[str] = None,    # TurnRecord.stop_reason for the deduct turn (P only)
) -> dict:
    """One per-(agent,period) Herrmann record, consumed by `scoring/build_scores.py`.
    Every scorer-consumed keyword is required/explicit, with no silent default."""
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
# Romano/Dorrough per-decision record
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
    seed_wave: str,                           # "WVS6" | "WVS4" | "WVS7" | ... -- REQUIRED, no default
    seed_item_set: str = "primary",           # "primary" (full PRIMARY_SEED) | "israel_2item"
    granularity: Optional[str] = None,        # "verbatim" | "graded" (personas.render_seed)
    include_label: Optional[bool] = None,      # personas.render_seed(include_label=...)
    comprehension_pass: Optional[bool] = None,   # parochialism only, None for stereotype_recall
    transport_status: Optional[str] = None,      # TurnRecord.stop_reason for this decision's turn
    seed_block2_sha256: Optional[str] = None,    # binds this record to the exact rendered persona
) -> dict:
    """One fully self-contained decision record. `raw_response` is ALWAYS
    captured, never conditioned on parse outcome."""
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
        # the nation the EXPECTATION targets; None on a behavior-stage record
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
        "observability": obs.observability,       # "public" | "private" | None
        "comprehension_pass": comprehension_pass,  # bool | None -- covariate, not a gate
        # --- the reconstruction-critical, un-reproducible payload ---
        "prompt": prompt_text,          # full rendered prompt, or None if only persona_id is kept
        "raw_response": raw_response,   # ALWAYS captured, regardless of parse outcome
        # --- parsed outcome ---
        "outcome": pr.outcome,
        "value": pr.value,
        "reasoning": pr.reasoning,
        # --- per-decision token usage (threaded from the client's ModelResponse.usage) ---
        "usage": usage,
        "transport_status": transport_status,
        "seed_block2_sha256": seed_block2_sha256,
    }


# --------------------------------------------------------------------------- #
# Run-level provenance manifest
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
    (never raises)."""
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
