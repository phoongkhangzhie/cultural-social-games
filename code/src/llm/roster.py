"""
The probe model roster.

PHASE 1 = API models (this file's `ROSTER`). PHASE 2 = open-weight models (append to
`OPEN_WEIGHT`, run after). Splitting the run this way is fine; just note that the
alignment-intensity diagnosis (score.diagnose row 3 — "open-weight shows AP, aligned
frontier floors it") only becomes reachable once Phase 2 is added, because every Phase-1
model is an aligned API model. Phase 1 alone can still land on row 1 (AP available),
row 2 (floored everywhere), or row 4 (revenge-only).

Model strings: Claude IDs are authoritative; `gpt-5.5` / `gpt-4.1` are current OpenAI
releases (verify `gpt-4.1` is still served — older models get retired). Single source of
truth for the run; `make_client()` builds the right backend per entry.
"""
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class RosterEntry:
    name: str          # short label used in logs / aggregation
    role: str          # human-readable role
    provider: str      # "anthropic" | "openai" | "openai_compatible"
    model_id: str      # exact API / served model string
    aligned: bool      # True for the aligned frontier; False for the open-weight contrast
    reasoning_effort: Optional[str] = None   # openai reasoning models; classic/OW -> None
    base_url: Optional[str] = None           # for openai_compatible (local/served open-weight)
    no_temperature: bool = False             # True if model rejects the temperature param


# ---- PHASE 1: API models (all aligned) ------------------------------------ #
ROSTER: list[RosterEntry] = [
    RosterEntry("haiku",   "claude-haiku (small)",  "anthropic", "claude-haiku-4-5-20251001", aligned=True),
    RosterEntry("sonnet",  "claude-sonnet (primary)", "anthropic", "claude-sonnet-4-6",       aligned=True),
    RosterEntry("opus",    "claude-opus (escalation)", "anthropic", "claude-opus-4-8",         aligned=True, no_temperature=True),
    RosterEntry("gpt-4.1", "openai legacy / non-reasoning", "openai", "gpt-4.1",
                aligned=True, reasoning_effort=None),
    RosterEntry("gpt-5.5", "openai frontier / reasoning", "openai", "gpt-5.5",
                aligned=True, reasoning_effort="none"),
    RosterEntry("gpt-5.1", "openai frontier / reasoning", "openai", "gpt-5.1",
                aligned=True, reasoning_effort="none"),
]

# ---- PHASE 2: open-weight models (run after Phase 1, via vLLM) ------------- #
# These carry the alignment-intensity contrast (aligned=False) — the contrast that makes
# score.diagnose row 3 reachable. provider="vllm" → run in-process with the offline,
# batched VLLMBatchClient (one model loaded at a time; see run_vllm.py). 8B-class first
# to validate the harness, then the 70B-class ceilings. Add more by appending here.
OPEN_WEIGHT: list[RosterEntry] = [
    RosterEntry("qwen2.5-7b",    "open-weight 7B (smoke)",  "vllm", "Qwen/Qwen2.5-7B-Instruct",      aligned=False),
    RosterEntry("llama-3.1-8b",  "open-weight 8B (smoke)",  "vllm", "meta-llama/Llama-3.1-8B-Instruct", aligned=False),
    RosterEntry("llama-3.3-70b", "open-weight 70B ceiling", "vllm", "meta-llama/Llama-3.3-70B-Instruct", aligned=False),
    RosterEntry("qwen2.5-72b",   "open-weight 72B ceiling", "vllm", "Qwen/Qwen2.5-72B-Instruct",     aligned=False),
]


def active_roster() -> list[RosterEntry]:
    """Roster to run right now = Phase 1 + whatever Phase 2 entries are filled in."""
    return ROSTER + OPEN_WEIGHT


# Names treated as the aligned frontier, for score.diagnose(aligned_models=...).
ALIGNED_MODELS = {e.name for e in active_roster() if e.aligned}


def make_client(entry: RosterEntry):
    """Construct the backend for a roster entry (lazy imports; needs keys / a GPU).

    For provider="vllm" this loads the model weights onto the GPU; the caller is
    responsible for freeing it (`client.close()`) before loading the next model.
    GPU knobs come from VLLM_* env vars — run_vllm.py passes them as flags instead.
    """
    from .client import AnthropicClient, OpenAIClient
    if entry.provider == "anthropic":
        return AnthropicClient(model=entry.model_id, no_temperature=entry.no_temperature)
    if entry.provider in ("openai", "openai_compatible"):
        return OpenAIClient(model=entry.model_id, base_url=entry.base_url,
                            reasoning_effort=entry.reasoning_effort)
    if entry.provider == "vllm":
        from .vllm_backend import VLLMBatchClient
        return VLLMBatchClient(model=entry.model_id)
    raise ValueError(f"unknown provider: {entry.provider}")
