"""
Hardware + serve-config provenance capture for the production sweep (Khang's
reproducibility requirement, 2026-07-16): every per-model run must record tp,
the GPU node + card type it actually landed on, max_model_len, vLLM version,
and the resolved run_config policy (thinking_off/system_fold/output_channel/
reasoning_effort), alongside the existing RunManifest fields (git sha, seed,
temperature, dataset hashes).

Read at RUNTIME (not assumed from the launch args) so the manifest reflects what
actually happened -- e.g. `$SLURMD_NODENAME` / `nvidia-smi` are queried on the
node the job landed on, not the node it was requested for.
"""
from __future__ import annotations
import os
import subprocess
from dataclasses import dataclass, asdict
from typing import Optional

from llm.run_config import RunConfig, get_run_config


def capture_gpu_node() -> Optional[str]:
    """`$SLURMD_NODENAME` if set (the node SLURM actually scheduled the job on),
    else `$HOSTNAME`/`hostname` as a fallback for a non-SLURM/interactive run.
    Returns None (never fabricated) if nothing is available."""
    node = os.environ.get("SLURMD_NODENAME") or os.environ.get("HOSTNAME")
    if node:
        return node
    try:
        return subprocess.run(["hostname"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except Exception:
        return None


def capture_gpu_type() -> Optional[str]:
    """`nvidia-smi --query-gpu=name --format=csv,noheader` for GPU index 0 -- the
    actual card type the server process landed on. Returns None (flagged, not
    guessed) if nvidia-smi is unavailable (e.g. a CPU-only smoke/test run)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return None
        lines = [l.strip() for l in out.stdout.splitlines() if l.strip()]
        return lines[0] if lines else None
    except Exception:
        return None


def capture_vllm_version() -> Optional[str]:
    try:
        import vllm
        return getattr(vllm, "__version__", None)
    except Exception:
        return None


@dataclass
class RunConfigPolicy:
    """The resolved run_config.RunConfig fields that determine which served-path
    behavior actually ran for this model -- proves which thinking-off/system-fold/
    output-channel path was taken, not just which family pattern matched."""
    family: str
    thinking_off: bool
    system_fold: bool
    output_channel: str
    reasoning_effort: Optional[str]
    risky: bool

    @classmethod
    def from_run_config(cls, cfg: RunConfig) -> "RunConfigPolicy":
        return cls(family=cfg.family, thinking_off=cfg.thinking_off,
                  system_fold=cfg.system_fold, output_channel=cfg.output_channel,
                  reasoning_effort=cfg.reasoning_effort, risky=cfg.risky)


@dataclass
class HardwareProvenance:
    """The fields Khang asked to be added to the per-model run manifest, on top of
    RunManifest's existing model_id/seed/temperature/max_tokens/max_model_len/
    vllm_version/git_sha/dataset_hashes. A None field means it could not be
    captured at run time -- surfaced, never silently omitted or fabricated."""
    tensor_parallel_size: Optional[int]
    gpu_node: Optional[str]
    gpu_type: Optional[str]
    max_model_len: Optional[int]
    vllm_version: Optional[str]
    run_config_policy: dict

    def to_dict(self) -> dict:
        return asdict(self)

    def unavailable_fields(self) -> list[str]:
        """Surface (charter §2) which provenance fields could not be captured this
        run, so a caller can flag it rather than silently ship a partial manifest."""
        return [k for k, v in self.to_dict().items() if v is None]


def capture_hardware_provenance(model_name: str, *, tensor_parallel_size: int,
                                max_model_len: Optional[int]) -> HardwareProvenance:
    cfg = get_run_config(model_name)
    return HardwareProvenance(
        tensor_parallel_size=tensor_parallel_size,
        gpu_node=capture_gpu_node(),
        gpu_type=capture_gpu_type(),
        max_model_len=max_model_len,
        vllm_version=capture_vllm_version(),
        run_config_policy=RunConfigPolicy.from_run_config(cfg).__dict__,
    )
