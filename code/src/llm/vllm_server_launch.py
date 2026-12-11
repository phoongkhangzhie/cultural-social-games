"""
Launch + wait-for-ready helpers for a real vLLM OpenAI-compatible SERVER process
(methodology/multi-turn-game-build-spec.md Section 1 -- the multi-turn transport is
a served model, not the offline in-process engine). Pure process/HTTP plumbing, no
game logic -- kept separate from `vllm_server_client.py` (the HTTP client) so either
can be unit-tested without the other.

`launch_server_for_model` (2026-07-16 RUN-CONFIG pass) is the single source of truth
for the cluster launch: it resolves a roster model name's per-family `vllm serve`
flags from `probe/run_config.py` (methodology/thinking-mode-policy.md) -- the SAME
registry `games/client.py`'s `VLLMServerClient` reads for its message-prep policy --
so the launch flags and the client policy can never silently drift apart.
"""
from __future__ import annotations
import subprocess
import time
import urllib.error
import urllib.request
from typing import Optional

from .run_config import RunConfig, get_run_config


def launch_server(model_path: str, *, port: int = 8000,
                  served_model_name: Optional[str] = None,
                  tensor_parallel_size: int = 1,
                  gpu_memory_utilization: float = 0.85,
                  max_model_len: Optional[int] = None,
                  enable_prefix_caching: bool = True,
                  trust_remote_code: bool = True,
                  extra_args: Optional[list[str]] = None,
                  log_path: Optional[str] = None) -> subprocess.Popen:
    """Spawns `vllm serve <model_path> ...` as a background process. The caller
    owns the process: call `wait_ready` to block until the server answers, and
    terminate it (`proc.terminate(); proc.wait()`) when done. `--enable-prefix-
    caching` is the key knob the multi-turn design leans on (spec Section 1) --
    it mitigates the token-growth cost of a persona's growing conversation thread.

    `served_model_name` -- WITHOUT this, vLLM registers the model under a name
    derived from `model_path` (often the full local path), and any client
    request naming a DIFFERENT `model=` string 404s ("The model `X` does not
    exist") even though the server is up and healthy -- confirmed live
    (2026-07-16 smoke run). Pass the SAME string the client's `model=` field
    will use (this project's convention: the short display name, e.g.
    "qwen3-0.6b") so `vllm serve --served-model-name <that>` registers it under
    the name the client actually requests.

    `trust_remote_code` -- defaults to True, mirroring `probe/vllm_backend.py`'s
    offline `VLLMBatchClient` (VLLM_TRUST_REMOTE_CODE env, default "1") -- confirmed
    load-bearing live (2026-07-16 dry-run): nemotron-3-nano-4b's custom `NemotronHForCausalLM`
    modeling code 400s `vllm serve` with "contains custom code which must be executed"
    without this flag, even though vLLM uses its own native kernel once trusted (not the
    repo's Python). Without a default here, this SERVER launch path silently diverged from
    the offline path's long-standing default.

    NO `--data-parallel-size` knob (2026-07-18, DROPPED, Khang's design pivot):
    a `--data-parallel-size N` server (N>1) never reached `wait_ready`'s ready
    state within a 1800s ceiling on the cluster's pinned vLLM 0.19.0 -- a
    single-node, finicky, unresolved readiness bug (see `runner/run_full.py`'s
    module docstring + the dropped dp_test cluster investigation). REPLACED by
    application-level sharding: N independent plain tp-only SLURM jobs, each a
    normal DP=1 server, each processing a disjoint shard of one game's work
    (`games/herrmann.py`'s `dispatch_gids`, `runner/run_full.py`'s
    `--shard-index`/`--shard-count`) -- this launcher never emits
    `--data-parallel-size` at all now, so the readiness bug cannot recur here.
    """
    args = ["vllm", "serve", model_path,
           "--port", str(port),
           "--tensor-parallel-size", str(tensor_parallel_size),
           "--gpu-memory-utilization", str(gpu_memory_utilization)]
    if served_model_name:
        args += ["--served-model-name", served_model_name]
    if enable_prefix_caching:
        args.append("--enable-prefix-caching")
    if trust_remote_code:
        args.append("--trust-remote-code")
    if max_model_len:
        args += ["--max-model-len", str(max_model_len)]
    if extra_args:
        args += extra_args
    log_f = open(log_path, "w") if log_path else subprocess.DEVNULL
    return subprocess.Popen(args, stdout=log_f, stderr=subprocess.STDOUT)


def launch_server_for_model(model_path: str, model_name: str, *, port: int = 8000,
                            tensor_parallel_size: int = 1,
                            gpu_memory_utilization: float = 0.85,
                            max_model_len: Optional[int] = None,
                            enable_prefix_caching: bool = True,
                            extra_args: Optional[list[str]] = None,
                            log_path: Optional[str] = None,
                            run_config: Optional[RunConfig] = None) -> subprocess.Popen:
    """`launch_server`, but with the per-family reasoning-parser/plugin flags composed in
    from `probe/run_config.py` -- ONE call site for "serve this roster model correctly".

    `model_name` is looked up via `get_run_config` (FAIL LOUD -- ValueError -- on an
    unmapped or explicitly-dropped model, same as the registry itself; an unmapped model
    launched onto a real GPU is a forgotten config, not a "use defaults" case) unless the
    caller already resolved/overrode a `run_config` explicitly. `served_model_name` is
    always set to `model_name` (this project's serve/client naming convention -- see
    `launch_server`'s docstring on why that flag is load-bearing).

    `extra_args` (if given) are appended AFTER the family's own `serve_flags` -- e.g. a
    caller adding `--guided-json` for a family whose decoding needs it (a hardware/
    decoding-layer concern, separate from this registry's reasoning-mode policy).
    """
    cfg = run_config or get_run_config(model_name)
    combined_extra = list(cfg.serve_flags) + list(extra_args or [])
    return launch_server(
        model_path, port=port, served_model_name=model_name,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len, enable_prefix_caching=enable_prefix_caching,
        extra_args=combined_extra, log_path=log_path,
    )


def wait_ready(port: int = 8000, *, timeout_s: int = 900, poll_s: int = 5) -> bool:
    """Polls `GET /v1/models` until it answers 200 or `timeout_s` elapses."""
    url = f"http://localhost:{port}/v1/models"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(poll_s)
    return False


def shutdown_server(proc: subprocess.Popen, *, timeout_s: int = 30) -> None:
    """Best-effort graceful-then-forced shutdown of a launched server process."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=timeout_s)
