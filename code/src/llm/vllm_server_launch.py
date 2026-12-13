"""
Launch + wait-for-ready helpers for a real vLLM OpenAI-compatible SERVER process
(the multi-turn transport is a served model, not the offline in-process engine).
Pure process/HTTP plumbing, no game logic.

`launch_server_for_model` resolves a roster model name's per-family `vllm serve`
flags from `llm/run_config.py` -- the same registry `games/client.py`'s
`VLLMServerClient` reads for its message-prep policy.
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
    terminate it (`proc.terminate(); proc.wait()`) when done.

    `served_model_name` -- without this, vLLM registers the model under a name
    derived from `model_path` (often the full local path), and any client
    request naming a different `model=` string 404s ("The model `X` does not
    exist"). Pass the same string the client's `model=` field will use (this
    project's convention: the short display name, e.g. "qwen3-0.6b").

    `trust_remote_code` -- defaults to True, mirroring `llm/vllm_backend.py`'s
    offline `VLLMBatchClient` (VLLM_TRUST_REMOTE_CODE env, default "1"). A model
    whose repo ships custom modeling code is rejected by `vllm serve` without
    it.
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
    from `llm/run_config.py`.

    `model_name` is looked up via `get_run_config`, which raises ValueError on an
    unmapped or explicitly-dropped model, unless the caller already resolved or
    overrode a `run_config` explicitly. `served_model_name` is always set to
    `model_name` (this project's serve/client naming convention).

    `extra_args` (if given) are appended AFTER the family's own `serve_flags`.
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
