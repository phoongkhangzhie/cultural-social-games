"""
2026-07-19 offline-backend task: `run_full.py` gets an additive, flag-gated
`--backend {server,offline}` CLI flag (default "server") so the multi-turn
games can run through an in-process `games.client.VLLMOfflineClient` instead
of the `vllm serve` HTTP-server path -- an ENGINEERING optimization (faster/
more-robust generation on the remaining big models + seeds 1-2), not a
science change.

Hermetic (no GPU/model-launch/vLLM import needed) -- inspects `main`'s ACTUAL
source (not a hand-duplicated copy) so these tests can't silently drift from
the real CLI wiring; see engineer memory's "inspect.getsource + regex for CLI
defaults" pattern (also used by test_run_full_seeds_default.py,
test_run_full_wait_ready_timeout.py in this same directory).

Covers:
  (a) --backend defaults to "server" -- the ~5 models running right now (and
      every existing invocation with no --backend flag) get byte-identical
      behavior to before this flag existed.
  (b) the offline branch never calls launch_server_for_model/wait_ready --
      the whole point of the flag (no subprocess, no readiness timeout, no
      port).
  (c) the offline branch constructs games.client.VLLMOfflineClient, not
      VLLMServerClient.
  (d) the offline engine is torn down in the `finally` block, mirroring the
      server path's shutdown_server(proc).
"""
from __future__ import annotations

import inspect
import re

import runner.run as RF


def _main_source() -> str:
    return inspect.getsource(RF.main)


def test_backend_flag_defaults_to_server():
    src = _main_source()
    m = re.search(r'"--backend".*?default="(\w+)"', src, re.DOTALL)
    assert m, "could not locate the --backend argparse default in run_full.main's source"
    assert m.group(1) == "server"


def test_backend_flag_only_allows_server_or_offline():
    src = _main_source()
    m = re.search(r'"--backend",\s*choices=(\[[^\]]*\])', src, re.DOTALL)
    assert m, "could not locate the --backend argparse choices in run_full.main's source"
    choices = eval(m.group(1))
    assert set(choices) == {"server", "offline"}


def test_offline_branch_never_launches_a_server_or_waits_ready():
    src = _main_source()
    # Isolate the offline branch: from `if args.backend == "offline":` up to
    # the matching `else:` that guards the server path.
    m = re.search(
        r'if args\.backend == "offline":(.*?)\n    else:\n(.*?)client = VLLMServerClient',
        src, re.DOTALL)
    assert m, "could not locate the backend-dispatch if/else in run_full.main's source"
    offline_branch, server_branch = m.group(1), m.group(2)
    assert "launch_server_for_model(" not in offline_branch
    assert "wait_ready(" not in offline_branch
    # sanity: the server branch DOES still call these (unchanged default path)
    assert "launch_server_for_model(" in server_branch
    assert "wait_ready(" in server_branch


def test_offline_branch_constructs_vllm_offline_client():
    src = _main_source()
    m = re.search(r'if args\.backend == "offline":(.*?)\n    else:', src, re.DOTALL)
    assert m, "could not locate the offline branch in run_full.main's source"
    offline_branch = m.group(1)
    assert "from games.client import VLLMOfflineClient" in offline_branch
    assert "VLLMOfflineClient(" in offline_branch
    assert "VLLMServerClient" not in offline_branch


def test_offline_client_torn_down_in_finally():
    src = _main_source()
    m = re.search(r"finally:\n(.*?)\Z", src, re.DOTALL)
    assert m, "could not locate the finally block in run_full.main's source"
    finally_block = m.group(1)
    assert "offline_client" in finally_block
    assert "offline_client.close()" in finally_block
    # the pre-existing server-path teardown must still be there, unchanged
    assert "shutdown_server(proc)" in finally_block


def test_port_and_skip_launch_help_text_documents_offline_irrelevance():
    src = _main_source()
    m = re.search(r'"--backend".*?help=((?:"[^"]*"\s*)+)\)', src, re.DOTALL)
    assert m, "could not locate the --backend help text in run_full.main's source"
    help_text = m.group(1).lower()
    assert "ignored" in help_text or "meaningless" in help_text or "irrelevant" in help_text


def test_offline_client_construction_does_not_override_max_num_seqs():
    """`VLLMOfflineClient` resolves `max_num_seqs` itself (explicit arg -> env
    VLLM_MAX_NUM_SEQS -> default 512, 2026-07-19 spec refinement) -- run_full.py
    must NOT pass a `max_num_seqs=` kwarg at the construction call site, or it
    would silently short-circuit the env-var override path (the whole point
    of threading VLLM_MAX_NUM_SEQS through the sbatch/submit_model_chain.sh
    layer with no code changes needed)."""
    src = _main_source()
    m = re.search(r"VLLMOfflineClient\((.*?)\)\n", src, re.DOTALL)
    assert m, "could not locate the VLLMOfflineClient(...) construction call"
    call_args = m.group(1)
    assert "max_num_seqs" not in call_args
