"""
2026-07-19 offline post-completion hang investigation: `--backend offline`
runs were observed live sitting at 100% GPU for hours AFTER every record was
already durably written to disk (JsonlCheckpointSink fsyncs each checkpoint;
`_write_jsonl_atomic` fsyncs+renames the final per-seed/per-game file) --
stdout looping "Rendering conversations 0%..." / "Processed prompts 0/N at
0.00 toks/s" forever. Intermittent: only SOME shards of the same run hung
(others exited cleanly), pointing to a race in vLLM's in-process
tensor-parallel engine teardown rather than a deterministic bug in this
codebase's own game loop (`games/engine.py::Runner.run` already terminates
deterministically via `StopIteration`).

This is a DEFENSIVE BACKSTOP, not a pinned root-cause fix: after every record
for this invocation is confirmed durably on disk (`completed=True`, set only
once the whole try body finishes without raising) AND `offline_client.close()`
has already run (in `finally`), it is SAFE to be aggressive -- force the
process to exit via `os._exit(0)`, bypassing Python's normal interpreter
teardown (atexit handlers, non-daemon multiprocessing child-process joins,
GC `__del__` calls) that a wedged vLLM worker/EngineCore process could
otherwise block on forever.

Hermetic -- no GPU/vLLM import. `os._exit`/`multiprocessing.active_children`
are monkeypatched so the test process itself is never killed.
"""
from __future__ import annotations

import inspect
import re
from unittest.mock import MagicMock

import runner.run as RF


# --------------------------------------------------------------------------- #
# _should_force_exit_offline -- pure decision function
# --------------------------------------------------------------------------- #
def test_should_force_exit_offline_true_when_offline_and_completed():
    assert RF._should_force_exit_offline("offline", True) is True


def test_should_force_exit_offline_false_when_server_backend():
    assert RF._should_force_exit_offline("server", True) is False


def test_should_force_exit_offline_false_when_not_completed():
    """An exception mid-run (records NOT confirmed durable) must never trigger
    the aggressive exit -- only a fully-succeeded invocation does."""
    assert RF._should_force_exit_offline("offline", False) is False


def test_should_force_exit_offline_false_for_both_conditions_false():
    assert RF._should_force_exit_offline("server", False) is False


# --------------------------------------------------------------------------- #
# _force_exit_offline_backstop -- the actual termination side effects
# --------------------------------------------------------------------------- #
def test_force_exit_offline_backstop_calls_os_exit_zero(monkeypatch):
    calls = []
    monkeypatch.setattr(RF.os, "_exit", lambda code: calls.append(code))
    monkeypatch.setattr(RF.multiprocessing, "active_children", lambda: [])
    RF._force_exit_offline_backstop()
    assert calls == [0]


def test_force_exit_offline_backstop_terminates_active_children_first(monkeypatch):
    fake_child_1 = MagicMock()
    fake_child_2 = MagicMock()
    monkeypatch.setattr(RF.multiprocessing, "active_children",
                        lambda: [fake_child_1, fake_child_2])
    exit_calls = []
    monkeypatch.setattr(RF.os, "_exit", lambda code: exit_calls.append(code))
    RF._force_exit_offline_backstop()
    fake_child_1.terminate.assert_called_once()
    fake_child_2.terminate.assert_called_once()
    assert exit_calls == [0]


def test_force_exit_offline_backstop_survives_a_child_that_raises_on_terminate(monkeypatch):
    """A best-effort terminate -- one misbehaving child must not stop the
    backstop from reaching the guaranteed os._exit(0)."""
    angry_child = MagicMock()
    angry_child.terminate.side_effect = RuntimeError("boom")
    monkeypatch.setattr(RF.multiprocessing, "active_children", lambda: [angry_child])
    exit_calls = []
    monkeypatch.setattr(RF.os, "_exit", lambda code: exit_calls.append(code))
    RF._force_exit_offline_backstop()
    assert exit_calls == [0]


# --------------------------------------------------------------------------- #
# main()'s wiring -- source-inspection (hermetic, no GPU launch needed; same
# pattern as test_run_full_backend_flag.py in this directory).
# --------------------------------------------------------------------------- #
def _main_source() -> str:
    return inspect.getsource(RF.main)


def test_main_sets_completed_true_only_after_the_try_body_finishes():
    src = _main_source()
    assert "completed = False" in src
    assert "completed = True" in src
    # `completed = True` must appear textually AFTER the seed loop and the
    # rollup/subset-write logic, i.e. near the end of the try body -- not
    # inside the finally block (which always runs, success or failure).
    finally_idx = src.index("finally:")
    completed_true_idx = src.index("completed = True")
    assert completed_true_idx < finally_idx, (
        "`completed = True` must be set inside the try body, before `finally:` -- "
        "never inside the finally block itself (which runs on the exception path too)")


def test_main_calls_backstop_only_after_the_finally_block():
    src = _main_source()
    finally_idx = src.index("finally:")
    backstop_call_idx = src.index("_force_exit_offline_backstop()")
    should_exit_idx = src.index("_should_force_exit_offline(")
    assert finally_idx < should_exit_idx < backstop_call_idx, (
        "the exit-backstop must be gated + invoked AFTER the finally block "
        "(so offline_client.close() has already run) -- not inside try/finally")


def test_main_gates_backstop_call_on_should_force_exit_offline():
    src = _main_source()
    m = re.search(
        r"if _should_force_exit_offline\(([^)]*)\):\s*\n\s*_force_exit_offline_backstop\(\)",
        src)
    assert m, "backstop call must be gated by `if _should_force_exit_offline(...):`"
    call_args = m.group(1)
    assert "args.backend" in call_args
    assert "completed" in call_args


def test_offline_client_torn_down_in_finally_bounded_block():
    """Same intent as test_run_full_backend_flag.py's `finally` check, but
    bounded to the finally SUITE itself (this task adds code AFTER the
    finally block, so the old `finally:\\n(.*?)\\Z`-to-end-of-source anchor
    no longer holds)."""
    src = _main_source()
    m = re.search(r"finally:\n((?:[ \t]{8}.*\n?)+)", src)
    assert m, "could not locate the bounded finally suite in run_full.main's source"
    finally_block = m.group(1)
    assert "offline_client" in finally_block
    assert "offline_client.close()" in finally_block
    assert "shutdown_server(proc)" in finally_block
    # the exit-backstop call must NOT be inside the finally suite itself
    assert "_force_exit_offline_backstop()" not in finally_block
