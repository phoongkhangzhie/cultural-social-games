"""
2026-07-19 per-game max_model_len task: CLI wiring in `run_full.main` --
inspects `main`'s ACTUAL source (not a hand-duplicated copy) so these tests
can't silently drift from the real CLI, mirroring the convention in
test_run_full_backend_flag.py / engineer memory's "inspect.getsource + regex
for CLI defaults" pattern.

Covers:
  (a) --max-model-len's default changed from the old hardcoded 32768 to None
      (an unset global override -- letting the per-game defaults take effect
      by default, everywhere in the chain).
  (b) --max-model-len-herrmann/-parochialism/-stereotype exist, default None.
  (c) every callsite that used to read args.max_model_len directly (offline
      client construction, server launch, hardware-provenance capture) now
      uses the resolved+clamped `effective` value instead -- so the per-game
      resolution/clamp actually reaches the GPU-launch path, not just a
      dead helper function nobody calls.
"""
from __future__ import annotations

import inspect
import re

import runner.run as RF


def _main_source() -> str:
    return inspect.getsource(RF.main)


def test_global_max_model_len_default_is_none_not_the_old_32768():
    src = _main_source()
    m = re.search(r'"--max-model-len",\s*type=int,\s*default=(\w+)', src)
    assert m, "could not locate the --max-model-len argparse default in run_full.main's source"
    assert m.group(1) == "None"


def test_per_game_max_model_len_flags_exist_and_default_to_none():
    src = _main_source()
    for flag, attr in [
        ("--max-model-len-herrmann", "max_model_len_herrmann"),
        ("--max-model-len-parochialism", "max_model_len_parochialism"),
        ("--max-model-len-stereotype", "max_model_len_stereotype"),
    ]:
        m = re.search(re.escape(f'"{flag}"') + r',\s*type=int,\s*default=(\w+)', src)
        assert m, f"could not locate {flag} argparse default in run_full.main's source"
        assert m.group(1) == "None"
        # sanity: dest resolves to the expected attribute name (argparse's
        # default hyphen->underscore dest derivation) -- used elsewhere by
        # resolve_max_model_len via getattr(args, attr).
        assert attr == flag.lstrip("-").replace("-", "_")


def test_main_resolves_and_clamps_max_model_len_before_launch():
    src = _main_source()
    assert "resolve_max_model_len(games, args)" in src
    assert "clamp_max_model_len_to_native(" in src


def test_offline_client_uses_resolved_effective_not_raw_args_max_model_len():
    src = _main_source()
    m = re.search(r'if args\.backend == "offline":(.*?)\n    else:', src, re.DOTALL)
    assert m, "could not locate the offline branch in run_full.main's source"
    offline_branch = m.group(1)
    assert "max_model_len=effective" in offline_branch
    assert "max_model_len=args.max_model_len" not in offline_branch


def test_server_launch_uses_resolved_effective_not_raw_args_max_model_len():
    src = _main_source()
    m = re.search(r"proc = launch_server_for_model\((.*?)\)\n", src, re.DOTALL)
    assert m, "could not locate the launch_server_for_model(...) call"
    call_args = m.group(1)
    assert "max_model_len=effective" in call_args
    assert "args.max_model_len" not in call_args


def test_hardware_provenance_capture_uses_resolved_effective():
    src = _main_source()
    m = re.search(r"hw = capture_hardware_provenance\((.*?)\)\n", src, re.DOTALL)
    assert m, "could not locate the capture_hardware_provenance(...) call"
    call_args = m.group(1)
    assert "max_model_len=effective" in call_args
    assert "args.max_model_len" not in call_args


def test_manifests_record_the_resolved_per_game_breakdown():
    """Surface, never silently drop (charter): every manifest this script
    writes must record what max_model_len actually ran, not just imply a
    single number that could be wrong for 2 of the 3 games."""
    src = _main_source()
    assert "max_model_len_per_game" in src
    assert "max_model_len_effective" in src
