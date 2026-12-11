"""Tests for extend_pools.extend_run — hermetic (no .dta, no key, no GPU).

The critical contract: build_extension_groups guarantees ALL returned groups are
non-duplicates of existing compositions.  extend_run must take exactly n_new groups
(groups[:n_new]), NOT re-filter by set-membership (which always passes all groups
and causes a count-mismatch RuntimeError — the v4 dedup-inversion bug).

Hermeticity contract: extend_run must accept mock=True and pass it through to its
internal build_personas call.  Without this, tests that use synthetic city names
(e.g. "TestCity", "NineCity") fail with KeyError on any machine where the IVS .dta
files exist at the default paths (POOL_SOURCES has no entry for synthetic names).
CI passes because the CI runner has no IVS data; the pre-push hook fails locally.

vLLM W&B tests: extend_pools.main() with provider="vllm" must mirror the
run_api_batch_with_wandb offline guard — check is_offline BEFORE finish_run, and
skip register_wandb_poll on an offline run to avoid registering a wandb: poll the
laptop can never resolve.
"""
from __future__ import annotations

import json
import os
import random
from unittest.mock import MagicMock, patch

import pytest

from llm.run_single_shot import build_personas
from llm.client import ModelResponse
from games.pgg_environment import _LABELS
from games.pgg_extend_pools import extend_run


# --------------------------------------------------------------------------- #
# Minimal mock client (same shape as StageMock in test_herrmann.py)
# --------------------------------------------------------------------------- #
class _StageMock:
    model = "stagemock"

    def complete_batch(self, items, *, temperature=0.0, max_tokens=512):
        out = {}
        for cid, _b in items:
            if "_c_" in cid:
                action = {"contribute": 10}
            else:
                action = {"deduct": {lab: 0 for lab in _LABELS}}
            out[cid] = ModelResponse(
                text=json.dumps({"reasoning": "r", "belief": "b", "action": action})
            )
        return out


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _make_base_run(tmp_path, city: str, n_groups: int, n_rounds: int = 2) -> str:
    """Run a base game for `city` with n_groups groups, write to a JSONL, return path."""
    from games.pgg_environment import run_herrmann

    personas = build_personas(pools=[city], n_per_pool=n_groups * 4, mock=True,
                              rng=random.Random(42))
    result = run_herrmann(
        _StageMock(), personas,
        n_rounds=n_rounds, conditions=("N", "P"),
        rng=random.Random(42),
    )
    path = str(tmp_path / f"herrmann_{city.lower()}.jsonl")
    with open(path, "w") as fh:
        for r in result["records"]:
            fh.write(json.dumps(r) + "\n")
    return path


# --------------------------------------------------------------------------- #
# The core regression test: +1 group extension
# --------------------------------------------------------------------------- #
def test_extend_run_plus1_group(tmp_path):
    """A city with n_existing groups extended by +1 returns exactly 1 new group.

    This is the direct repro of the v4 dedup-inversion bug: the old code filtered
    groups by `not in existing_sets`, which passed ALL n_groups_target groups
    (build_extension_groups guarantees none are duplicates), so len(new_groups) was
    n_groups_target instead of 1, and the RuntimeError always fired.
    """
    city = "TestCity"
    n_existing = 4
    n_target = n_existing + 1  # extend by exactly 1

    run_path = _make_base_run(tmp_path, city, n_existing, n_rounds=2)

    # Count records before extension
    with open(run_path) as fh:
        before = [json.loads(l) for l in fh if l.strip()]
    before_city = [r for r in before if r["city"] == city]

    result = extend_run(
        _StageMock(), run_path,
        pools_to_extend=[city],
        n_groups_target=n_target,
        n_rounds=2,
        conditions=("N", "P"),
        ledger=False,
        wvs_path=None, evs_path=None,
        mock=True,
    )

    assert result["new_records_by_pool"][city] > 0, "must produce new records"

    # Verify exactly 1 new group was added
    with open(run_path) as fh:
        after = [json.loads(l) for l in fh if l.strip()]
    after_city = [r for r in after if r["city"] == city]
    groups_after = {r["group"] for r in after_city}
    assert len(groups_after) == n_target, (
        f"Expected {n_target} groups after extension, got {len(groups_after)}"
    )
    # Original records untouched
    assert len(after) >= len(before)
    assert len(after_city) > len(before_city)


# --------------------------------------------------------------------------- #
# +9 group extension
# --------------------------------------------------------------------------- #
def test_extend_run_plus9_groups(tmp_path):
    """A city needing +9 groups returns exactly 9 new groups."""
    city = "NineCity"
    n_existing = 7
    n_target = n_existing + 9  # need 16 total

    run_path = _make_base_run(tmp_path, city, n_existing, n_rounds=2)

    result = extend_run(
        _StageMock(), run_path,
        pools_to_extend=[city],
        n_groups_target=n_target,
        n_rounds=2,
        conditions=("N", "P"),
        ledger=False,
        wvs_path=None, evs_path=None,
        mock=True,
    )

    assert result["new_records_by_pool"][city] > 0

    with open(run_path) as fh:
        after = [json.loads(l) for l in fh if l.strip()]
    groups_after = {r["group"] for r in after if r["city"] == city}
    assert len(groups_after) == n_target, (
        f"Expected {n_target} groups after extension, got {len(groups_after)}"
    )


# --------------------------------------------------------------------------- #
# Hermeticity: extend_run must accept mock=True and bypass IVS lookup
# --------------------------------------------------------------------------- #
def test_extend_run_mock_bypasses_ivs_for_synthetic_city(tmp_path):
    """extend_run with mock=True never calls load_respondents, even if IVS paths exist.

    Regression guard for the environment-dependent KeyError: without mock=True, the
    internal build_personas call checks os.path.exists(_DEFAULT_WVS/EVS).  On a machine
    with IVS data (e.g. the cluster or Khang's local machine), that returns True and
    load_respondents is called with pools=["SyntheticCity"] →
    POOL_SOURCES["SyntheticCity"] → KeyError.  CI was green because CI has no IVS data
    (synthetic fallback), but the pre-push hook failed locally.  mock=True must
    short-circuit that lookup entirely.
    """
    city = "SyntheticCity"
    run_path = _make_base_run(tmp_path, city, n_groups=3, n_rounds=2)

    # Simulate IVS files being present at the default paths, so that without mock=True
    # the internal build_personas call would try load_respondents and raise KeyError.
    with patch("os.path.exists", return_value=True):
        result = extend_run(
            _StageMock(), run_path,
            pools_to_extend=[city],
            n_groups_target=4,
            n_rounds=2,
            conditions=("N", "P"),
            ledger=False,
            wvs_path=None, evs_path=None,
            mock=True,
        )

    assert result["new_records_by_pool"][city] > 0


# --------------------------------------------------------------------------- #
# vLLM W&B path: offline guard
# --------------------------------------------------------------------------- #
class TestExtendPoolsVLLMWandB:
    """Regression guard for the offline-guard omission caught in PR #78 review.

    The vLLM elif block in extend_pools.main() must check is_offline BEFORE
    finish_run (while the run object is still alive with its settings.mode).
    Without this guard, an offline-mode run (network-failure fallback) returns a
    truthy run_id from finish_run, and register_wandb_poll gets called with an id
    the laptop can never resolve — a poll that just expires silently.

    These tests call main() with all heavy operations mocked so they run hermetically
    (no GPU, no IVS data, no actual wandb traffic).
    """

    def _run_main_vllm(self, tmp_path, online: bool = True):
        """Invoke extend_pools.main() in vLLM mode; return the mock wandb_utils module."""
        from games.pgg_extend_pools import main

        # Minimal (empty) run file — extend_run is mocked to bypass real I/O.
        run_file = tmp_path / "herrmann_fake-model.jsonl"
        run_file.write_text("")

        # Fake W&B run with configurable mode.
        fake_run = MagicMock()
        fake_run.settings = MagicMock()
        fake_run.settings.mode = "online" if online else "offline"

        mock_wu = MagicMock()
        mock_wu.init_run.return_value = fake_run
        mock_wu.finish_run.return_value = "fake-run-id-abc123"
        mock_wu.write_run_id.return_value = None
        mock_wu.register_wandb_poll.return_value = None
        mock_wu.WANDB_ENTITY = "test-entity"
        mock_wu.WANDB_PROJECT = "test-project"

        # Fake vllm_backend module — avoids importing vllm / torch at test time.
        fake_vllm_mod = MagicMock()
        fake_vllm_mod.VLLMBatchClient.return_value = MagicMock()

        fake_result = {
            "new_records_by_pool": {"Boston": 4},
            "total_new_records": 4,
            "run_path": str(run_file),
            "dedup_verified": {},
            "usages": [],
            "refusal_rate": 0.0,
            "n_decisions": 0,
        }

        argv = [
            "extend_pools",
            "--model-path", "/fake/path/llama",
            "--name", "fake-model",
            "--pools", "Boston",
            "--n-groups", "17",
            "--no-ledger",
            "--run", str(run_file),
        ]

        with (
            patch("sys.argv", argv),
            patch("llm.client.load_env"),
            patch.dict("sys.modules", {
                "wandb_utils": mock_wu,
                "llm.vllm_backend": fake_vllm_mod,
            }),
            patch("games.pgg_extend_pools.extend_run", return_value=fake_result),
        ):
            main()

        return mock_wu

    def test_vllm_wandb_online_registers_poll(self, tmp_path):
        """Online vLLM run: init_run, finish_run, write_run_id, and register_wandb_poll
        all called; run_id is threaded through to the poll registration."""
        wu = self._run_main_vllm(tmp_path, online=True)
        wu.init_run.assert_called_once()
        wu.finish_run.assert_called_once()
        wu.write_run_id.assert_called_once()
        wu.register_wandb_poll.assert_called_once()
        call_args = wu.register_wandb_poll.call_args
        assert "fake-run-id-abc123" in str(call_args)

    def test_vllm_wandb_offline_skips_poll(self, tmp_path, capsys):
        """Offline vLLM run: register_wandb_poll NOT called; warning printed to stderr."""
        wu = self._run_main_vllm(tmp_path, online=False)
        wu.init_run.assert_called_once()
        wu.finish_run.assert_called_once()
        wu.write_run_id.assert_called_once()
        # The critical assertion: register_wandb_poll must be skipped for offline runs.
        wu.register_wandb_poll.assert_not_called()
        captured = capsys.readouterr()
        assert "OFFLINE" in captured.err
        assert "wandb sync --sync-all" in captured.err
