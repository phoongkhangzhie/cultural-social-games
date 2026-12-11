"""
Application-level sharding scope addition (2026-07-18, supersedes the
abandoned vLLM `--data-parallel-size` fan-out): `run_one_seed(..., shard_index=,
shard_count=)` writes per-SHARD `<game>_shard<i>of<N>_records.jsonl` +
`_manifest.json` instead of the game-split's bare `<game>_records.jsonl` --
concurrent shard-jobs of the SAME game share one `out_dir` (exactly like the
concurrent per-game jobs already do), so shard output must never collide.

Hermetic: same fake `run_herrmann_full`/`run_cooperation_full` pattern as
`test_run_one_seed_game_split.py` -- no GPU/model/vLLM server needed. These
fakes don't actually SLICE anything (the real slicing lives inside
`run_herrmann_full`/`run_cooperation_full`, covered by
`test_run_full_shard_slicing.py`) -- this file only proves `run_one_seed`'s
OWN file-naming/validation contract.
"""
from __future__ import annotations

import json
import os

import pytest

import runner.run as RF


def _fake_herrmann(client, model_name, *, wvs, evs, seed, out_dir, n_per_pool=None,
                    include_label=True, shard_index=None, shard_count=None, personas_frozen=None):
    return {"records": [{"id": "h0"}], "n_groups": 1, "elapsed_s": 1.0, "n_conversations": 1}


def _fake_cooperation(client, game, model_name, *, wvs, evs, seed, n_per_nation, out_dir,
                       include_label=True, shard_index=None, shard_count=None, personas_frozen=None):
    return [{"id": f"{game}0"}], [], 1.0


def test_sharded_single_game_writes_shard_suffixed_files(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "run_herrmann_full", _fake_herrmann)
    monkeypatch.setattr(RF, "run_cooperation_full", _fake_cooperation)

    out_dir = str(tmp_path / "seed_0")
    summary = RF.run_one_seed(
        client=None, model_name="fake-model", wvs="wvs.dta", evs="evs.dta", seed=0,
        n_per_nation_paro=1, n_per_nation_stereo=1, n_per_pool=1, out_dir=out_dir,
        games=("parochialism",), shard_index=1, shard_count=4)

    assert os.path.exists(os.path.join(out_dir, "parochialism_shard1of4_records.jsonl"))
    assert os.path.exists(os.path.join(out_dir, "parochialism_shard1of4_manifest.json"))
    assert not os.path.exists(os.path.join(out_dir, "parochialism_records.jsonl")), (
        "sharded output must never collide with the unsharded/bare game-split filename")

    with open(os.path.join(out_dir, "parochialism_shard1of4_manifest.json")) as fh:
        manifest = json.load(fh)
    assert manifest["shard_index"] == 1
    assert manifest["shard_count"] == 4
    assert summary["per_game"]["parochialism"]["shard_index"] == 1


def test_two_shards_of_the_same_game_dont_collide(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "run_herrmann_full", _fake_herrmann)
    monkeypatch.setattr(RF, "run_cooperation_full", _fake_cooperation)

    out_dir = str(tmp_path / "seed_0")
    RF.run_one_seed(
        client=None, model_name="fake-model", wvs="wvs.dta", evs="evs.dta", seed=0,
        n_per_nation_paro=1, n_per_nation_stereo=1, n_per_pool=1, out_dir=out_dir,
        games=("parochialism",), shard_index=0, shard_count=2)
    RF.run_one_seed(
        client=None, model_name="fake-model", wvs="wvs.dta", evs="evs.dta", seed=0,
        n_per_nation_paro=1, n_per_nation_stereo=1, n_per_pool=1, out_dir=out_dir,
        games=("parochialism",), shard_index=1, shard_count=2)

    assert os.path.exists(os.path.join(out_dir, "parochialism_shard0of2_records.jsonl"))
    assert os.path.exists(os.path.join(out_dir, "parochialism_shard1of2_records.jsonl"))


def test_shard_count_one_is_normalized_to_unsharded(tmp_path, monkeypatch):
    """`shard_count=1` (or omitted) must take the ORIGINAL bare game-split
    filename path -- a trivial one-shard "sharding" is not actually sharding."""
    monkeypatch.setattr(RF, "run_herrmann_full", _fake_herrmann)
    monkeypatch.setattr(RF, "run_cooperation_full", _fake_cooperation)

    out_dir = str(tmp_path / "seed_0")
    RF.run_one_seed(
        client=None, model_name="fake-model", wvs="wvs.dta", evs="evs.dta", seed=0,
        n_per_nation_paro=1, n_per_nation_stereo=1, n_per_pool=1, out_dir=out_dir,
        games=("parochialism",), shard_index=0, shard_count=1)

    assert os.path.exists(os.path.join(out_dir, "parochialism_records.jsonl"))
    assert not os.path.exists(os.path.join(out_dir, "parochialism_shard0of1_records.jsonl"))


def test_sharding_multiple_games_in_one_call_fails_loud(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "run_herrmann_full", _fake_herrmann)
    monkeypatch.setattr(RF, "run_cooperation_full", _fake_cooperation)

    out_dir = str(tmp_path / "seed_0")
    with pytest.raises(ValueError, match="exactly ONE game"):
        RF.run_one_seed(
            client=None, model_name="fake-model", wvs="wvs.dta", evs="evs.dta", seed=0,
            n_per_nation_paro=1, n_per_nation_stereo=1, n_per_pool=1, out_dir=out_dir,
            games=("herrmann", "parochialism"), shard_index=0, shard_count=2)


def test_invalid_shard_index_fails_loud(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "run_herrmann_full", _fake_herrmann)
    monkeypatch.setattr(RF, "run_cooperation_full", _fake_cooperation)

    out_dir = str(tmp_path / "seed_0")
    with pytest.raises(ValueError, match="shard_index"):
        RF.run_one_seed(
            client=None, model_name="fake-model", wvs="wvs.dta", evs="evs.dta", seed=0,
            n_per_nation_paro=1, n_per_nation_stereo=1, n_per_pool=1, out_dir=out_dir,
            games=("parochialism",), shard_index=4, shard_count=4)
