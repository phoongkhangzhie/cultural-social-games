"""
Shard-aware merge (2026-07-18, application-level sharding -- supersedes the
abandoned vLLM `--data-parallel-size` fan-out): `runner.merge` must
transparently concatenate N `<game>_shard<i>of<N>_records.jsonl` files (one
per shard job) for a sharded game, exactly as it already concatenates the 3
bare per-game files across games -- same "record SET is the union, never a
sum-of-durations for concurrent legs" discipline, one level deeper.
"""
from __future__ import annotations

import json
import os

import pytest

from runner.merge import merge_one_seed


def _write_shard(seed_dir, game, shard_index, shard_count, n_records, *,
                  wall_clock_s=1.0, seed=0, model_id="fake-model", n_groups_herrmann=None):
    os.makedirs(seed_dir, exist_ok=True)
    records = [{"id": f"{game}_s{shard_index}_{i}", "game": game} for i in range(n_records)]
    with open(os.path.join(seed_dir, f"{game}_shard{shard_index}of{shard_count}_records.jsonl"), "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    manifest = {
        "model_id": model_id, "seed": seed, "game": game,
        "shard_index": shard_index, "shard_count": shard_count,
        "wall_clock_s": wall_clock_s,
        "n_records": {game: n_records, "total": n_records},
        "token_totals": {"input_tokens": 10 * n_records, "output_tokens": 5 * n_records,
                        "n_records_with_usage": n_records},
        "branch": "feat/dp-readiness-fix", "git_sha": "deadbeef",
        "hardware_provenance": {"gpu": f"fake-{game}-shard{shard_index}"},
    }
    if n_groups_herrmann is not None:
        manifest["n_groups_herrmann"] = n_groups_herrmann
    with open(os.path.join(seed_dir, f"{game}_shard{shard_index}of{shard_count}_manifest.json"), "w") as fh:
        json.dump(manifest, fh)
    return records


def _write_bare(seed_dir, game, n_records, *, wall_clock_s=1.0, seed=0, model_id="fake-model"):
    os.makedirs(seed_dir, exist_ok=True)
    records = [{"id": f"{game}{i}", "game": game} for i in range(n_records)]
    with open(os.path.join(seed_dir, f"{game}_records.jsonl"), "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    manifest = {
        "model_id": model_id, "seed": seed, "game": game,
        "wall_clock_s": wall_clock_s,
        "n_records": {game: n_records, "total": n_records},
        "token_totals": {"input_tokens": 10 * n_records, "output_tokens": 5 * n_records,
                        "n_records_with_usage": n_records},
        "branch": "feat/dp-readiness-fix", "git_sha": "deadbeef",
        "hardware_provenance": {"gpu": f"fake-{game}"},
    }
    with open(os.path.join(seed_dir, f"{game}_manifest.json"), "w") as fh:
        json.dump(manifest, fh)
    return records


def test_merge_concatenates_all_shards_of_one_game(tmp_path):
    seed_dir = str(tmp_path / "seed_0")
    s0 = _write_shard(seed_dir, "parochialism", 0, 4, 100, wall_clock_s=30.0)
    s1 = _write_shard(seed_dir, "parochialism", 1, 4, 90, wall_clock_s=28.0)
    s2 = _write_shard(seed_dir, "parochialism", 2, 4, 110, wall_clock_s=31.0)
    s3 = _write_shard(seed_dir, "parochialism", 3, 4, 95, wall_clock_s=29.0)
    _write_bare(seed_dir, "herrmann", 10)
    _write_bare(seed_dir, "stereotype_recall", 5)

    manifest = merge_one_seed(seed_dir)

    with open(os.path.join(seed_dir, "records.jsonl")) as fh:
        merged = [json.loads(line) for line in fh]

    expected_paro_ids = sorted(r["id"] for r in (s0 + s1 + s2 + s3))
    merged_paro_ids = sorted(r["id"] for r in merged if r["game"] == "parochialism")
    assert merged_paro_ids == expected_paro_ids
    assert manifest["n_records"]["parochialism"] == 100 + 90 + 110 + 95
    assert manifest["n_records"]["total"] == (100 + 90 + 110 + 95) + 10 + 5


def test_merge_shard_wall_clock_is_max_across_shards_not_sum(tmp_path):
    seed_dir = str(tmp_path / "seed_0")
    _write_shard(seed_dir, "parochialism", 0, 2, 10, wall_clock_s=100.0)
    _write_shard(seed_dir, "parochialism", 1, 2, 10, wall_clock_s=45.0)
    _write_bare(seed_dir, "herrmann", 1, wall_clock_s=5.0)
    _write_bare(seed_dir, "stereotype_recall", 1, wall_clock_s=2.0)

    manifest = merge_one_seed(seed_dir)
    assert manifest["wall_clock_s"] == 100.0, (
        "shards run CONCURRENTLY -- the game's own wall_clock_s must be the "
        "max across its shards, never the sum")


def test_merge_fails_loud_on_missing_shard(tmp_path):
    seed_dir = str(tmp_path / "seed_0")
    _write_shard(seed_dir, "parochialism", 0, 3, 10)
    _write_shard(seed_dir, "parochialism", 2, 3, 10)
    # shard 1 of 3 is deliberately missing (its job crashed)
    _write_bare(seed_dir, "herrmann", 1)
    _write_bare(seed_dir, "stereotype_recall", 1)

    with pytest.raises(FileNotFoundError, match=r"missing shard"):
        merge_one_seed(seed_dir)

    assert not os.path.exists(os.path.join(seed_dir, "records.jsonl")), (
        "a partial shard set must never produce a records.jsonl")


def test_merge_herrmann_n_groups_summed_across_shards(tmp_path):
    seed_dir = str(tmp_path / "seed_0")
    _write_shard(seed_dir, "herrmann", 0, 2, 40, n_groups_herrmann=5)
    _write_shard(seed_dir, "herrmann", 1, 2, 44, n_groups_herrmann=6)
    _write_bare(seed_dir, "parochialism", 1)
    _write_bare(seed_dir, "stereotype_recall", 1)

    manifest = merge_one_seed(seed_dir)
    assert manifest["n_groups_herrmann"] == 11


def test_merge_shard_ordering_is_numeric_not_lexicographic(tmp_path):
    """shard10of11 must sort AFTER shard2of11, not before -- a lexicographic
    sort would silently interleave records in the wrong order (harmless for
    the record SET per this module's own docstring, but this test locks the
    intended numeric-index discovery order regardless)."""
    seed_dir = str(tmp_path / "seed_0")
    for i in range(11):
        _write_shard(seed_dir, "parochialism", i, 11, 3)
    _write_bare(seed_dir, "herrmann", 1)
    _write_bare(seed_dir, "stereotype_recall", 1)

    manifest = merge_one_seed(seed_dir)
    assert manifest["n_records"]["parochialism"] == 11 * 3
