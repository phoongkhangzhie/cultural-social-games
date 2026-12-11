"""
2026-07-18 game-split scope addition: `runner.merge` reassembles the
combined `records.jsonl`/`run_manifest.json` from 3 concurrent single-game
jobs' `<game>_records.jsonl`/`<game>_manifest.json` outputs. Pure file-merge
logic -- hermetic synthetic fixtures, no GPU/cluster needed.

CRITICAL invariant this suite proves: the merged records SET (not order) must
equal the union of every per-game file's records, and the merged manifest's
row counts must be additive across games.
"""
from __future__ import annotations

import json
import os

import pytest

from runner.merge import merge_one_seed, merge_all_seeds, ALL_GAMES


def _write_game(seed_dir, game, n_records, *, wall_clock_s=1.0, seed=0,
                model_id="fake-model", extra_manifest=None):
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
        "branch": "feat/dp-sweep-knob", "git_sha": "deadbeef",
        "hardware_provenance": {"gpu": f"fake-{game}"},
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    with open(os.path.join(seed_dir, f"{game}_manifest.json"), "w") as fh:
        json.dump(manifest, fh)
    return records


def test_merge_one_seed_concatenates_all_three_games_record_sets(tmp_path):
    seed_dir = str(tmp_path / "seed_0")
    h = _write_game(seed_dir, "herrmann", 2, wall_clock_s=5.0)
    p = _write_game(seed_dir, "parochialism", 3, wall_clock_s=8.0)
    s = _write_game(seed_dir, "stereotype_recall", 1, wall_clock_s=2.0)

    manifest = merge_one_seed(seed_dir)

    with open(os.path.join(seed_dir, "records.jsonl")) as fh:
        merged = [json.loads(line) for line in fh]

    merged_ids = sorted(r["id"] for r in merged)
    expected_ids = sorted(r["id"] for r in (h + p + s))
    assert merged_ids == expected_ids, "merged record SET must equal the union of per-game files"
    assert manifest["n_records"]["total"] == 6
    assert manifest["n_records"] == {"herrmann": 2, "parochialism": 3, "stereotype_recall": 1, "total": 6}


def test_merge_one_seed_wall_clock_max_across_games(tmp_path):
    seed_dir = str(tmp_path / "seed_0")
    _write_game(seed_dir, "herrmann", 1, wall_clock_s=5.0)
    _write_game(seed_dir, "parochialism", 1, wall_clock_s=20.0)
    _write_game(seed_dir, "stereotype_recall", 1, wall_clock_s=2.0)

    manifest = merge_one_seed(seed_dir)
    assert manifest["wall_clock_s"] == 20.0, (
        "the 3 games ran CONCURRENTLY -- merged wall_clock_s must be the max, "
        "never the sum (which would misrepresent the actual wall-clock saved)")


def test_merge_one_seed_fails_loud_on_missing_game_file(tmp_path):
    seed_dir = str(tmp_path / "seed_0")
    _write_game(seed_dir, "herrmann", 1)
    _write_game(seed_dir, "parochialism", 1)
    # stereotype_recall deliberately missing (job not done / crashed)

    with pytest.raises(FileNotFoundError):
        merge_one_seed(seed_dir)

    assert not os.path.exists(os.path.join(seed_dir, "records.jsonl")), (
        "a failed merge (missing game) must never write a partial records.jsonl")


def test_merge_one_seed_hardware_provenance_kept_per_game(tmp_path):
    seed_dir = str(tmp_path / "seed_0")
    _write_game(seed_dir, "herrmann", 1)
    _write_game(seed_dir, "parochialism", 1)
    _write_game(seed_dir, "stereotype_recall", 1)

    manifest = merge_one_seed(seed_dir)
    assert manifest["hardware_provenance_by_game"]["herrmann"] == {"gpu": "fake-herrmann"}
    assert manifest["hardware_provenance_by_game"]["parochialism"] == {"gpu": "fake-parochialism"}


def test_merge_all_seeds_writes_model_level_rollup(tmp_path):
    out_dir = str(tmp_path / "qwen-fake")
    for seed in (0, 1):
        seed_dir = os.path.join(out_dir, f"seed_{seed}")
        _write_game(seed_dir, "herrmann", 2, seed=seed)
        _write_game(seed_dir, "parochialism", 2, seed=seed)
        _write_game(seed_dir, "stereotype_recall", 2, seed=seed)

    rollup = merge_all_seeds(out_dir, [0, 1])

    assert rollup["total_records_all_seeds"] == 12
    assert len(rollup["per_seed"]) == 2
    assert os.path.exists(os.path.join(out_dir, "run_manifest.json"))
    for seed in (0, 1):
        assert os.path.exists(os.path.join(out_dir, f"seed_{seed}", "records.jsonl"))


def test_merge_one_seed_subset_games(tmp_path):
    """A caller merging fewer than 3 games (e.g. re-merging after fixing one
    game's job) must only require the requested subset's files."""
    seed_dir = str(tmp_path / "seed_0")
    _write_game(seed_dir, "herrmann", 2)
    _write_game(seed_dir, "parochialism", 3)
    manifest = merge_one_seed(seed_dir, games=("herrmann", "parochialism"))
    assert manifest["n_records"]["total"] == 5
    assert "stereotype_recall" not in manifest["n_records"]
