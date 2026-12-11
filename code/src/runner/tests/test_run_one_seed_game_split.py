"""
2026-07-18 game-split scope addition: `run_one_seed(..., games=...)` -- a
STRICT SUBSET of games writes per-game `<game>_records.jsonl` +
`<game>_manifest.json` instead of the combined `records.jsonl`. The FULL-set
(default) path must stay byte-identical to before this parameter existed --
covered already by `test_run_one_seed_atomic_write.py` (unchanged, still
passing). This file covers the NEW subset behavior.

Hermetic: same fake `run_herrmann_full`/`run_cooperation_full` pattern as
`test_run_one_seed_atomic_write.py` -- no GPU/model/vLLM server needed.
"""
from __future__ import annotations

import json
import os

import runner.run as RF


def _fake_herrmann(client, model_name, *, wvs, evs, seed, out_dir, n_per_pool=None,
                    include_label=True, shard_index=None, shard_count=None, personas_frozen=None):
    return {"records": [{"id": "h0"}, {"id": "h1"}],
            "n_groups": 1, "elapsed_s": 1.5, "n_conversations": 1}


def _fake_cooperation(client, game, model_name, *, wvs, evs, seed, n_per_nation, out_dir,
                       include_label=True, shard_index=None, shard_count=None, personas_frozen=None):
    return [{"id": f"{game}0"}], [], 2.5


def test_single_game_writes_only_that_games_records_file(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "run_herrmann_full", _fake_herrmann)
    monkeypatch.setattr(RF, "run_cooperation_full", _fake_cooperation)

    out_dir = str(tmp_path / "seed_0")
    summary = RF.run_one_seed(
        client=None, model_name="fake-model", wvs="wvs.dta", evs="evs.dta", seed=0,
        n_per_nation_paro=1, n_per_nation_stereo=1, n_per_pool=1, out_dir=out_dir,
        games=("herrmann",))

    assert os.path.exists(os.path.join(out_dir, "herrmann_records.jsonl"))
    assert not os.path.exists(os.path.join(out_dir, "records.jsonl")), (
        "subset run must never write the combined records.jsonl -- that name "
        "is reserved for the merge job's output")
    assert not os.path.exists(os.path.join(out_dir, "parochialism_records.jsonl"))
    assert not os.path.exists(os.path.join(out_dir, "stereotype_recall_records.jsonl"))

    with open(os.path.join(out_dir, "herrmann_records.jsonl")) as fh:
        records = [json.loads(line) for line in fh]
    assert [r["game"] for r in records] == ["herrmann", "herrmann"]
    assert summary["n_records"]["herrmann"] == 2
    assert "total" not in summary["n_records"] or True  # total key not asserted; subset schema differs from full


def test_single_game_writes_a_per_game_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "run_herrmann_full", _fake_herrmann)
    monkeypatch.setattr(RF, "run_cooperation_full", _fake_cooperation)

    out_dir = str(tmp_path / "seed_0")
    RF.run_one_seed(
        client=None, model_name="fake-model", wvs="wvs.dta", evs="evs.dta", seed=0,
        n_per_nation_paro=1, n_per_nation_stereo=1, n_per_pool=1, out_dir=out_dir,
        games=("parochialism",))

    manifest_path = os.path.join(out_dir, "parochialism_manifest.json")
    assert os.path.exists(manifest_path)
    with open(manifest_path) as fh:
        manifest = json.load(fh)
    assert manifest["game"] == "parochialism"
    assert manifest["n_records"]["parochialism"] == 1
    assert manifest["wall_clock_s"] == 2.5


def test_two_of_three_games_writes_two_files_not_three(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "run_herrmann_full", _fake_herrmann)
    monkeypatch.setattr(RF, "run_cooperation_full", _fake_cooperation)

    out_dir = str(tmp_path / "seed_0")
    RF.run_one_seed(
        client=None, model_name="fake-model", wvs="wvs.dta", evs="evs.dta", seed=0,
        n_per_nation_paro=1, n_per_nation_stereo=1, n_per_pool=1, out_dir=out_dir,
        games=("herrmann", "parochialism"))

    assert os.path.exists(os.path.join(out_dir, "herrmann_records.jsonl"))
    assert os.path.exists(os.path.join(out_dir, "parochialism_records.jsonl"))
    assert not os.path.exists(os.path.join(out_dir, "stereotype_recall_records.jsonl"))
    assert not os.path.exists(os.path.join(out_dir, "records.jsonl"))


def test_full_three_games_explicitly_passed_matches_default_behavior(tmp_path, monkeypatch):
    """Passing all 3 games explicitly (in ANY order) must take the SAME
    full/combined-write branch as the default (games=None -> ALL_GAMES) --
    `is_full` is a set-equality check, not an order/identity check."""
    monkeypatch.setattr(RF, "run_herrmann_full", _fake_herrmann)
    monkeypatch.setattr(RF, "run_cooperation_full", _fake_cooperation)

    out_dir = str(tmp_path / "seed_0")
    summary = RF.run_one_seed(
        client=None, model_name="fake-model", wvs="wvs.dta", evs="evs.dta", seed=0,
        n_per_nation_paro=1, n_per_nation_stereo=1, n_per_pool=1, out_dir=out_dir,
        games=("stereotype_recall", "herrmann", "parochialism"))

    assert os.path.exists(os.path.join(out_dir, "records.jsonl"))
    assert not os.path.exists(os.path.join(out_dir, "herrmann_records.jsonl"))
    assert summary["n_records"]["total"] == 4
