"""`run_one_seed(..., games=...)` -- running a subset of the three games.

Whatever subset runs, the output shape is the same one every scorer reads: a
combined `records.jsonl` holding exactly the games that ran, plus a
`run_manifest.json` naming them, so a subset run is never mistaken for a full
one. The full-set path is covered by `test_run_one_seed_atomic_write.py`.

Hermetic: fake `run_herrmann_full`/`run_cooperation_full`, so no model or
server is needed.
"""
from __future__ import annotations

import json
import os

import runner.run as RF


def _fake_herrmann(client, model_name, *, wvs, evs, seed, out_dir, n_per_pool=None,
                   include_label=True, personas_frozen=None):
    return {"records": [{"id": "h0"}, {"id": "h1"}],
            "n_groups": 1, "elapsed_s": 1.5, "n_conversations": 1}


def _fake_cooperation(client, game, model_name, *, wvs, evs, seed, n_per_nation, out_dir,
                      include_label=True, personas_frozen=None):
    return [{"id": f"{game}0"}], [], 2.5


def _run(tmp_path, monkeypatch, games):
    monkeypatch.setattr(RF, "run_herrmann_full", _fake_herrmann)
    monkeypatch.setattr(RF, "run_cooperation_full", _fake_cooperation)
    out_dir = str(tmp_path / "seed_0")
    summary = RF.run_one_seed(
        client=None, model_name="fake-model", wvs="wvs.dta", evs="evs.dta", seed=0,
        n_per_nation_paro=1, n_per_nation_stereo=1, n_per_pool=1, out_dir=out_dir,
        games=games)
    return out_dir, summary


def _records(out_dir):
    with open(os.path.join(out_dir, "records.jsonl")) as fh:
        return [json.loads(line) for line in fh]


def test_one_game_writes_records_jsonl_holding_only_that_game(tmp_path, monkeypatch):
    out_dir, summary = _run(tmp_path, monkeypatch, ("herrmann",))

    assert [r["game"] for r in _records(out_dir)] == ["herrmann", "herrmann"]
    assert summary["games"] == ["herrmann"]
    assert summary["n_records"] == {"herrmann": 2, "total": 2}


def test_the_manifest_names_the_games_that_ran(tmp_path, monkeypatch):
    out_dir, _ = _run(tmp_path, monkeypatch, ("parochialism",))

    with open(os.path.join(out_dir, "run_manifest.json")) as fh:
        manifest = json.load(fh)
    assert manifest["games"] == ["parochialism"]
    assert manifest["n_records"] == {"parochialism": 1, "total": 1}
    assert manifest["model_id"] == "fake-model"


def test_two_of_three_games_records_only_those_two(tmp_path, monkeypatch):
    out_dir, summary = _run(tmp_path, monkeypatch, ("herrmann", "parochialism"))

    assert [r["game"] for r in _records(out_dir)] == [
        "herrmann", "herrmann", "parochialism"]
    assert "stereotype_recall" not in summary["n_records"]
    assert summary["n_records"]["total"] == 3


def test_records_are_written_in_canonical_game_order(tmp_path, monkeypatch):
    """The games' own argument order must not change the record order --
    `ALL_GAMES` fixes it, so the same subset always produces the same file."""
    out_dir, _ = _run(tmp_path, monkeypatch,
                      ("stereotype_recall", "herrmann", "parochialism"))

    assert [r["game"] for r in _records(out_dir)] == [
        "herrmann", "herrmann", "parochialism", "stereotype_recall"]


def test_all_three_games_match_the_default_full_run(tmp_path, monkeypatch):
    out_dir, summary = _run(tmp_path, monkeypatch,
                            ("stereotype_recall", "herrmann", "parochialism"))

    assert summary["n_records"]["total"] == 4
    assert summary["n_groups_herrmann"] == 1
