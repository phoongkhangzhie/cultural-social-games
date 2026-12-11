"""
2026-07-17 disk-full incident fix: `run_one_seed`'s final combine-write of
`records.jsonl` must be write-then-rename (a temp file, fsync'd, then
`os.replace()`'d into place) -- never write DIRECTLY to the final path.

Root cause of the incident this guards against: 26/32 seed-0 sweep jobs died
mid-way through the OLD unbuffered `with open(raw_path, "w") as fh: for r in
all_records: fh.write(...)` loop when the AFS home volume backing the output
dir filled to 100% -- leaving a TRUNCATED `records.jsonl` at the real path,
indistinguishable from a genuinely-complete-but-short run, with no error
surfaced anywhere (the SLURM log was on the same full volume, so even the
traceback write silently failed). Write-then-rename means a failed write
leaves NO file at the final path (only an obviously-not-the-real-thing
`.tmp`), and the exception still propagates so it can be surfaced.

Hermetic: monkeypatches `run_herrmann_full`/`run_cooperation_full` (this
module's own two callers) with tiny in-memory fakes -- no GPU/model/vLLM
server needed.
"""
from __future__ import annotations

import json
import os

import pytest

import runner.run as RF


def _fake_herrmann(client, model_name, *, wvs, evs, seed, out_dir, n_per_pool=None,
                    include_label=True, shard_index=None, shard_count=None, personas_frozen=None):
    return {"records": [{"id": "h0", "game_marker": "orig"}],
            "n_groups": 1, "elapsed_s": 0.0, "n_conversations": 1}


def _fake_cooperation(client, game, model_name, *, wvs, evs, seed, n_per_nation, out_dir,
                       include_label=True, shard_index=None, shard_count=None, personas_frozen=None):
    return [{"id": f"{game}0"}], [], 0.0


def test_records_jsonl_written_correctly_on_success(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "run_herrmann_full", _fake_herrmann)
    monkeypatch.setattr(RF, "run_cooperation_full", _fake_cooperation)

    out_dir = str(tmp_path / "seed_0")
    summary = RF.run_one_seed(
        client=None, model_name="fake-model", wvs="wvs.dta", evs="evs.dta", seed=0,
        n_per_nation_paro=1, n_per_nation_stereo=1, n_per_pool=1, out_dir=out_dir)

    raw_path = os.path.join(out_dir, "records.jsonl")
    assert os.path.exists(raw_path)
    assert not os.path.exists(raw_path + ".tmp"), "no leftover .tmp file after a clean write"

    with open(raw_path) as fh:
        records = [json.loads(line) for line in fh]
    games = sorted(r["game"] for r in records)
    assert games == ["herrmann", "parochialism", "stereotype_recall"]
    assert summary["n_records"]["total"] == 3


def test_no_truncated_records_jsonl_survives_a_write_failure(tmp_path, monkeypatch):
    """The exact incident this guards against: an OSError partway through the
    combine-write (ENOSPC in production) must NOT leave a partial file at the
    real `records.jsonl` path -- and it must still propagate (never be
    swallowed)."""
    monkeypatch.setattr(RF, "run_herrmann_full", _fake_herrmann)
    monkeypatch.setattr(RF, "run_cooperation_full", _fake_cooperation)

    real_fsync = os.fsync

    def _boom_fsync(fd):
        raise OSError(28, "No space left on device")  # ENOSPC, simulated

    monkeypatch.setattr(os, "fsync", _boom_fsync)

    out_dir = str(tmp_path / "seed_0")
    with pytest.raises(OSError):
        RF.run_one_seed(
            client=None, model_name="fake-model", wvs="wvs.dta", evs="evs.dta", seed=0,
            n_per_nation_paro=1, n_per_nation_stereo=1, n_per_pool=1, out_dir=out_dir)

    raw_path = os.path.join(out_dir, "records.jsonl")
    assert not os.path.exists(raw_path), (
        "a failed write must never leave a truncated records.jsonl at the real path "
        "-- this is exactly the 2026-07-17 incident's silent-partial-file failure mode")
