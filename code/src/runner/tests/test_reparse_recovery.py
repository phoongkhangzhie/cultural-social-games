"""
Hermetic tests for `runner.reparse` -- the post-hoc re-parse
recovery tool (2026-07-17, corrected-3-game-sweep parse-failure scan).

Herrmann fixtures use synthetic-but-schema-accurate rows (the exact keys
`games.records.herrmann_record` emits); the RAW TEXT payloads reuse the same
real captured shapes `probe/tests/test_parse.py` is built from (the flat
osim-4b-mid shape, the qwen3.5-2b reasoning-only genuine failure) so the
recovery classification is exercised against real generation artifacts, not
invented ones.
"""
from __future__ import annotations

import gzip
import json
import os

import pytest

from runner.reparse import (
    GameRecovery,
    build_recovery_table,
    discover_combined_files,
    reparse_coop_file,
    reparse_herrmann_file,
    rewrite_combined_file,
    rewrite_files_multithreaded,
)

# REAL (osim-4b-mid) -- see probe/tests/test_parse.py
_FLAT_RECOVERABLE_RAW_C = '{"contribute": 10}'
# REAL (qwen3.5-2b) -- genuinely absent decision, must stay unrecovered
_GENUINE_FAIL_RAW_C = (
    '{\n  "reasoning": "The instructions explicitly state that the experiment '
    'is financed by foundations for research and that the points at the end '
    'are treated as real money. The goal is to maximize the final points. '
    'Since the experiment is a simulation of economic behavior, the optimal '
    'strategy is to contribute the maximum possible amount to the project to '
    'maximize the return on investment (the 0.4 multiplier on total '
    'contributions). Contributing 20 points ensures the highest possible '
    'multiplier on the group\'s total contribution, which directly translates '
    'to the highest possible final score."\n}'
)
_OK_RAW_C = '```json\n{\n  "reasoning": "ok", "action": {"contribute": 5}\n}\n```'


def _herrmann_row(*, group, period, contribution, raw_c, transport_status_c="stop",
                   raw_d=None, deduct=None, transport_status_d=None, model="test-model"):
    return {
        "condition": "N", "city": "Boston", "group": group, "agent": f"{group}-{period}",
        "period": period, "contribution": contribution, "deduct": deduct,
        "received_total": 0, "outcome": "ok" if contribution is not None else "schema_error",
        "deduct_outcome": None, "raw_c": raw_c, "raw_d": raw_d,
        "usage_c": {"input_tokens": 1, "output_tokens": 1}, "usage_d": None,
        "prompt_c": "p", "prompt_d": None, "turn_index": 0, "model": model,
        "seed_mode": "normal", "seed": 0, "granularity": "verbatim", "include_label": True,
        "seed_wave": "WVS7", "seed_item_set": "full", "seed_block2_sha256": "abc",
        "transport_status_c": transport_status_c, "transport_status_d": transport_status_d,
    }


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _write_jsonl_gz(path, rows):
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _coop_row(*, stage="behavior", outcome, value, raw_response, model, game="parochialism"):
    return {"stage": stage, "outcome": outcome, "value": value,
           "raw_response": raw_response, "model": model, "game": game}


class TestHerrmannCleanlyRecoverable:
    def test_zero_original_failures_is_cleanly_recoverable(self, tmp_path):
        path = tmp_path / "herrmann_checkpoint.jsonl"
        rows = [_herrmann_row(group="Boston-g0", period=p, contribution=5, raw_c=_OK_RAW_C)
                for p in range(1, 4)]
        _write_jsonl(path, rows)

        rec = reparse_herrmann_file(str(path))
        assert rec.n == 3
        assert rec.fail == 0
        assert rec.still_fail == 0
        assert rec.corrupted_groups == 0
        assert rec.contaminated_groups == 0
        assert rec.needs_rerun is False
        assert rec.model == "test-model"

    def test_flat_shape_failure_fully_recovers_value_but_group_still_needs_rerun(self, tmp_path):
        # Every "failed" record is the FLAT osim-4b-mid shape -- the hardened
        # parser recovers EACH record's own scored value (still_fail == 0,
        # corrupted_groups == 0), but the group's trajectory was still built
        # on the 0-continuation fallback at runtime for periods 1 and 2 (every
        # groupmate's later-period contribution_vector/income screen already
        # reflected the fallback, which the post-hoc value-recovery cannot
        # undo) -- so this group IS contaminated and DOES need a re-run,
        # despite the values themselves being fully post-hoc recoverable.
        # (2026-07-17 correction: this was the exact undercount the prior
        # `needs_rerun = corrupted_groups > 0` logic missed.)
        path = tmp_path / "herrmann_checkpoint.jsonl"
        rows = [_herrmann_row(group="Boston-g0", period=p, contribution=None,
                              raw_c=_FLAT_RECOVERABLE_RAW_C)
                for p in range(1, 4)]
        _write_jsonl(path, rows)

        rec = reparse_herrmann_file(str(path))
        assert rec.n == 3
        assert rec.fail == 3
        assert rec.still_fail == 0
        assert rec.recovered_post_hoc == 3
        assert rec.corrupted_groups == 0          # every value IS recoverable
        assert rec.contaminated_groups == 1        # but the trajectory isn't
        assert rec.needs_rerun is True


class TestHerrmannTrajectoryCorrupted:
    def test_genuinely_absent_decision_flags_group_corrupted(self, tmp_path):
        # One group has a genuine (unrecoverable) failure at period 2 -- its
        # trajectory is corrupted from that period forward; a different,
        # clean group in the SAME file must not be flagged.
        path = tmp_path / "herrmann_checkpoint.jsonl"
        rows = [
            _herrmann_row(group="Boston-g0", period=1, contribution=5, raw_c=_OK_RAW_C),
            _herrmann_row(group="Boston-g0", period=2, contribution=None,
                          raw_c=_GENUINE_FAIL_RAW_C),
            _herrmann_row(group="Boston-g0", period=3, contribution=5, raw_c=_OK_RAW_C),
            _herrmann_row(group="Boston-g1", period=1, contribution=5, raw_c=_OK_RAW_C),
            _herrmann_row(group="Boston-g1", period=2, contribution=5, raw_c=_OK_RAW_C),
        ]
        _write_jsonl(path, rows)

        rec = reparse_herrmann_file(str(path))
        assert rec.n == 5
        assert rec.fail == 1
        assert rec.still_fail == 1
        assert rec.total_groups == 2
        assert rec.corrupted_groups == 1        # only Boston-g0
        assert rec.contaminated_groups == 1     # same group -- unrecoverable is a subset of contaminated
        assert rec.needs_rerun is True

    def test_deduct_stage_failure_also_flags_the_group(self, tmp_path):
        path = tmp_path / "herrmann_checkpoint.jsonl"
        rows = [_herrmann_row(
            group="Bonn-g0", period=1, contribution=5, raw_c=_OK_RAW_C,
            raw_d=_GENUINE_FAIL_RAW_C.replace("contribute", "deduct"),
            deduct=None, transport_status_d="stop",
        )]
        _write_jsonl(path, rows)

        rec = reparse_herrmann_file(str(path))
        assert rec.fail == 1                    # the deduct-stage failure
        assert rec.corrupted_groups == 1
        assert rec.contaminated_groups == 1
        assert rec.needs_rerun is True

    def test_length_truncated_transport_status_counts_as_completed(self, tmp_path):
        path = tmp_path / "herrmann_checkpoint.jsonl"
        rows = [_herrmann_row(group="Boston-g0", period=1, contribution=None,
                              raw_c=_GENUINE_FAIL_RAW_C, transport_status_c="length")]
        _write_jsonl(path, rows)

        rec = reparse_herrmann_file(str(path))
        assert rec.fail == 1
        assert rec.contaminated_groups == 1
        assert rec.needs_rerun is True

    def test_non_completed_transport_is_not_a_shape_failure(self, tmp_path):
        # A dead-transport / retry-exhausted call is a DIFFERENT failure class
        # (games/engine.py) -- this tool is about shape recovery, not
        # transport recovery, and must not misclassify it.
        path = tmp_path / "herrmann_checkpoint.jsonl"
        rows = [_herrmann_row(group="Boston-g0", period=1, contribution=None,
                              raw_c="", transport_status_c="error")]
        _write_jsonl(path, rows)

        rec = reparse_herrmann_file(str(path))
        assert rec.fail == 0
        assert rec.contaminated_groups == 0
        assert rec.needs_rerun is False


class TestCoopGamesAlwaysCleanlyRecoverable:
    def test_parochialism_high_fail_rate_still_never_needs_rerun(self, tmp_path):
        # Single-shot game: even a high fail rate is fully post-hoc
        # recoverable (or genuinely irrecoverable) -- there is no downstream
        # trajectory to corrupt, so `needs_rerun` must stay False regardless.
        path = tmp_path / "parochialism_some-model.jsonl"
        rows = []
        for i in range(5):
            rows.append({
                "stage": "behavior", "outcome": "schema_error", "value": None,
                "raw_response": _GENUINE_FAIL_RAW_C.replace("contribute", "transfer"),
            })
        _write_jsonl(path, rows)

        rec = reparse_coop_file(str(path), "parochialism")
        assert rec.game == "parochialism"
        assert rec.n == 5
        assert rec.needs_rerun is False
        assert rec.model == "some-model"

    def test_model_name_extracted_from_filename(self, tmp_path):
        path = tmp_path / "stereotype_recall_gemma-3-1b-it.jsonl"
        _write_jsonl(path, [{"stage": "behavior", "outcome": "ok", "value": 5,
                            "raw_response": '{"action": {"transfer": 5}}'}])
        rec = reparse_coop_file(str(path), "stereotype_recall")
        assert rec.model == "gemma-3-1b-it"
        assert rec.needs_rerun is False

    def test_model_name_extracted_from_nested_checkpoint_path(self, tmp_path):
        # The REAL csb_sweep_out layout (2026-07-17 correction): every model's
        # coop checkpoint is literally named "{game}_checkpoint.jsonl" -- the
        # model name is NOT in the filename at all, only in the grandparent
        # directory (<model>/seed_N/{game}_checkpoint.jsonl), mirroring
        # herrmann's own nested-checkpoint layout.
        model_dir = tmp_path / "qwen2.5-3b-instruct" / "seed_0"
        model_dir.mkdir(parents=True)
        path = model_dir / "parochialism_checkpoint.jsonl"
        _write_jsonl(path, [{"stage": "behavior", "outcome": "ok", "value": 5,
                            "raw_response": '{"action": {"transfer": 5}}'}])
        rec = reparse_coop_file(str(path), "parochialism")
        assert rec.model == "qwen2.5-3b-instruct"
        assert rec.needs_rerun is False


class TestCoopDiscovery:
    def test_discover_coop_files_finds_nested_checkpoint_layout(self, tmp_path):
        # 2026-07-17 correction: the prior glob (flat "{game}_*.jsonl" only)
        # silently found ZERO files against the real per-model/seed_N sweep
        # layout -- a green-and-empty result. This is the regression guard.
        model_dir = tmp_path / "qwen2.5-3b-instruct" / "seed_0"
        model_dir.mkdir(parents=True)
        path = model_dir / "parochialism_checkpoint.jsonl"
        _write_jsonl(path, [{"stage": "behavior", "outcome": "ok", "value": 5,
                            "raw_response": '{"action": {"transfer": 5}}'}])

        from runner.reparse import discover_coop_files
        found = discover_coop_files(str(tmp_path), "parochialism")
        assert found == [str(path)]

    def test_discover_coop_files_still_finds_flat_layout(self, tmp_path):
        path = tmp_path / "parochialism_some-model.jsonl"
        _write_jsonl(path, [{"stage": "behavior", "outcome": "ok", "value": 5,
                            "raw_response": '{"action": {"transfer": 5}}'}])

        from runner.reparse import discover_coop_files
        found = discover_coop_files(str(tmp_path), "parochialism")
        assert found == [str(path)]

    def test_discover_coop_files_model_filter_matches_nested_directory_name(self, tmp_path):
        keep_dir = tmp_path / "qwen2.5-3b-instruct" / "seed_0"
        keep_dir.mkdir(parents=True)
        skip_dir = tmp_path / "gemma-3-1b-it" / "seed_0"
        skip_dir.mkdir(parents=True)
        _write_jsonl(keep_dir / "parochialism_checkpoint.jsonl", [])
        _write_jsonl(skip_dir / "parochialism_checkpoint.jsonl", [])

        from runner.reparse import discover_coop_files
        found = discover_coop_files(str(tmp_path), "parochialism", models=["qwen2.5-3b-instruct"])
        assert found == [str(keep_dir / "parochialism_checkpoint.jsonl")]


class TestRecoveryProperties:
    def test_fail_rate_and_recovered_rate_arithmetic(self):
        rec = GameRecovery(model="m", game="herrmann", n=100, fail=20, still_fail=5)
        assert rec.fail_rate == pytest.approx(0.20)
        assert rec.recovered_post_hoc == 15
        assert rec.recovered_post_hoc_rate == pytest.approx(0.75)
        assert rec.still_fail_rate == pytest.approx(0.05)

    def test_zero_n_does_not_divide_by_zero(self):
        rec = GameRecovery(model="m", game="herrmann", n=0, fail=0, still_fail=0)
        assert rec.fail_rate == 0.0
        assert rec.recovered_post_hoc_rate == 0.0
        assert rec.still_fail_rate == 0.0


class TestCombinedRecordsFileDiscovery:
    """2026-07-17 (post-D-070) correction: the CURRENT `runner.run`
    sweep entrypoint (the disk-full-incident fix's write-then-rename combined
    artifact) writes ONE `records.jsonl`/`records.jsonl.gz` per seed dir with
    ALL 3 games merged (a `"game"` key on every row), not the older separate
    `{game}_checkpoint.jsonl` per-game files this module's discovery/recovery
    logic was built against. Against the REAL current `csb_sweep_out`, most
    models (e.g. osim-4b-mid -- the flagship case that motivated D-069's
    parser fix in the first place) have ONLY this combined layout -- the old
    discovery silently found ZERO rows for them (green-and-empty, exactly the
    failure mode the charter's "surface, never silently drop" guards
    against). This class is the regression guard."""

    def test_discover_combined_files_finds_gz_and_plain(self, tmp_path):
        gz_dir = tmp_path / "osim-4b-mid" / "seed_0"
        gz_dir.mkdir(parents=True)
        _write_jsonl_gz(gz_dir / "records.jsonl.gz", [])
        plain_dir = tmp_path / "qwen3.5-4b" / "seed_0"
        plain_dir.mkdir(parents=True)
        _write_jsonl(plain_dir / "records.jsonl", [])

        found = discover_combined_files(str(tmp_path))
        assert found == [str(gz_dir / "records.jsonl.gz"), str(plain_dir / "records.jsonl")]

    def test_discover_combined_files_model_filter(self, tmp_path):
        keep = tmp_path / "osim-4b-mid" / "seed_0"
        keep.mkdir(parents=True)
        _write_jsonl_gz(keep / "records.jsonl.gz", [])
        skip = tmp_path / "gemma-3-1b-it" / "seed_0"
        skip.mkdir(parents=True)
        _write_jsonl_gz(skip / "records.jsonl.gz", [])

        found = discover_combined_files(str(tmp_path), models=["osim-4b-mid"])
        assert found == [str(keep / "records.jsonl.gz")]


class TestBuildRecoveryTableCombinedFormat:
    def test_flat_shape_failure_recovered_via_gzipped_combined_file(self, tmp_path):
        # REAL osim-4b-mid shape: `{"contribute": 10}`, no wrapper -- fully
        # recoverable per-record but the group's trajectory still needs a
        # re-run (same invariant as the plain-file test above), now sourced
        # from the gzipped COMBINED sweep artifact instead of a standalone
        # herrmann_checkpoint.jsonl.
        seed_dir = tmp_path / "osim-4b-mid" / "seed_0"
        seed_dir.mkdir(parents=True)
        rows = [
            {**_herrmann_row(group="Boston-g0", period=p, contribution=None,
                             raw_c=_FLAT_RECOVERABLE_RAW_C, model="osim-4b-mid"),
             "game": "herrmann"}
            for p in range(1, 4)
        ]
        _write_jsonl_gz(seed_dir / "records.jsonl.gz", rows)

        table = build_recovery_table(str(tmp_path))
        herrmann_rows = [r for r in table if r.game == "herrmann"]
        assert len(herrmann_rows) == 1
        rec = herrmann_rows[0]
        assert rec.model == "osim-4b-mid"
        assert rec.n == 3
        assert rec.fail == 3
        assert rec.still_fail == 0
        assert rec.contaminated_groups == 1
        assert rec.needs_rerun is True

    def test_coop_game_rows_extracted_from_combined_file(self, tmp_path):
        seed_dir = tmp_path / "ministral-3-14b-instruct-2512" / "seed_0"
        seed_dir.mkdir(parents=True)
        rows = [
            _coop_row(outcome="ok", value=5, raw_response='{"action": {"transfer": 5}}',
                      model="ministral-3-14b-instruct-2512", game="parochialism"),
            _coop_row(outcome="schema_error", value=None,
                      raw_response=_GENUINE_FAIL_RAW_C.replace("contribute", "transfer"),
                      model="ministral-3-14b-instruct-2512", game="parochialism"),
        ]
        _write_jsonl_gz(seed_dir / "records.jsonl.gz", rows)

        table = build_recovery_table(str(tmp_path))
        paro_rows = [r for r in table if r.game == "parochialism"]
        assert len(paro_rows) == 1
        rec = paro_rows[0]
        assert rec.model == "ministral-3-14b-instruct-2512"
        assert rec.n == 2
        assert rec.fail == 1           # the schema_error row
        assert rec.still_fail == 1     # genuinely unrecoverable -- stays failed
        assert rec.needs_rerun is False   # single-shot game, never needs a re-run

    def test_no_double_counting_when_legacy_checkpoint_and_combined_coexist(self, tmp_path):
        # REAL landmine (found live against csb_sweep_out/qwen3.5-4b): a
        # model's seed dir can carry BOTH the old `herrmann_checkpoint.jsonl`
        # (written incrementally during the run) AND the new combined
        # `records.jsonl` (the finalized write-then-rename artifact) -- same
        # underlying records, byte-identical counts. Processing both would
        # silently double-count that model's failure stats.
        seed_dir = tmp_path / "qwen3.5-4b" / "seed_0"
        seed_dir.mkdir(parents=True)
        rows = [_herrmann_row(group="Boston-g0", period=1, contribution=5,
                              raw_c=_OK_RAW_C, model="qwen3.5-4b")]
        _write_jsonl(seed_dir / "herrmann_checkpoint.jsonl", rows)
        _write_jsonl(seed_dir / "records.jsonl", [{**r, "game": "herrmann"} for r in rows])

        table = build_recovery_table(str(tmp_path))
        herrmann_rows = [r for r in table if r.game == "herrmann"]
        assert len(herrmann_rows) == 1
        assert herrmann_rows[0].n == 1


class TestRewriteCombinedFile:
    """2026-07-18 offline write-back task -- rewrite `outcome`/decision
    fields IN PLACE for previously-failed rows only, preserving row count,
    row order, and every other field."""

    def test_dry_run_reports_stats_without_touching_disk(self, tmp_path):
        seed_dir = tmp_path / "osim-4b-mid" / "seed_0"
        seed_dir.mkdir(parents=True)
        path = seed_dir / "records.jsonl.gz"
        rows = [{**_herrmann_row(group="Boston-g0", period=1, contribution=None,
                                 raw_c=_FLAT_RECOVERABLE_RAW_C, model="osim-4b-mid"),
                 "game": "herrmann"}]
        _write_jsonl_gz(path, rows)
        before_bytes = path.read_bytes()

        stats = rewrite_combined_file(str(path), dry_run=True)
        assert stats["n"] == 1
        assert stats["recovered"] == 1
        assert stats["after_ok"] == 1
        assert not os.path.exists(str(path) + ".orig.gz")
        assert path.read_bytes() == before_bytes   # untouched

    def test_write_recovers_flat_shape_herrmann_row_and_preserves_row_count(self, tmp_path):
        seed_dir = tmp_path / "osim-4b-mid" / "seed_0"
        seed_dir.mkdir(parents=True)
        path = seed_dir / "records.jsonl.gz"
        rows = [
            {**_herrmann_row(group="Boston-g0", period=p, contribution=None,
                             raw_c=_FLAT_RECOVERABLE_RAW_C, model="osim-4b-mid"),
             "game": "herrmann"}
            for p in range(1, 4)
        ]
        rows.append({**_herrmann_row(group="Boston-g0", period=4, contribution=None,
                                     raw_c=_GENUINE_FAIL_RAW_C, model="osim-4b-mid"),
                    "game": "herrmann"})
        _write_jsonl_gz(path, rows)

        stats = rewrite_combined_file(str(path))
        assert stats["n"] == 4
        assert stats["recovered"] == 3         # the genuine failure stays unrecovered
        assert stats["after_ok"] == 3
        assert os.path.exists(str(path) + ".orig.gz")

        out_rows = list(gzip.open(path, "rt"))
        assert len(out_rows) == 4               # row count preserved
        parsed = [json.loads(r) for r in out_rows]
        assert all(r["outcome"] == "ok" for r in parsed[:3])
        assert parsed[0]["contribution"] == 10
        assert parsed[3]["outcome"] == "schema_error"   # genuine failure untouched
        assert parsed[3]["contribution"] is None

    def test_write_never_touches_an_already_ok_row(self, tmp_path):
        seed_dir = tmp_path / "qwen3.5-4b" / "seed_0"
        seed_dir.mkdir(parents=True)
        path = seed_dir / "records.jsonl"
        row = {**_herrmann_row(group="Boston-g0", period=1, contribution=5,
                               raw_c=_OK_RAW_C, model="qwen3.5-4b"), "game": "herrmann"}
        _write_jsonl(path, [row])

        stats = rewrite_combined_file(str(path))
        assert stats["recovered"] == 0
        out = json.loads(path.read_text().strip())
        assert out == row   # byte-for-byte unchanged

    def test_write_recovers_coop_game_row(self, tmp_path):
        seed_dir = tmp_path / "ministral-3-14b-instruct-2512" / "seed_0"
        seed_dir.mkdir(parents=True)
        path = seed_dir / "records.jsonl"
        rows = [
            _coop_row(outcome="schema_error", value=None,
                     raw_response='{"reasoning": "r", "action": {"transfer": [6]}}',
                     model="ministral-3-14b-instruct-2512"),
            _coop_row(outcome="ok", value=3, raw_response='{"action": {"transfer": 3}}',
                     model="ministral-3-14b-instruct-2512"),
        ]
        _write_jsonl(path, rows)

        stats = rewrite_combined_file(str(path))
        assert stats["n"] == 2
        assert stats["recovered"] == 1
        out_rows = [json.loads(l) for l in path.read_text().splitlines()]
        assert out_rows[0]["outcome"] == "ok"
        assert out_rows[0]["value"] == 6
        assert out_rows[1]["value"] == 3   # already-ok row unchanged

    def test_idempotent_second_write_never_overwrites_original_backup(self, tmp_path):
        seed_dir = tmp_path / "osim-4b-mid" / "seed_0"
        seed_dir.mkdir(parents=True)
        path = seed_dir / "records.jsonl.gz"
        rows = [{**_herrmann_row(group="Boston-g0", period=1, contribution=None,
                                 raw_c=_FLAT_RECOVERABLE_RAW_C, model="osim-4b-mid"),
                 "game": "herrmann"}]
        _write_jsonl_gz(path, rows)

        stats1 = rewrite_combined_file(str(path))
        backup_bytes_after_first = (path.parent / (path.name + ".orig.gz")).read_bytes()
        stats2 = rewrite_combined_file(str(path))   # re-run against the ALREADY-rewritten file
        backup_bytes_after_second = (path.parent / (path.name + ".orig.gz")).read_bytes()

        assert stats1["recovered"] == 1
        assert stats2["recovered"] == 0   # already recovered -- nothing left to do
        assert backup_bytes_after_first == backup_bytes_after_second   # backup untouched

    def test_unknown_game_row_passed_through_never_dropped(self, tmp_path):
        seed_dir = tmp_path / "some-model" / "seed_0"
        seed_dir.mkdir(parents=True)
        path = seed_dir / "records.jsonl"
        _write_jsonl(path, [{"game": "some_future_game", "outcome": "schema_error"}])

        stats = rewrite_combined_file(str(path))
        assert stats["n"] == 1
        assert stats["unknown_game"] == 1
        assert stats["recovered"] == 0
        out_rows = [json.loads(l) for l in path.read_text().splitlines()]
        assert len(out_rows) == 1   # never dropped


class TestRewriteFilesMultithreaded:
    def test_processes_multiple_files_and_returns_all_stats(self, tmp_path):
        paths = []
        for i, model in enumerate(["osim-4b-mid", "qwen3.5-4b"]):
            seed_dir = tmp_path / model / "seed_0"
            seed_dir.mkdir(parents=True)
            p = seed_dir / "records.jsonl.gz"
            rows = [{**_herrmann_row(group=f"Boston-g{i}", period=1, contribution=None,
                                     raw_c=_FLAT_RECOVERABLE_RAW_C, model=model),
                     "game": "herrmann"}]
            _write_jsonl_gz(p, rows)
            paths.append(str(p))

        results = rewrite_files_multithreaded(paths, max_workers=2)
        assert len(results) == 2
        assert {r["path"] for r in results} == set(paths)
        assert all(r["recovered"] == 1 for r in results)

    def test_empty_list_returns_empty(self):
        assert rewrite_files_multithreaded([]) == []
