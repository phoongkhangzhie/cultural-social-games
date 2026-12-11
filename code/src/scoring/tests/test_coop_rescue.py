from __future__ import annotations

import json
import os

from games.coop_game import DEFAULT_COOP_GAME, STEREOTYPE_COOP_GAME
from games.coop_parse import OK, SCHEMA_ERROR, PARSE_ERROR
from scoring.coop_rescue import cfg_for_game, cfg_for_path, rescue_record, rescue_file


def _rec(stage, outcome, value, raw_response):
    """Minimal decision record shape (subset of build_decision_record's keys --
    rescue_record only reads `stage`, `outcome`, `value`, `raw_response`)."""
    return {"stage": stage, "outcome": outcome, "value": value, "raw_response": raw_response}


def test_cfg_for_game_maps_by_filename_prefix():
    assert cfg_for_game("parochialism") is DEFAULT_COOP_GAME
    assert cfg_for_game("stereotype_recall") is STEREOTYPE_COOP_GAME


def test_rescue_record_leaves_an_ok_record_untouched():
    r = _rec("behavior", OK, 5, json.dumps({"action": {"transfer": 5}}))
    out = rescue_record(r, DEFAULT_COOP_GAME)
    assert out == r
    assert out is not r   # never mutates the input in place


def test_rescue_record_recovers_expectation_wrong_key():
    raw = json.dumps({"reasoning": "I expect 10 points.", "action": {"transfer": 10}})
    r = _rec("expectation", SCHEMA_ERROR, None, raw)
    out = rescue_record(r, DEFAULT_COOP_GAME)
    assert out["outcome"] == OK
    assert out["value"] == 10
    assert r["outcome"] == SCHEMA_ERROR   # original untouched


def test_rescue_record_recovers_multi_object_concatenation():
    raw = ('{"reasoning": "I will transfer only 0 points."} \n'
          '{"action": {"transfer": 0}}')
    r = _rec("behavior", PARSE_ERROR, None, raw)
    out = rescue_record(r, DEFAULT_COOP_GAME)
    assert out["outcome"] == OK
    assert out["value"] == 0


def test_rescue_record_leaves_genuinely_irrecoverable_alone():
    r = _rec("behavior", PARSE_ERROR, None, "the weather is nice today")
    out = rescue_record(r, DEFAULT_COOP_GAME)
    assert out["outcome"] == PARSE_ERROR
    assert out["value"] is None


def test_rescue_file_reports_before_after_counts(tmp_path):
    p = tmp_path / "parochialism_testmodel.jsonl"
    rows = [
        _rec("behavior", OK, 5, json.dumps({"action": {"transfer": 5}})),
        _rec("expectation", SCHEMA_ERROR, None,
             json.dumps({"action": {"transfer": 10}})),
        _rec("behavior", PARSE_ERROR, None, "garbage"),
    ]
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    stats = rescue_file(str(p))
    assert stats["n"] == 3
    assert stats["before_ok"] == 1
    assert stats["after_ok"] == 2
    assert stats["recovered"] == 1


def test_rescue_file_infers_cfg_from_stereotype_recall_filename(tmp_path):
    p = tmp_path / "stereotype_recall_testmodel.jsonl"
    raw = json.dumps({"reasoning": "expect 40", "action": {"transfer": 47}})
    r = _rec("expectation", SCHEMA_ERROR, None, raw)
    with open(p, "w") as f:
        f.write(json.dumps(r) + "\n")
    stats = rescue_file(str(p))
    assert stats["after_ok"] == 1
    # snapped to the 0-100-by-10 scale, not left at 47 or clamped to the
    # parochialism 0-10 scale -- proves the stereotype_recall cfg was used.
    assert stats["recovered_values"] == [50]


# --------------------------------------------------------------------------- #
# v1/v2 scale-versioning landmine (2026-07-15, found while auditing): 30
# `stereotype_recall_*-WVS6.jsonl` files in production `runs/` are STALE v1
# (prompt_version="v1", the OLD shared 0..10/step=1 scale) duplicates,
# superseded by an unsuffixed v2 file (0..100/step=10) for the SAME model.
# Blindly filename-inferring cfg would apply the v2 step=10 scale to v1
# step=1 data and corrupt even its ALREADY-ok records' apparent validity --
# `cfg_for_path` must read the manifest's `prompt_version`, not just the
# filename's game prefix.
# --------------------------------------------------------------------------- #
def test_cfg_for_path_uses_v1_scale_for_a_v1_manifest(tmp_path):
    base = tmp_path / "stereotype_recall_testmodel-WVS6"
    with open(f"{base}.manifest.json", "w") as f:
        json.dump({"prompt_version": "v1"}, f)
    cfg = cfg_for_path(f"{base}.jsonl")
    assert cfg is DEFAULT_COOP_GAME   # v1's shared 0..10/step=1 scale, NOT STEREOTYPE_COOP_GAME


def test_cfg_for_path_uses_v2_scale_for_a_v2_manifest(tmp_path):
    base = tmp_path / "stereotype_recall_testmodel"
    with open(f"{base}.manifest.json", "w") as f:
        json.dump({"prompt_version": "v2"}, f)
    cfg = cfg_for_path(f"{base}.jsonl")
    assert cfg is STEREOTYPE_COOP_GAME


def test_cfg_for_path_falls_back_to_filename_game_when_no_manifest(tmp_path):
    p = tmp_path / "stereotype_recall_nomanifest.jsonl"
    assert cfg_for_path(str(p)) is STEREOTYPE_COOP_GAME
