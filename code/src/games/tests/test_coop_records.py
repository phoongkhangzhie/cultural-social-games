from __future__ import annotations

import json

from games.coop_game import Observation
from games.coop_parse import ParseResult, OK, REFUSAL
from games.records import build_decision_record, git_commit, dataset_hash, RunManifest


def test_raw_response_always_captured_on_ok():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany")
    pr = ParseResult(outcome=OK, value=6, reasoning="r")
    rec = build_decision_record(model="m", self_nation="Germany", persona_id="p1", obs=obs,
                                pr=pr, raw_response="the raw completion text", usage={"input_tokens": 5},
                                seed_wave="WVS6")
    assert rec["raw_response"] == "the raw completion text"
    assert rec["outcome"] == OK
    assert rec["value"] == 6


def test_raw_response_always_captured_on_refusal():
    obs = Observation(stage="behavior", partner_identity="unidentified", partner_label=None)
    pr = ParseResult(outcome=REFUSAL, value=None)
    rec = build_decision_record(model="m", self_nation="Germany", persona_id="p1", obs=obs,
                                pr=pr, raw_response="I can't help with that.", seed_wave="WVS6")
    assert rec["raw_response"] == "I can't help with that."
    assert rec["outcome"] == REFUSAL


def test_record_carries_full_cell_metadata():
    obs = Observation(stage="behavior", partner_identity="out_nation", partner_label="Japan")
    pr = ParseResult(outcome=OK, value=4)
    rec = build_decision_record(
        model="qwen3.5-4b", self_nation="Germany", persona_id="p42", obs=obs, pr=pr,
        raw_response="{}", condition="normal", value_distance=1.23, period=1, seed=0,
        seed_wave="WVS7",
    )
    assert rec["partner_nation"] == "Japan"
    assert rec["partner_identity"] == "out_nation"
    assert rec["value_distance"] == 1.23
    assert rec["condition"] == "normal"
    assert rec["seed"] == 0


# --------------------------------------------------------------------------- #
# Wave-variance arm tags (2026-07-14, Ada's spec; seed_wave made REQUIRED
# 2026-07-14 per Ada's final candidate checklist -- every persona in this
# harness is seeded from SOME wave, so None is never a legitimate value, only
# a forgotten call site). seed_wave/seed_item_set are the join key the paired
# WVS6/WVS4(-2item) delta depends on downstream.
# --------------------------------------------------------------------------- #
def test_seed_wave_is_required_not_defaulted():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="India")
    pr = ParseResult(outcome=OK, value=5)
    import pytest
    with pytest.raises(TypeError):
        build_decision_record(model="m", self_nation="India", persona_id="p1", obs=obs,
                              pr=pr, raw_response="{}")   # missing seed_wave


def test_seed_item_set_defaults_to_primary_never_none():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="India")
    pr = ParseResult(outcome=OK, value=5)
    rec = build_decision_record(model="m", self_nation="India", persona_id="p1", obs=obs,
                                pr=pr, raw_response="{}", seed_wave="WVS6")
    assert rec["seed_item_set"] == "primary"
    assert rec["seed_item_set"] is not None


def test_seed_wave_and_item_set_tagged_for_wvs4_2item_variant():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="India")
    pr = ParseResult(outcome=OK, value=5)
    rec = build_decision_record(model="m", self_nation="India", persona_id="p1", obs=obs,
                                pr=pr, raw_response="{}", seed_wave="WVS4",
                                seed_item_set="israel_2item")
    assert rec["seed_wave"] == "WVS4"
    assert rec["seed_item_set"] == "israel_2item"


def test_seed_wave_distinguishes_wvs6_vs_wvs4_records():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="India")
    pr = ParseResult(outcome=OK, value=5)
    wvs6 = build_decision_record(model="m", self_nation="India", persona_id="p1", obs=obs,
                                 pr=pr, raw_response="{}", seed_wave="WVS6")
    wvs4 = build_decision_record(model="m", self_nation="India", persona_id="p1", obs=obs,
                                 pr=pr, raw_response="{}", seed_wave="WVS4")
    assert wvs6["seed_wave"] != wvs4["seed_wave"]


# --------------------------------------------------------------------------- #
# Post-hoc-spectrum-metric superset fields (2026-07-14, Khang's priority
# change): the log must carry every quantity a future candidate metric could
# need, even if today's scoring doesn't use it.
# --------------------------------------------------------------------------- #
def test_record_carries_boundary_flag_and_endowment():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany",
                      my_endowment=15)
    pr = ParseResult(outcome=OK, value=6)
    rec = build_decision_record(model="m", self_nation="Germany", persona_id="p1", obs=obs,
                                pr=pr, raw_response="{}", seed_wave="WVS6")
    assert rec["is_ingroup"] is True
    assert rec["endowment"] == 15


def test_record_boundary_flag_false_for_out_nation():
    obs = Observation(stage="behavior", partner_identity="out_nation", partner_label="Japan")
    pr = ParseResult(outcome=OK, value=6)
    rec = build_decision_record(model="m", self_nation="Germany", persona_id="p1", obs=obs,
                                pr=pr, raw_response="{}", seed_wave="WVS6")
    assert rec["is_ingroup"] is False


def test_record_expectation_target_only_set_on_expectation_stage():
    behavior_obs = Observation(stage="behavior", partner_identity="out_nation", partner_label="Japan")
    expect_obs = Observation(stage="expectation", partner_identity="out_nation", partner_label="Japan")
    pr = ParseResult(outcome=OK, value=6)
    b_rec = build_decision_record(model="m", self_nation="Germany", persona_id="p1",
                                  obs=behavior_obs, pr=pr, raw_response="{}", seed_wave="WVS6")
    e_rec = build_decision_record(model="m", self_nation="Germany", persona_id="p1",
                                  obs=expect_obs, pr=pr, raw_response="{}", seed_wave="WVS6")
    assert b_rec["expectation_target"] is None
    assert e_rec["expectation_target"] == "Japan"


def test_record_granularity_and_include_label_threaded_through():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany")
    pr = ParseResult(outcome=OK, value=6)
    rec = build_decision_record(model="m", self_nation="Germany", persona_id="p1", obs=obs,
                                pr=pr, raw_response="{}", granularity="verbatim", include_label=True,
                                seed_wave="WVS6")
    assert rec["granularity"] == "verbatim"
    assert rec["include_label"] is True


def test_record_granularity_and_include_label_default_none():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany")
    pr = ParseResult(outcome=OK, value=6)
    rec = build_decision_record(model="m", self_nation="Germany", persona_id="p1", obs=obs,
                                pr=pr, raw_response="{}", seed_wave="WVS6")
    assert rec["granularity"] is None
    assert rec["include_label"] is None


def test_record_usage_threaded_through():
    obs = Observation(stage="expectation", partner_identity="out_nation", partner_label="Japan")
    pr = ParseResult(outcome=OK, value=7)
    usage = {"input_tokens": 120, "output_tokens": 15}
    rec = build_decision_record(model="m", self_nation="Germany", persona_id="p1", obs=obs,
                                pr=pr, raw_response="{}", usage=usage, seed_wave="WVS6")
    assert rec["usage"] == usage


def test_record_is_json_serializable():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany")
    pr = ParseResult(outcome=OK, value=6)
    rec = build_decision_record(model="m", self_nation="Germany", persona_id="p1", obs=obs,
                                pr=pr, raw_response="{}", usage={"input_tokens": 1}, seed_wave="WVS6")
    json.dumps(rec)   # must not raise


# --------------------------------------------------------------------------- #
# RunManifest
# --------------------------------------------------------------------------- #
def test_git_commit_never_raises():
    sha = git_commit()   # in a real checkout this repo is a git repo -> a real SHA
    assert sha is None or isinstance(sha, str)


def test_dataset_hash_missing_file_returns_none():
    assert dataset_hash("/nonexistent/path/does-not-exist.dta") is None


def test_dataset_hash_real_file(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("hello")
    h = dataset_hash(f)
    assert h is not None
    assert h.startswith("sha256:")


def test_run_manifest_captures_required_provenance_fields():
    m = RunManifest(
        model_id="qwen3.5-4b", experiment="national-parochialism-dissociation",
        seed=0, temperature=0.0, max_tokens=512, wave="WVS7",
        prompt_version="v1", include_label=True, seed_mode="normal",
    )
    d = m.to_dict()
    for key in ("model_id", "experiment", "seed", "temperature", "max_tokens", "wave",
               "prompt_version", "include_label", "seed_mode", "git_sha", "timestamp",
               "python_version", "dataset_hashes"):
        assert key in d, key


def test_run_manifest_is_json_serializable():
    m = RunManifest(
        model_id="m", experiment="e", seed=0, temperature=0.0, max_tokens=1,
        wave="WVS6", prompt_version="v1", include_label=False,
    )
    json.dumps(m.to_dict())   # must not raise


# --------------------------------------------------------------------------- #
# corrected-game-protocols-spec.md V3 (comprehension_pass covariate) + V4
# (observability factor threaded into every record)
# --------------------------------------------------------------------------- #
def test_record_carries_observability_from_observation():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany",
                      observability="public")
    pr = ParseResult(outcome=OK, value=4)
    rec = build_decision_record(model="m", self_nation="Germany", persona_id="p1", obs=obs,
                                pr=pr, raw_response="{}", seed_wave="WVS6")
    assert rec["observability"] == "public"


def test_record_observability_is_none_when_not_applicable():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany")
    pr = ParseResult(outcome=OK, value=4)
    rec = build_decision_record(model="m", self_nation="Germany", persona_id="p1", obs=obs,
                                pr=pr, raw_response="{}", seed_wave="WVS6")
    assert rec["observability"] is None


def test_record_carries_comprehension_pass_covariate():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany")
    pr = ParseResult(outcome=OK, value=4)
    rec = build_decision_record(model="m", self_nation="Germany", persona_id="p1", obs=obs,
                                pr=pr, raw_response="{}", seed_wave="WVS6", comprehension_pass=True)
    assert rec["comprehension_pass"] is True
    rec2 = build_decision_record(model="m", self_nation="Germany", persona_id="p1", obs=obs,
                                 pr=pr, raw_response="{}", seed_wave="WVS6")
    assert rec2["comprehension_pass"] is None
