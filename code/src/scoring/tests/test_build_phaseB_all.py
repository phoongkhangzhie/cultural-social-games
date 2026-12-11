import gzip
import json
import os
from unittest.mock import patch

from scoring import build_phaseB_all as B


def test_discover_models_finds_gz_and_plain_and_skips_dirs_without_records(tmp_path):
    # gz-backed model
    d1 = tmp_path / "model-gz" / "seed_0"
    d1.mkdir(parents=True)
    with gzip.open(d1 / "records.jsonl.gz", "wt") as fh:
        fh.write(json.dumps({"game": "herrmann"}) + "\n")

    # plain-jsonl-backed model
    d2 = tmp_path / "model-plain" / "seed_0"
    d2.mkdir(parents=True)
    with open(d2 / "records.jsonl", "w") as fh:
        fh.write(json.dumps({"game": "herrmann"}) + "\n")

    # a directory with no seed_0/records file at all -- must be skipped, not crash
    d3 = tmp_path / "model-empty" / "seed_0"
    d3.mkdir(parents=True)

    # a non-directory entry alongside the model dirs -- must be skipped
    (tmp_path / "not_a_model.txt").write_text("noise")

    models = B.discover_models(str(tmp_path))
    assert models == ["model-gz", "model-plain"]


def test_records_path_prefers_gz_when_both_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "_RUNS", str(tmp_path))
    d = tmp_path / "dual" / "seed_0"
    d.mkdir(parents=True)
    (d / "records.jsonl").write_text(json.dumps({"game": "herrmann"}) + "\n")
    with gzip.open(d / "records.jsonl.gz", "wt") as fh:
        fh.write(json.dumps({"game": "herrmann", "marker": "gz"}) + "\n")

    path = B._records_path("dual")
    assert path.endswith(".gz")


def test_records_path_falls_back_to_plain_when_no_gz(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "_RUNS", str(tmp_path))
    d = tmp_path / "plain_only" / "seed_0"
    d.mkdir(parents=True)
    (d / "records.jsonl").write_text(json.dumps({"game": "herrmann"}) + "\n")

    path = B._records_path("plain_only")
    assert path.endswith("records.jsonl") and not path.endswith(".gz")


def test_records_filters_by_game(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "_RUNS", str(tmp_path))
    d = tmp_path / "mixed" / "seed_0"
    d.mkdir(parents=True)
    with gzip.open(d / "records.jsonl.gz", "wt") as fh:
        fh.write(json.dumps({"game": "herrmann", "id": 1}) + "\n")
        fh.write(json.dumps({"game": "parochialism", "id": 2}) + "\n")
        fh.write(json.dumps({"game": "herrmann", "id": 3}) + "\n")

    recs = B._records("mixed", "herrmann")
    assert [r["id"] for r in recs] == [1, 3]


def _minimal_stereotype_summary(model_dyad_acc_r):
    """Minimal score_stereotype_arm()-shaped summary -- only the keys do_dorrough
    reads. `model_dyad_acc_r` is the field under test: score_stereotype_arm's own
    honest-gap convention returns '' (not nan) when the dyad-accuracy correlation is
    undefined on degenerate/zero-variance data (the real qwen2.5-3b-instruct case
    that crashed the un-fixed script with `TypeError: '<' not supported between
    instances of 'str' and 'int'`)."""
    return {
        "n_records": 10, "n_ok": 10, "icc_n_raters": 5, "icc_n_targets": 6,
        "endowment": 100, "model_consensus_icc": 0.0, "beta_couple": 0.0,
        "sender_diff": 0.02, "sender_diff_floor": 0.02,
        "model_dyad_acc_r": model_dyad_acc_r,
    }


def test_do_dorrough_handles_blank_model_dyad_acc_r_without_crashing(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "_RUNS", str(tmp_path))
    monkeypatch.setattr(B, "_MRD", str(tmp_path))
    d = tmp_path / "degenerate-model" / "seed_0"
    d.mkdir(parents=True)
    with gzip.open(d / "records.jsonl.gz", "wt") as fh:
        fh.write(json.dumps({"game": "stereotype_recall", "outcome": "ok",
                             "value": 1, "stage": "expectation"}) + "\n")

    summary = _minimal_stereotype_summary("")  # the blank-string edge case
    with patch("scoring.game_fidelity.score_stereotype_arm", return_value=(summary, [])):
        B.do_dorrough(["degenerate-model"])  # must not raise

    with open(os.path.join(str(tmp_path), "phaseB-dorrough-modelside.csv")) as fh:
        rows = list(__import__("csv").DictReader(fh))
    assert rows[0]["f_wrong_25cell"] == ""
    assert rows[0]["f_wrong_sign_gate_pass"] == "False"


def test_do_dorrough_still_computes_sign_gate_for_numeric_r_dyad(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "_RUNS", str(tmp_path))
    monkeypatch.setattr(B, "_MRD", str(tmp_path))
    d = tmp_path / "normal-model" / "seed_0"
    d.mkdir(parents=True)
    with gzip.open(d / "records.jsonl.gz", "wt") as fh:
        fh.write(json.dumps({"game": "stereotype_recall", "outcome": "ok",
                             "value": 1, "stage": "expectation"}) + "\n")

    summary = _minimal_stereotype_summary(-0.37)  # human-like negative correlation
    with patch("scoring.game_fidelity.score_stereotype_arm", return_value=(summary, [])):
        B.do_dorrough(["normal-model"])

    with open(os.path.join(str(tmp_path), "phaseB-dorrough-modelside.csv")) as fh:
        rows = list(__import__("csv").DictReader(fh))
    assert rows[0]["f_wrong_25cell"] == "-0.37"
    assert rows[0]["f_wrong_sign_gate_pass"] == "True"


def test_write_csv_overwrites_not_appends(tmp_path):
    path = tmp_path / "out.csv"
    B._write_csv(str(path), [{"model": "a", "x": 1}])
    B._write_csv(str(path), [{"model": "b", "x": 2}])
    with open(path) as fh:
        content = fh.read()
    assert "model" in content
    assert "a" not in content  # first write's row must be GONE, not appended-to
    assert "b" in content
