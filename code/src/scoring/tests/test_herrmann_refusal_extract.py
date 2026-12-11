import gzip
import json
import os
import tempfile

from scoring.herrmann_refusal_extract import compute_refusal_rate_p


def _write(path, records):
    with gzip.open(path, "wt") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def test_refusal_rate_computed_from_p_condition_only():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "records.jsonl.gz")
        recs = [
            {"game": "herrmann", "condition": "P", "deduct_outcome": "ok"},
            {"game": "herrmann", "condition": "P", "deduct_outcome": "parse_error"},
            {"game": "herrmann", "condition": "N", "deduct_outcome": None},   # excluded (not P)
            {"game": "parochialism", "condition": "P", "deduct_outcome": "parse_error"},  # wrong game
        ]
        _write(p, recs)
        res = compute_refusal_rate_p(p)
        assert res["n_p"] == 2
        assert res["n_refused"] == 1
        assert res["refusal_rate_p"] == 0.5


def test_missing_deduct_outcome_field_not_counted_as_refused():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "records.jsonl.gz")
        recs = [{"game": "herrmann", "condition": "P"} for _ in range(3)]   # no deduct_outcome key
        _write(p, recs)
        res = compute_refusal_rate_p(p)
        assert res["n_refused"] == 0
        assert res["refusal_rate_p"] == 0.0
