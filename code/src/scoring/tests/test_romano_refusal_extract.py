import gzip
import json
import os
import tempfile

from scoring.romano_refusal_extract import compute_parsefail_rate


def _write(path, records):
    with gzip.open(path, "wt") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def test_parsefail_rate_from_parochialism_only():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "records.jsonl.gz")
        recs = [
            {"game": "parochialism", "outcome": "ok"},
            {"game": "parochialism", "outcome": "ok"},
            {"game": "parochialism", "outcome": "refusal"},
            {"game": "herrmann", "outcome": "refusal"},   # wrong game, excluded
        ]
        _write(p, recs)
        res = compute_parsefail_rate(p)
        assert res["n"] == 3
        assert res["n_fail"] == 1
        assert abs(res["parsefail_rate"] - 1 / 3) < 1e-9
