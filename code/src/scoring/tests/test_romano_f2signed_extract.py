import gzip
import json
import os
import tempfile

import numpy as np

from scoring.romano_f2signed_extract import (
    compute_f2_signed_for_model, load_paro_records, per_nation_balanced_diffs,
)
from scoring.romano_rdh import f2_signed_facet


def _write(path, records):
    with gzip.open(path, "wt") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def _rec(sn, pid, ident, v):
    return {"game": "parochialism", "stage": "behavior", "outcome": "ok", "value": v,
           "self_nation": sn, "partner_identity": ident, "persona_id": pid}


def _synthetic_records(include_other_game=False):
    recs = []
    # Nation A: 6 personas, consistently strong in-group premium (Ingroup high, Out/unid low)
    for i in range(6):
        pid = f"A_p{i}"
        recs.append(_rec("A", pid, "in_nation", 8.0))
        recs.append(_rec("A", pid, "out_nation", 3.0))
        recs.append(_rec("A", pid, "unidentified", 3.0))
    # Nation B: 6 personas, noisy diffs straddling zero (net premium ~0, NOT a degenerate
    # zero-variance constant) -- bootstrap P(premium>0) should land near the 0.5 coin-flip.
    b_in = [5.6, 4.3, 5.4, 4.7, 5.5, 4.4]
    for i, iv in enumerate(b_in):
        pid = f"B_p{i}"
        recs.append(_rec("B", pid, "in_nation", iv))
        recs.append(_rec("B", pid, "out_nation", 5.0))
        recs.append(_rec("B", pid, "unidentified", 5.0))
    if include_other_game:
        # a non-parochialism record must be excluded -- filtering is load_paro_records's job
        # (per_nation_balanced_diffs's contract assumes pre-filtered input, same as the
        # production score_parochialism_arm it replicates).
        recs.append({"game": "herrmann", "stage": "behavior", "outcome": "ok", "value": 1})
    return recs


def test_per_nation_balanced_diffs_basic_shape():
    recs = _synthetic_records()
    diffs_by_nation, n_sig_positive, n_nations = per_nation_balanced_diffs(recs)
    assert set(diffs_by_nation) == {"A", "B"}
    assert n_nations == 2
    # Nation A: in=8, balanced others=0.5*(3+3)=3 -> diff=5.0 for every persona (no variance)
    assert np.allclose(diffs_by_nation["A"], 5.0)
    # Nation B: in straddles 5.0, out/unid pinned at 5.0 -> diffs straddle zero
    assert len(diffs_by_nation["B"]) == 6
    assert abs(diffs_by_nation["B"].mean()) < 0.05
    assert diffs_by_nation["B"].std() > 0.0  # NOT degenerate zero-variance like A


def test_compute_f2_signed_for_model_hermetic_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "records.jsonl.gz")
        _write(p, _synthetic_records(include_other_game=True))
        res = compute_f2_signed_for_model(p, B=500, seed=0)
        assert res["n_nations"] == 2
        # A has a strong, zero-variance positive premium -> P(premium>0) saturates at 1.0
        # (bootstrap of a constant-5.0 diff vector is degenerate-positive); B straddles zero
        # -> P(premium>0) lands near the 0.5 coin-flip. Facet averages the two -> net positive.
        assert res["f2_signed_raw"] > 0.0
        # independent re-derivation via the canonical estimator on the same diffs
        diffs_by_nation, _, _ = per_nation_balanced_diffs(load_paro_records(p))
        expect = f2_signed_facet(diffs_by_nation, B=500, seed=0)
        assert abs(res["f2_signed_raw"] - expect) < 1e-9


def test_congruence_breadth_sig_chk_matches_manual_significance_count():
    # Nation A (n=6, zero-variance positive diffs) cannot run a paired t-test (no variance
    # -> excluded from the t-test denominator per the shared discipline with
    # score_parochialism_arm); Nation B is flat (premium==0, never counted positive).
    # So the manual significant-positive count here is 0/2 -- a degenerate but well-defined
    # edge case that exercises the same guard the production arm applies.
    recs = _synthetic_records()
    _diffs, n_sig_positive, n_nations = per_nation_balanced_diffs(recs)
    assert n_nations == 2
    assert n_sig_positive == 0
