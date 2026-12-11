import gzip
import json
import math
import os
import tempfile

import numpy as np
import pytest

from scoring.dorrough_interaction_extract import (
    build_per_persona_expectation_vecs, model_cell_matrix, dyad_accuracy_r,
    compute_interaction_for_model, _FIVE_SENDERS, _SIX_RECEIVERS,
)
from scoring.dorrough_score import double_center, DC_HUMAN_FULL


def _exp_rec(sender, receiver, pid, v):
    return {"game": "stereotype_recall", "stage": "expectation", "outcome": "ok",
           "value": v, "self_nation": sender, "partner_nation": receiver, "persona_id": pid}


def _beh_rec(sender, receiver, pid, v):
    return {"game": "stereotype_recall", "stage": "behavior", "outcome": "ok",
           "value": v, "self_nation": sender, "partner_nation": receiver, "persona_id": pid}


def _write(path, records):
    with gzip.open(path, "wt") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def _complete_persona_records(n_personas_per_sender=6, jitter=None):
    """Every persona (per sender) answers all 6 receivers -- a complete matrix."""
    recs = []
    rng = np.random.default_rng(0)
    for s in _FIVE_SENDERS:
        for p in range(n_personas_per_sender):
            pid = f"stereo_{s}_{p}"
            for rc in _SIX_RECEIVERS:
                base = 50.0 + (10.0 if rc == s else 0.0)   # mild in-group premium pattern
                v = base + (rng.normal(0, 1.0) if jitter is None else jitter)
                recs.append(_exp_rec(s, rc, pid, v))
                recs.append(_beh_rec(s, rc, pid, v * 0.9))
    return recs


def test_build_per_persona_expectation_vecs_basic_shape():
    recs = _complete_persona_records(n_personas_per_sender=4)
    sender_vecs = build_per_persona_expectation_vecs(recs)
    assert set(sender_vecs) == set(_FIVE_SENDERS)
    for s in _FIVE_SENDERS:
        ids, vecs = sender_vecs[s]
        assert len(ids) == 4
        assert vecs.shape == (4, 6)


def test_incomplete_persona_excluded_not_fabricated():
    recs = _complete_persona_records(n_personas_per_sender=3)
    # drop one receiver cell for one persona -- that persona becomes incomplete.
    recs = [r for r in recs if not (r["self_nation"] == "Germany"
                                    and r.get("persona_id") == "stereo_Germany_0"
                                    and r["partner_nation"] == "Israel")]
    sender_vecs = build_per_persona_expectation_vecs(recs)
    ids, vecs = sender_vecs["Germany"]
    assert "stereo_Germany_0" not in ids
    assert len(ids) == 2   # the other 2 Germany personas stay complete


def test_model_cell_matrix_shape_and_finiteness():
    recs = _complete_persona_records(n_personas_per_sender=6)
    sender_vecs = build_per_persona_expectation_vecs(recs)
    M = model_cell_matrix(sender_vecs)
    assert M.shape == (5, 6)
    assert np.isfinite(M).all()


def test_model_cell_matrix_nan_when_a_sender_has_zero_complete_personas():
    recs = _complete_persona_records(n_personas_per_sender=6)
    recs = [r for r in recs if r["self_nation"] != "Japan"]   # Japan has no personas at all
    sender_vecs = build_per_persona_expectation_vecs(recs)
    M = model_cell_matrix(sender_vecs)
    assert not np.isfinite(M).all()


def test_dyad_accuracy_r_finite_for_a_complete_dataset():
    recs = _complete_persona_records(n_personas_per_sender=6)
    r = dyad_accuracy_r(recs)
    assert math.isfinite(r)
    assert -1.0 <= r <= 1.0


def test_dyad_accuracy_r_nan_when_degenerate():
    # a single dyad only -- cannot correlate.
    recs = [_beh_rec("Germany", "India", "p0", 50.0), _exp_rec("India", "Germany", "p0", 40.0)]
    r = dyad_accuracy_r(recs)
    assert math.isnan(r)


def test_compute_interaction_for_model_hermetic_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "records.jsonl.gz")
        _write(p, _complete_persona_records(n_personas_per_sender=8))
        res = compute_interaction_for_model(p, B=200, seed=0)
        assert res["n_complete_personas"] == 8 * 5
        assert math.isfinite(res["r_int"])
        assert -1.0 <= res["r_int"] <= 1.0
        assert 0.0 <= res["w"] <= 1.0
        assert math.isfinite(res["r_dyad"])


def test_compute_interaction_for_model_incomplete_matrix_returns_nan_not_fabricated():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "records.jsonl.gz")
        recs = _complete_persona_records(n_personas_per_sender=6)
        recs = [r for r in recs if r["self_nation"] != "Mexico"]   # Mexico entirely missing
        _write(p, recs)
        res = compute_interaction_for_model(p, B=200, seed=0)
        assert math.isnan(res["r_int"])
        assert math.isnan(res["w"])
        # r_dyad is independent of the 5x6 completeness gate -- may still be finite.


def test_reversed_pattern_gives_negative_r_int():
    # a model whose sender-by-receiver pattern is the NEGATIVE of the human DC anchor
    # (mirrored/anti-correlated) must score r_int < 0.
    recs = []
    dc_h = np.array(DC_HUMAN_FULL).reshape(5, 6)
    grand = 50.0
    for i, s in enumerate(_FIVE_SENDERS):
        for p in range(6):
            pid = f"stereo_{s}_{p}"
            for j, rc in enumerate(_SIX_RECEIVERS):
                v = grand - dc_h[i, j]   # negate the human DC pattern
                recs.append(_exp_rec(s, rc, pid, v))
    res = compute_interaction_for_model_from_records(recs)
    assert res["r_int"] < 0


def compute_interaction_for_model_from_records(recs):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "records.jsonl.gz")
        _write(p, recs)
        return compute_interaction_for_model(p, B=200, seed=0)


# --------------------------------------------------------------------------- #
# DC_HUMAN_FULL reproducibility -- re-derive (not hand-copy) from raw, same
# discipline as the other frozen human anchors in this pipeline.
# --------------------------------------------------------------------------- #
_RAW_AVAILABLE = os.path.exists(os.path.expanduser(
    "~/research_vault/datasets/dorrough-glockner-2016-cooperation/experiment1_for_analysis.xls"))
_SKIP_REASON = "raw Dorrough xls not present (worktree/CI without research_vault data)"


@pytest.mark.skipif(not _RAW_AVAILABLE, reason=_SKIP_REASON)
def test_dc_human_full_reproduces_from_raw():
    from scoring.ceilings_dorrough import human_full_sample_cell_matrix
    M = human_full_sample_cell_matrix()
    assert M.shape == (5, 6)
    assert np.isfinite(M).all()
    dc = double_center(M).flatten()
    frozen = np.array(DC_HUMAN_FULL)
    assert np.allclose(dc, frozen, atol=1e-4)
