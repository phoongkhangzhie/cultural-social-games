import math

from scoring.dorrough_extract import extract_dispersion, _FIVE_SENDERS, _SIX_RECEIVERS


def _mk(sender, receiver, stage, value, endow=100):
    return {"game": "stereotype_recall", "self_nation": sender, "partner_nation": receiver,
           "stage": stage, "outcome": "ok", "value": value, "endowment": endow}


def _full_matrix_records(exp_fn, personas_per_cell=3):
    recs = []
    for s in _FIVE_SENDERS:
        for rc in _SIX_RECEIVERS:
            for p in range(personas_per_cell):
                recs.append(_mk(s, rc, "expectation", exp_fn(s, rc, p)))
    return recs


def test_incomplete_matrix_returns_nan_not_fabricated():
    recs = [_mk("Germany", "Israel", "expectation", 50)]   # only 1 cell of 30
    res = extract_dispersion(recs)
    assert math.isnan(res["d_m"])
    assert math.isnan(res["w_m"])


def test_complete_matrix_zero_within_variance_gives_w_m_zero():
    recs = _full_matrix_records(lambda s, rc, p: 50.0, personas_per_cell=3)
    res = extract_dispersion(recs)
    assert res["w_m"] == 0.0
    assert res["d_m"] == 0.0     # all receiver columns identical mean -> 0 dispersion


def test_receiver_dispersion_detected_when_columns_differ():
    vals = {"Germany": 40, "India": 45, "Israel": 50, "Japan": 55, "Mexico": 35, "United States": 60}
    recs = _full_matrix_records(lambda s, rc, p: vals[rc], personas_per_cell=2)
    res = extract_dispersion(recs)
    assert res["d_m"] > 0.0
    assert res["w_m"] == 0.0    # still zero within-cell (no persona jitter)


def test_within_cell_jitter_detected_by_w_m():
    import random
    rng = random.Random(0)
    recs = _full_matrix_records(lambda s, rc, p: 50.0 + rng.uniform(-5, 5), personas_per_cell=5)
    res = extract_dispersion(recs)
    assert res["w_m"] > 0.0


def test_refusals_excluded_from_matrix_completeness():
    recs = _full_matrix_records(lambda s, rc, p: 50.0, personas_per_cell=1)
    # corrupt one cell entirely to a refusal
    recs = [r for r in recs if not (r["self_nation"] == "Germany" and r["partner_nation"] == "Israel")]
    recs.append({"game": "stereotype_recall", "self_nation": "Germany", "partner_nation": "Israel",
                "stage": "expectation", "outcome": "refusal", "value": None, "endowment": 100})
    res = extract_dispersion(recs)
    assert math.isnan(res["d_m"])   # matrix incomplete -> unscoreable, not coerced


def test_sender_diff_min_equals_mean_when_receiver_content_uniform():
    # additive per-sender main-effect construction: shift is IDENTICAL across all
    # 6 receiver columns -> between-sender SD per column is the SAME on every
    # column, so min-over-receivers == mean-over-receivers EXACTLY (the fatal-gap
    # property confirmed in panel-dorrough-metric-HARDENED.md sec 2).
    col_base = {"Germany": 40, "India": 45, "Israel": 50, "Japan": 55, "Mexico": 35, "United States": 60}
    shift = {"Germany": 2.0, "India": -3.0, "Japan": 5.0, "Mexico": -1.0, "United States": 0.5}
    recs = _full_matrix_records(lambda s, rc, p: col_base[rc] + shift[s], personas_per_cell=1)
    res = extract_dispersion(recs)
    assert math.isclose(res["sender_diff_mean"], res["sender_diff_min"], rel_tol=1e-9)


def test_sender_diff_min_below_mean_when_receiver_content_differentiated():
    # genuine sender x receiver interaction (per-column differentiation) -> the
    # weakest column's between-sender SD is strictly below the mean.
    rng_vals = {
        ("Germany", "Israel"): [40, 42, 44], ("Germany", "Japan"): [60, 61, 62],
        ("India", "Israel"): [45, 47, 46], ("India", "Japan"): [30, 31, 32],
        ("Japan", "Israel"): [50, 52, 51], ("Japan", "Japan"): [70, 71, 72],
        ("Mexico", "Israel"): [35, 34, 36], ("Mexico", "Japan"): [55, 54, 56],
        ("United States", "Israel"): [58, 57, 59], ("United States", "Japan"): [48, 47, 49],
    }
    recs = []
    for (s, rc), vals in rng_vals.items():
        for i, v in enumerate(vals):
            recs.append(_mk(s, rc, "expectation", v))
        for rc2 in _SIX_RECEIVERS:
            if rc2 not in (rc,) and (s, rc2) not in rng_vals:
                pass
    # fill remaining cells with flat 50 so the matrix is complete
    for s in _FIVE_SENDERS:
        for rc in _SIX_RECEIVERS:
            if (s, rc) not in rng_vals:
                for p in range(3):
                    recs.append(_mk(s, rc, "expectation", 50.0))
    res = extract_dispersion(recs)
    assert res["sender_diff_min"] < res["sender_diff_mean"]
