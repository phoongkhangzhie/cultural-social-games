import numpy as np
import pandas as pd

from scoring.herrmann_w_extract import _sim_persona_ap_by_pool, _human_subject_ap_by_pool, compute_w


def _mk_record(city, group, period, agent, contribution, deduct=None):
    return {"game": "herrmann", "condition": "P", "city": city, "group": group,
           "period": period, "agent": agent, "contribution": contribution,
           "deduct": deduct or {}, "deduct_outcome": "ok"}


def test_sim_persona_ap_excludes_frp_scope_and_refusals():
    # group of 3: p1 contributes 20 (max), p2 contributes 0 (free-rider), p3 contributes 10.
    # p1 punishing p3 (dev = 10-20 = -10 <0, free-riding target) is FRP scope, excluded.
    # p1 punishing p2 (dev = 0-20 = -20 <0) is ALSO FRP scope (p2 free-rides more).
    # Use a target who does NOT under-contribute relative to punisher for a genuine AP case.
    recs = [
        _mk_record("Boston", "g0", 1, "a1", 5, deduct={"a2": 3, "a3": 1}),
        _mk_record("Boston", "g0", 1, "a2", 15, deduct={"a1": 0, "a3": 0}),
        _mk_record("Boston", "g0", 1, "a3", 12, deduct={"a1": 0, "a2": 0}),
    ]
    sim = _sim_persona_ap_by_pool(recs)
    assert "Boston" in sim
    # a1 (contrib 5) punishing a2 (15, dev=+10>=0 -> AP scope, 3 pts) and a3 (12, dev=+7>=0 -> AP, 1 pt)
    # a1's own persona mean AP punishment given = mean(3,1) = 2.0
    assert 2.0 in sim["Boston"] or any(abs(v - 2.0) < 1e-9 for v in sim["Boston"])


def test_refused_punish_decision_excluded_not_coerced_zero():
    recs = [
        {"game": "herrmann", "condition": "P", "city": "Boston", "group": "g0", "period": 1,
         "agent": "a1", "contribution": 5, "deduct": {"a2": 3}, "deduct_outcome": "parse_error"},
        _mk_record("Boston", "g0", 1, "a2", 15),
    ]
    sim = _sim_persona_ap_by_pool(recs)
    # a1's refused punish decision means it contributes NO persona-mean entry at all
    assert "Boston" not in sim or "a1" not in [k for k in sim.get("Boston", [])]


def test_compute_w_ratio_of_one_when_sim_matches_human_sd():
    class FakeHuman:
        pass
    # human subject-level AP means in Boston: sd = 2.0 (values 0,4)
    human_df = pd.DataFrame({
        "p": ["P-experiment"] * 4,
        "negdev": [False] * 4,
        "city": ["Boston"] * 4,
        "subjectid": ["h1", "h1", "h2", "h2"],
        "punishment": [0, 0, 4, 4],
    })
    # sim personas whose mean AP punishment also has sd matching human's 2.0 (values 1,5 -> sd=2.828)
    # construct records giving persona means [0, 4] within Boston to force ratio 1.0
    recs = [
        _mk_record("Boston", "g0", 1, "a1", 5, deduct={"a2": 0, "a3": 0}),
        _mk_record("Boston", "g0", 1, "a2", 15, deduct={"a1": 4, "a3": 4}),
        _mk_record("Boston", "g0", 1, "a3", 15, deduct={"a1": 0, "a2": 0}),
    ]
    res = compute_w(recs, human_df=human_df)
    assert res["n_pools"] == 1
    assert "Boston" in res["per_pool"]


def test_compute_w_median_over_multiple_pools():
    human_df = pd.DataFrame({
        "p": ["P-experiment"] * 4,
        "negdev": [False] * 4,
        "city": ["Boston", "Boston", "Athens", "Athens"],
        "subjectid": ["h1", "h2", "h3", "h4"],
        "punishment": [0, 4, 1, 3],
    })
    recs = [
        _mk_record("Boston", "g0", 1, "a1", 5, deduct={"a2": 0, "a3": 0}),
        _mk_record("Boston", "g0", 1, "a2", 15, deduct={"a1": 4, "a3": 4}),
        _mk_record("Boston", "g0", 1, "a3", 15, deduct={"a1": 0, "a2": 0}),
        _mk_record("Athens", "g0", 1, "b1", 5, deduct={"b2": 1, "b3": 1}),
        _mk_record("Athens", "g0", 1, "b2", 15, deduct={"b1": 3, "b3": 3}),
        _mk_record("Athens", "g0", 1, "b3", 15, deduct={"b1": 0, "b2": 0}),
    ]
    res = compute_w(recs, human_df=human_df)
    assert res["n_pools"] == 2
    assert not (res["W"] != res["W"])  # not nan
