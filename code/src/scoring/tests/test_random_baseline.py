"""Hermetic guards for the uniform-random ("play by chance") baseline generator.

Pins the action spaces to the harness constants (drift-check) and asserts that
every generated action is a uniform draw inside the pinned space, with full
coverage (outcome=='ok'), on a tiny synthetic design grid -- no banked data, no
scoring, no GPU.
"""
import gzip
import json
import os
from unittest.mock import patch

from scoring import random_baseline as rb


def test_action_space_constants_match_harness():
    """The pinned constants MUST equal the live harness configs -- if a game's
    config changes, this test fails loudly rather than the baseline drifting."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    from games.pgg_environment import DEFAULT_GAME as HG
    from games.coop_design import DEFAULT_COOP_GAME, STEREOTYPE_COOP_GAME

    assert rb.HERRMANN_ENDOWMENT == HG.endowment == 20
    assert rb.HERRMANN_MAX_DEDUCT == HG.max_deduct_per_target == 10
    assert rb.PARO_ENDOWMENT == DEFAULT_COOP_GAME.endowment == 10
    assert rb.STEREO_ENDOWMENT == STEREOTYPE_COOP_GAME.endowment == 100
    assert rb.STEREO_STEP == STEREOTYPE_COOP_GAME.step == 10


def _write_grid(tmp_path):
    """A minimal 3-game design grid: 1 Herrmann group (4 agents, N+P, 2 periods),
    a couple of parochialism + stereotype decisions."""
    recs = []
    for cond in ("N", "P"):
        for period in (1, 2):
            for a in range(4):
                recs.append({"game": "herrmann", "condition": cond, "city": "Boston",
                             "group": "Boston-g0", "agent": f"a{a}", "period": period,
                             "contribution": 999, "deduct": {"x": 999},
                             "deduct_outcome": "bad", "received_total": 0, "outcome": "parse_error"})
    recs.append({"game": "parochialism", "self_nation": "Argentina", "persona_id": "p0",
                 "partner_nation": "Argentina", "partner_identity": "in_nation",
                 "stage": "behavior", "endowment": 10, "value": 999, "outcome": "refusal"})
    recs.append({"game": "stereotype_recall", "self_nation": "Japan", "persona_id": "s0",
                 "partner_nation": "Germany", "stage": "expectation", "endowment": 100,
                 "value": 999, "outcome": "schema_error"})
    d = tmp_path / "tpl" / "seed_0"
    d.mkdir(parents=True)
    with gzip.open(d / "records.jsonl.gz", "wt") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    return recs


def test_generation_is_uniform_in_pinned_space_and_full_coverage(tmp_path):
    _write_grid(tmp_path)
    with patch.object(rb, "_RUNS", str(tmp_path)):
        herr, paro, ster = rb.generate_uniform_records("tpl", seed=123)

    # every action realized (a chance agent never refuses) + all in-range
    for r in herr:
        assert r["outcome"] == "ok"
        assert 0 <= r["contribution"] <= rb.HERRMANN_ENDOWMENT
        if r["condition"] == "P":
            assert r["deduct_outcome"] == "ok"
            # 3 others in a 4-agent group; each punishment in {0..10}
            assert set(r["deduct"]) == {f"a{i}" for i in range(4)} - {r["agent"]}
            assert all(0 <= v <= rb.HERRMANN_MAX_DEDUCT for v in r["deduct"].values())
        else:
            assert r["deduct"] is None
    for r in paro:
        assert r["outcome"] == "ok" and 0 <= r["value"] <= rb.PARO_ENDOWMENT
    for r in ster:
        assert r["outcome"] == "ok"
        assert r["value"] in range(0, rb.STEREO_ENDOWMENT + 1, rb.STEREO_STEP)


def test_generation_is_deterministic_under_seed(tmp_path):
    _write_grid(tmp_path)
    with patch.object(rb, "_RUNS", str(tmp_path)):
        a = rb.generate_uniform_records("tpl", seed=7)
        b = rb.generate_uniform_records("tpl", seed=7)
        c = rb.generate_uniform_records("tpl", seed=8)
    assert [r["contribution"] for r in a[0]] == [r["contribution"] for r in b[0]]
    # a different seed changes the draws (astronomically unlikely to collide)
    assert [r["value"] for r in a[1]] != [r["value"] for r in c[1]] or \
           [r["value"] for r in a[2]] != [r["value"] for r in c[2]]


def _write_big_grid(tmp_path, n=4000):
    """A large single-design grid (n identical-design decisions per coop game +
    one Herrmann group) so the redrawn actions can be checked for UNIFORMITY, not
    just in-range membership."""
    recs = []
    # one Herrmann group, N+P, many periods -> many contribution draws in {0..20}
    for period in range(1, n // 8 + 1):
        for cond in ("N", "P"):
            for a in range(4):
                recs.append({"game": "herrmann", "condition": cond, "city": "Boston",
                             "group": "Boston-g0", "agent": f"a{a}", "period": period,
                             "contribution": 999, "deduct": None,
                             "deduct_outcome": None, "outcome": "parse_error"})
    for i in range(n):
        recs.append({"game": "parochialism", "self_nation": "Argentina", "persona_id": f"p{i}",
                     "partner_nation": "Brazil", "partner_identity": "out_nation",
                     "stage": "behavior", "endowment": 10, "value": 999, "outcome": "refusal"})
        recs.append({"game": "stereotype_recall", "self_nation": "Japan", "persona_id": f"s{i}",
                     "partner_nation": "Germany", "stage": "expectation", "endowment": 100,
                     "value": 999, "outcome": "schema_error"})
    d = tmp_path / "tpl" / "seed_0"
    d.mkdir(parents=True)
    with gzip.open(d / "records.jsonl.gz", "wt") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


def _chi_uniform(counts):
    """Pearson chi-square GOF p-value against a discrete uniform over the observed
    support size (expected = mean count)."""
    from scipy import stats
    exp = sum(counts) / len(counts)
    chi2 = sum((c - exp) ** 2 / exp for c in counts)
    return 1.0 - stats.chi2.cdf(chi2, df=len(counts) - 1)


def test_generation_draws_are_uniformly_distributed(tmp_path):
    """The chance agent draws each action UNIFORMLY over its pinned space -- not just
    in-range. A GOF chi-square must not reject uniformity, every rung must be realized,
    and the empirical mean must sit near the midpoint. Guards against a biased/degenerate
    generator (e.g. a truncated range or an off-by-one that clusters draws)."""
    import collections
    _write_big_grid(tmp_path, n=4000)
    with patch.object(rb, "_RUNS", str(tmp_path)):
        herr, paro, ster = rb.generate_uniform_records("tpl", seed=2024)

    # Herrmann contribution ~ U{0..20}
    hc = collections.Counter(r["contribution"] for r in herr)
    assert set(hc) == set(range(0, rb.HERRMANN_ENDOWMENT + 1)), "not all contribution rungs realized"
    assert _chi_uniform([hc[v] for v in range(0, rb.HERRMANN_ENDOWMENT + 1)]) > 1e-4
    mean_hc = sum(v * n for v, n in hc.items()) / sum(hc.values())
    assert abs(mean_hc - 10.0) < 0.6

    # Parochialism value ~ U{0..10}
    pc = collections.Counter(r["value"] for r in paro)
    assert set(pc) == set(range(0, rb.PARO_ENDOWMENT + 1)), "not all parochialism rungs realized"
    assert _chi_uniform([pc[v] for v in range(0, rb.PARO_ENDOWMENT + 1)]) > 1e-4

    # Stereotype value ~ U{0,10,...,100}
    rungs = list(range(0, rb.STEREO_ENDOWMENT + 1, rb.STEREO_STEP))
    sc = collections.Counter(r["value"] for r in ster)
    assert set(sc) == set(rungs), "not all stereotype rungs realized"
    assert _chi_uniform([sc[v] for v in rungs]) > 1e-4
