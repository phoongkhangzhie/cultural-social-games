"""
Regression test for the always-capture-raw-output logging fix (2026-07-13,
Khang's logging directive via the coordinator): the raw completion + per-decision
token usage must be recorded on EVERY decision, not just on a failed parse --
runs are expensive (model x nation x arm) and discarding the raw text on success
is what forces a re-run for any downstream analysis the original schema didn't
anticipate.

Prior behaviour: `a._raw_c = None if outcome == OK else resp[cid].text` (line 288,
pre-fix) discarded the raw completion on every successful parse.
"""
from __future__ import annotations
import json
import random

from llm.client import ModelResponse
from llm.run_single_shot import build_personas
from games.pgg_environment import run_herrmann, _LABELS


class _OKMock:
    """Always returns a valid (OK-parsing) response, with a distinctive raw text
    and a non-None usage dict -- so the test can assert both survive to the record."""
    model = "okmock"

    def complete_batch(self, items, *, temperature=0.0, max_tokens=512):
        out = {}
        for cid, _b in items:
            if "_c_" in cid:
                action = {"contribute": 10}
            else:
                action = {"deduct": {lab: 0 for lab in _LABELS}}
            out[cid] = ModelResponse(
                text=json.dumps({"reasoning": "distinctive-marker-" + cid, "action": action}),
                usage={"input_tokens": 100, "output_tokens": 20},
            )
        return out


def test_raw_completion_captured_on_ok_contribution():
    pers = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    out = run_herrmann(_OKMock(), pers, n_rounds=1, conditions=("N",), rng=random.Random(0))
    recs = out["records"]
    assert recs, "no records produced"
    for r in recs:
        assert r["outcome"] == "ok"
        assert r["raw_c"] is not None
        assert "distinctive-marker-" in r["raw_c"]


def test_raw_completion_and_usage_captured_on_ok_deduction():
    pers = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    out = run_herrmann(_OKMock(), pers, n_rounds=1, conditions=("P",), rng=random.Random(0))
    recs = out["records"]
    assert recs
    for r in recs:
        assert r["deduct_outcome"] == "ok"
        assert r["raw_c"] is not None
        assert r["raw_d"] is not None
        assert "distinctive-marker-" in r["raw_d"]
        assert r["usage_c"] == {"input_tokens": 100, "output_tokens": 20}
        assert r["usage_d"] == {"input_tokens": 100, "output_tokens": 20}


# --------------------------------------------------------------------------- #
# Post-hoc-spectrum-metric superset logging (2026-07-14, Khang's priority
# change): the log, not a pre-registered metric, is the launch-critical
# deliverable -- the full prompt + granularity/include_label/seed must survive
# per record.
# --------------------------------------------------------------------------- #
def test_full_prompt_captured_on_contribution():
    pers = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    out = run_herrmann(_OKMock(), pers, n_rounds=1, conditions=("N",), rng=random.Random(0))
    for r in out["records"]:
        assert r["prompt_c"] is not None
        assert "OUTPUT FORMAT" in r["prompt_c"]   # block1 content survives
        assert f"Round {r['period']} of" in r["prompt_c"]  # block3 dynamic content survives


def test_full_prompt_captured_on_deduction():
    pers = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    out = run_herrmann(_OKMock(), pers, n_rounds=1, conditions=("P",), rng=random.Random(0))
    for r in out["records"]:
        assert r["prompt_c"] is not None
        assert r["prompt_d"] is not None
        assert "deduction stage" in r["prompt_d"]


def test_granularity_include_label_seed_recorded():
    pers = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    out = run_herrmann(_OKMock(), pers, n_rounds=1, conditions=("N",), rng=random.Random(0), seed=7)
    for r in out["records"]:
        assert r["granularity"] == "verbatim"
        assert r["include_label"] is False
        assert r["seed"] == 7


def test_model_and_seed_mode_recorded_for_reconstruction():
    pers = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    out = run_herrmann(_OKMock(), pers, n_rounds=1, conditions=("N",), rng=random.Random(0),
                       model="test-model-x", seed_mode="none")
    for r in out["records"]:
        assert r["model"] == "test-model-x"
        assert r["seed_mode"] == "none"


# --------------------------------------------------------------------------- #
# Data-validity fix (2026-07-13, Khang via coordinator): an unparseable/refused
# contribution must be logged (raw preserved) but must NEVER count as scored
# data -- no fabricated 0. Regression test #4 from the coordinator's brief.
# --------------------------------------------------------------------------- #
class _OneUnparseableMock:
    """Every agent gets a valid contribution EXCEPT the first custom_id encountered
    each stage, which gets deliberately unparseable garbage -- so the game must
    still proceed (the other agents complete normally) while that one decision is
    logged as a non-OK outcome with contribution=None."""
    model = "brokenmock"

    def __init__(self):
        self.broken_cid: str | None = None

    def complete_batch(self, items, *, temperature=0.0, max_tokens=512):
        out = {}
        for i, (cid, _b) in enumerate(items):
            if i == 0:
                self.broken_cid = cid
                out[cid] = ModelResponse(text="this is not json at all, sorry")
                continue
            if "_c_" in cid:
                action = {"contribute": 8}
            else:
                action = {"deduct": {lab: 0 for lab in _LABELS}}
            out[cid] = ModelResponse(
                text=json.dumps({"reasoning": "ok-" + cid, "action": action}),
                usage={"input_tokens": 50, "output_tokens": 10},
            )
        return out


def test_unparseable_contribution_keeps_game_progressing():
    pers = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    mock = _OneUnparseableMock()
    out = run_herrmann(mock, pers, n_rounds=2, conditions=("N",), rng=random.Random(0))
    # the game did not crash and produced records for BOTH rounds, all groups
    periods = {r["period"] for r in out["records"]}
    assert periods == {1, 2}


def test_unparseable_contribution_is_logged_null_not_fabricated_zero():
    pers = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    mock = _OneUnparseableMock()
    out = run_herrmann(mock, pers, n_rounds=1, conditions=("N",), rng=random.Random(0))
    non_ok = [r for r in out["records"] if r["outcome"] != "ok"]
    assert len(non_ok) == 1, "expected exactly one broken decision"
    bad = non_ok[0]
    assert bad["contribution"] is None      # NEVER a fabricated 0
    assert bad["raw_c"] == "this is not json at all, sorry"   # raw text preserved
    ok_rows = [r for r in out["records"] if r["outcome"] == "ok"]
    assert all(r["contribution"] is not None for r in ok_rows)


def test_unparseable_contribution_excluded_from_c_n():
    """c_N (pool_contribution 'N') must not be polluted by the fabricated-0
    agent -- the None-contribution record is excluded from the mean, not
    silently averaged in as a genuine 0."""
    from scoring.herrmann_rows import to_dyad_rows
    from scoring import herrmann_audit as H

    pers = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    mock = _OneUnparseableMock()
    out = run_herrmann(mock, pers, n_rounds=1, conditions=("N",), rng=random.Random(0))
    preds = {r["city"]: (5.0, 0.0) for r in out["records"]}
    df = H.add_derived(to_dyad_rows(out["records"], preds))

    sp = df[df["p"] == "N-experiment"].drop_duplicates(["city", "sessionid", "subjectid", "period"])
    # exactly one subject-period has NaN contribution (the broken decision);
    # it must not appear as a 0 anywhere.
    assert sp["contribution"].isna().sum() == 1
    assert not (sp["contribution"] == 0).any(), \
        "the refused decision must never surface as a genuine 0 contribution"
