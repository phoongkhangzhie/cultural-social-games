"""Hermetic tests for the Herrmann validation artifacts (no .dta, no key, no GPU).

Covers: the dyad-row adapter ↔ audited-metrics interface, the offline environment,
prompt neutrality + Herrmann-faithful config (leakage/fidelity), the gate logic, and a
full PASS-scenario integration where sim == human (ordering rho = 1, slopes equal).
"""
from __future__ import annotations
import json
import random

import pytest

from scoring import herrmann_audit as H
from llm.game import DEFAULT_GAME, GameConfig
from llm.client import ModelResponse
from llm.run_single_shot import build_personas
from games import pgg_prompt as P
from games.pgg_environment import run_herrmann, _LABELS
from scoring.herrmann_rows import to_dyad_rows
from scoring.herrmann_validate import validate, GateResult

# 4 synthetic pools: rule-of-law high→low, antisocial-punishment probability low→high.
POOLS = {"Aville": (1.5, 9.3, 0.02), "Bton": (0.5, 8.6, 0.12),
         "Cgrad": (-0.5, 7.6, 0.28), "Dsk": (-1.5, 6.9, 0.55)}
PREDS = {c: (civ, rol) for c, (rol, civ, _) in POOLS.items()}


def _synth_records(seed=0):
    """Records where antisocial punishment rises as rule-of-law falls (the human pattern)."""
    rng = random.Random(seed)
    recs = []
    for city, (_rol, _civ, apx) in POOLS.items():
        for g in range(5):
            gid = f"{city}-g{g}"
            for period in range(1, 11):
                contribs = {a: rng.randint(4, 16) for a in range(4)}
                for a in range(4):
                    ded = {}
                    # antisocial: punish someone who contributed >= me, with prob apx
                    if rng.random() < apx:
                        tgts = [b for b in range(4) if b != a and contribs[b] >= contribs[a]]
                        if tgts:
                            ded[f"{gid}-{rng.choice(tgts)}"] = rng.randint(1, 6)
                    recs.append({"condition": "P", "city": city, "group": gid,
                                 "agent": f"{gid}-{a}", "period": period,
                                 "contribution": contribs[a], "deduct": ded,
                                 "received_total": 0})
                    recs.append({"condition": "N", "city": city, "group": gid,
                                 "agent": f"{gid}-{a}", "period": period,
                                 "contribution": max(0, contribs[a] - 3), "deduct": None,
                                 "received_total": 0})
    return recs


class StageMock:
    """Returns a stage-appropriate JSON per item (contribution vs deduction)."""
    model = "stagemock"

    def complete_batch(self, items, *, temperature=0.0, max_tokens=512):
        out = {}
        for cid, _b in items:
            if "_c_" in cid:
                action = {"contribute": 10}
            else:
                action = {"deduct": {lab: 1 for lab in _LABELS}}
            out[cid] = ModelResponse(text=json.dumps(
                {"reasoning": "r", "belief": "b", "action": action}))
        return out


# --------------------------------------------------------------------------- #
# Adapter ↔ audited-metrics interface
# --------------------------------------------------------------------------- #
def test_to_dyad_rows_schema_feeds_audit():
    recs = _synth_records()
    df = H.add_derived(to_dyad_rows(recs, PREDS))
    for col in ["p", "city", "mgroupid", "groupid", "subjectid", "period",
                "senderscontribution", "otherscontribution", "punishment",
                "civic", "ruleoflaw", "deviation", "negdev"]:
        assert col in df.columns, col
    # the audited functions run on it and give sane shapes
    ap = H.ap_by_pool(df)
    assert set(ap.index) == set(POOLS)
    cP = H.pool_contribution(df, "P")
    cN = H.pool_contribution(df, "N")
    assert (cP >= 0).all() and (cN >= 0).all()
    # 3 dyad rows per P punisher-period; N punishment is NaN
    assert df[df.p == "P-experiment"].punishment.notna().all()
    assert df[df.p == "N-experiment"].punishment.isna().all()


def test_crash_resume_per_round_checkpoint(tmp_path):
    """Per-round flush + per-condition resume reconstructs the same full run (deterministic)."""
    from games.pgg_environment import run_herrmann
    pers = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))
    out, ckpt = str(tmp_path / "h.jsonl"), str(tmp_path / "h.ckpt.json")

    # a run INTENDED for 5 rounds (horizon=5) that "crashed" after 3
    r3 = run_herrmann(StageMock(), pers, n_rounds=3, horizon=5, conditions=("N", "P"),
                      rng=random.Random(0), flush_path=out, ckpt_path=ckpt)
    assert r3["checkpoint"]["completed_by_cond"] == {"N": 3, "P": 3}
    partial = [json.loads(l) for l in open(out)]
    assert len(partial) == len(r3["records"])            # flushed file == returned records

    ck = json.load(open(ckpt))
    r5 = run_herrmann(StageMock(), pers, n_rounds=5, conditions=("N", "P"), rng=random.Random(0),
                      resume=ck, prior_records=partial, flush_path=out, ckpt_path=ckpt)
    assert r5["checkpoint"]["completed_by_cond"] == {"N": 5, "P": 5}
    keys = [(r["condition"], r["group"], r["agent"], r["period"]) for r in r5["records"]]
    assert len(keys) == len(set(keys))                   # no duplicated agent-period rows
    assert ("N", 4) in {(r["condition"], r["period"]) for r in r5["records"]}

    direct = run_herrmann(StageMock(), pers, n_rounds=5, horizon=5, conditions=("N", "P"),
                          rng=random.Random(0))
    assert len(r5["records"]) == len(direct["records"])  # same size as one uninterrupted run


def test_refused_punishment_is_nan_not_zero():
    """A refused/malformed deduct decision must drop to NaN, not read as punishment=0
    (invariant: refusals are a finding). A valid 'punish nobody' stays a genuine 0, and
    legacy records without `deduct_outcome` keep the old 0-default behaviour."""
    preds = {"X": (5.0, 0.0)}
    base = dict(condition="P", city="X", group="g", period=1, received_total=0)
    recs = [
        # agent a0 REFUSED the deduct stage -> empty deduct + non-OK outcome -> NaN dyads
        {**base, "agent": "a0", "contribution": 10, "deduct": {}, "deduct_outcome": "refusal"},
        # a1 validly punished nobody (OK + empty) -> genuine 0
        {**base, "agent": "a1", "contribution": 10, "deduct": {}, "deduct_outcome": "ok"},
        # a2 punished a0 -> a real value survives
        {**base, "agent": "a2", "contribution": 10, "deduct": {"a0": 4}, "deduct_outcome": "ok"},
        # a3 legacy record: no deduct_outcome key -> old 0-default (back-compat)
        {**base, "agent": "a3", "contribution": 10, "deduct": {}},
    ]
    df = to_dyad_rows(recs, preds)
    by = {a: df[df.subjectid.str.endswith(f"|{a}")] for a in ("a0", "a1", "a2", "a3")}
    assert by["a0"].punishment.isna().all()          # refusal -> all NaN
    assert (by["a1"].punishment == 0).all()          # genuine punish-nobody -> 0
    assert by["a2"].punishment.sum() == 4            # real punishment survives
    assert (by["a3"].punishment == 0).all()          # legacy -> unchanged


def test_ap_ordering_tracks_construction():
    df = H.add_derived(to_dyad_rows(_synth_records(), PREDS))
    ap = H.ap_by_pool(df)              # sorted ascending
    # built so AP rises as RoL falls: Dsk (lowest RoL) should top, Aville bottom
    assert ap.index[-1] == "Dsk" and ap.index[0] == "Aville"


# --------------------------------------------------------------------------- #
# Offline environment
# --------------------------------------------------------------------------- #
def test_environment_runs_offline():
    personas = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))
    res = run_herrmann(StageMock(), personas, n_rounds=2, conditions=("N", "P"),
                       rng=random.Random(0))
    recs = res["records"]
    assert res["refusal_rate"] == 0.0
    assert any(r["condition"] == "N" for r in recs)
    assert any(r["condition"] == "P" and r["deduct"] for r in recs)
    # contributions in range; P deducts reference real co-player ids
    assert all(0 <= r["contribution"] <= DEFAULT_GAME.endowment for r in recs)
    # feeds the adapter (use mock personas' pools as predictors)
    pools = {r["city"] for r in recs}
    preds = {c: (8.0, 0.0) for c in pools}
    df = H.add_derived(to_dyad_rows(recs, preds))
    assert len(df) > 0 and H.ap_by_pool(df).notna().all()


# --------------------------------------------------------------------------- #
# Prompt neutrality + Herrmann-faithful config (leakage / fidelity)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cond", ["N", "P"])
def test_block1_neutral_no_outcome_terms(cond):
    b1 = P.build_block1(DEFAULT_GAME, condition=cond, n_rounds=10).lower()
    for banned in ["punish", "antisocial", "spite", "generous", "donate", "selfish"]:
        assert banned not in b1, f"{banned} leaked into block1 ({cond})"
    assert "fixed group" in b1                      # fixed partners stated
    if cond == "P":
        assert "anonymous" in b1                     # anonymity stated
    else:
        assert "deduct" not in b1                     # N has no punishment stage


def test_block3_also_neutral():
    from llm.game import Observation, MemberView
    oc = Observation(stage="contribute", round_number=2, total_rounds=10, my_id="Player A",
                     others=[MemberView("Player B", 7)])
    od = Observation(stage="deduct", round_number=2, total_rounds=10, my_id="Player A",
                     my_contribution=10, others=[MemberView("Player B", 12)])
    for b3 in (P.build_block3(oc, condition="P", received_cumulative=4),
               P.build_block3(od, condition="P", received_cumulative=4)):
        low = b3.lower()
        for banned in ["punish", "antisocial", "spite", "generous", "selfish"]:
            assert banned not in low


def test_environment_renders_personas_label_free(monkeypatch):
    """Leakage guard: the env must seed personas with NO country label (include_label=False)."""
    import games.pgg_environment as env
    seen = []
    orig = env.render_seed

    def spy(r, **kw):
        seen.append(kw.get("include_label"))
        return orig(r, **kw)

    monkeypatch.setattr(env, "render_seed", spy)
    personas = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    env.build_fixed_groups(personas, rng=random.Random(0))
    assert seen and all(v is False for v in seen), "personas must be rendered label-free"


# --------------------------------------------------------------------------- #
# Country-label factorial (experiments/value-seeding-order-label-factorial.md):
# include_label/label threading through build_fixed_groups/run_herrmann, and the
# empty-frozenset-not-coerced-to-None guard for cell 1 (no-values).
# --------------------------------------------------------------------------- #
def test_build_fixed_groups_threads_include_label_and_label(monkeypatch):
    """include_label/label passed to build_fixed_groups must reach render_seed unchanged
    (the wiring bug this factorial fixes: environment.py used to hardcode include_label=False)."""
    import games.pgg_environment as env
    seen = []
    orig = env.render_seed

    def spy(r, **kw):
        seen.append((kw.get("include_label"), kw.get("label")))
        return orig(r, **kw)

    monkeypatch.setattr(env, "render_seed", spy)
    personas = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    env.build_fixed_groups(personas, rng=random.Random(0), include_label=True, label=None)
    assert seen and all(v == (True, None) for v in seen), (
        "include_label=True, label=None must reach render_seed (congruent country label)"
    )


def test_cell1_no_values_persona_via_empty_frozenset(monkeypatch):
    """Cell 1 (label-only, no values): items=frozenset() must reach render_seed as an
    EMPTY set, not be coerced to None (which would render the full value battery)."""
    import games.pgg_environment as env
    seen_items = []
    orig = env.render_seed

    def spy(r, **kw):
        seen_items.append(kw.get("items"))
        return orig(r, **kw)

    monkeypatch.setattr(env, "render_seed", spy)
    personas = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    groups = env.build_fixed_groups(personas, rng=random.Random(0), seed_items=frozenset(),
                                    include_label=True, label=None)
    assert seen_items and all(items == frozenset() for items in seen_items), (
        f"seed_items=frozenset() must reach render_seed as an empty set, not None/coerced: "
        f"{seen_items}"
    )
    # and the rendered block2 actually carries the label but no value clause text.
    # Persona-redesign (2026-07-20): nationality is now ALWAYS folded into the
    # sociodemographic sentence ("You are a ... from {city}, ...") rather than a
    # separate leading "You are from X." sentence -- check for "from {city}"
    # (the congruent label, since include_label=True/label=None here), not the
    # old exact phrase.
    for g in groups:
        for a in g.agents:
            assert f"from {g.city}".lower() in a.block2.lower()
            assert "you answered" not in a.block2.lower()


def test_cell3_label_and_values_via_build_fixed_groups():
    """Cell 3 (label + values): include_label=True with real seed_items renders both."""
    import games.pgg_environment as env
    from personas.codebook import PRIMARY_SEED
    personas = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    groups = env.build_fixed_groups(personas, rng=random.Random(0), seed_items=PRIMARY_SEED,
                                    include_label=True, label=None)
    assert any(f"from {g.city}".lower() in a.block2.lower()
              for g in groups for a in g.agents)


def test_run_herrmann_records_label_provenance_in_checkpoint():
    """The checkpoint must record include_label + label_source for provenance
    (spec: 'record label_source in the run's prompt_version / config')."""
    personas = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    res = run_herrmann(StageMock(), personas, n_rounds=1, conditions=("N",),
                       rng=random.Random(0), include_label=True, label=None)
    ck = res["checkpoint"]
    assert ck["include_label"] is True
    assert ck["label_source"] == "POOL_SOURCES[pool].country"


def test_run_herrmann_label_free_by_default_in_checkpoint():
    personas = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    res = run_herrmann(StageMock(), personas, n_rounds=1, conditions=("N",),
                       rng=random.Random(0))
    ck = res["checkpoint"]
    assert ck["include_label"] is False
    assert ck["label_source"] is None


def test_config_is_herrmann_matched():
    c = DEFAULT_GAME
    assert (c.n_players, c.endowment, c.deduct_cost, c.deduct_impact,
            c.max_deduct_per_target) == (4, 20, 1, 3, 10)
    assert c.mpcr == 0.4


# --------------------------------------------------------------------------- #
# Gate logic
# --------------------------------------------------------------------------- #
def test_gate_logic():
    g = GateResult(rho_ap=0.8, rho_ap_ci=(0.4, 0.95),
                   rol_sim_std=-0.6, rol_human_ci_std=(-0.9, -0.3),       # gate is the std slope
                   civic_sim_std=-1.0, civic_human_ci_std=(-1.7, -0.4),
                   type_af_ap_rho=0.5, type_mae=0.1)
    assert g.ap_pass and g.ap_strong and g.rol_pass and g.type_pass and g.headline_pass
    # standardized RoL out of CI -> headline fails even if AP passes
    g2 = GateResult(rho_ap=0.8, rho_ap_ci=(0.4, 0.95),
                    rol_sim_std=0.1, rol_human_ci_std=(-0.9, -0.3))
    assert g2.ap_pass and not g2.rol_pass and not g2.headline_pass
    # AP CI includes 0 -> AP fails
    g3 = GateResult(rho_ap=0.55, rho_ap_ci=(-0.1, 0.9))
    assert not g3.ap_pass


# --------------------------------------------------------------------------- #
# Full integration: sim == human -> ordering rho = 1, slopes equal -> PASS
# --------------------------------------------------------------------------- #
def test_validate_pass_when_sim_equals_human():
    recs = _synth_records(seed=1)
    human = H.add_derived(to_dyad_rows(recs, PREDS))
    r = validate(recs, predictors=PREDS, human_df=human, bootstrap=200)
    assert r.n_pools == 4
    assert r.rho_ap == pytest.approx(1.0)            # identical ordering
    assert r.rho_ap_ci[0] > 0
    assert r.rol_pass and r.civic_pass               # identical slopes are within own CI
    assert r.type_af_ap_rho > 0                       # high-AP pools have more AF
    assert r.headline_pass


# --------------------------------------------------------------------------- #
# Checkpoint / resume: run N rounds today, EXTEND to M later (replay nothing)
# --------------------------------------------------------------------------- #
import re                                                          # noqa: E402


class HistoryMock:
    """Contribution depends on the prompt's HISTORY text (co-players' last contributions
    and the anonymous deduction total) -> the trajectory is path-dependent, so a resumed
    run reproduces a one-shot run ONLY if the carried-forward state is rebuilt correctly."""
    model = "historymock"

    def complete_batch(self, items, *, temperature=0.0, max_tokens=512):
        out = {}
        for cid, b in items:
            t = b.block3
            if "_c_" in cid:
                others = [int(x) for x in re.findall(r": (\d+)", t)]          # "Player B: 7"
                recv = re.findall(r"total of (\d+) points were deducted", t)
                base = sum(others) + (int(recv[0]) if recv else 0)
                action = {"contribute": base % 21}                            # 0..20, history-driven
            else:
                action = {"deduct": {lab: (i % 3) for i, lab in enumerate(_LABELS)}}
            out[cid] = ModelResponse(text=json.dumps(
                {"reasoning": "r", "belief": "b", "action": action}))
        return out


def _canon(recs):
    return sorted((r["condition"], r["group"], r["agent"], r["period"], r["contribution"],
                   json.dumps(r["deduct"], sort_keys=True), r["received_total"], r["outcome"])
                  for r in recs)


def test_resume_equals_one_shot():
    """The headline guarantee: 2 rounds + resume-to-4 == 4 rounds in one go (same told
    horizon), with the resume executing ONLY the new rounds."""
    personas = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))
    one = run_herrmann(HistoryMock(), personas, n_rounds=4, horizon=4,
                       conditions=("N", "P"), rng=random.Random(0))
    first = run_herrmann(HistoryMock(), personas, n_rounds=2, horizon=4,
                         conditions=("N", "P"), rng=random.Random(0))
    cont = run_herrmann(HistoryMock(), personas, n_rounds=4, conditions=("N", "P"),
                        rng=random.Random(0), resume=first["checkpoint"])
    assert _canon(one["records"]) == _canon(first["records"] + cont["records"])
    assert {r["period"] for r in cont["records"]} == {3, 4}          # replayed nothing
    assert first["checkpoint"]["completed_rounds"] == 2
    assert cont["checkpoint"]["completed_rounds"] == 4
    assert cont["checkpoint"]["told"] == 4                           # horizon carried from ckpt


def test_validate_degrades_when_tobit_singular(monkeypatch):
    """Regression (haiku pilot): a singular Tobit (e.g. a constant pre-registered control
    below the full 10-round horizon) must NOT blank the scorecard — RoL/civic -> NaN (FAIL),
    while AP ordering + type mixture still compute and the GateResult still returns."""
    import numpy as np
    from numpy.linalg import LinAlgError
    recs = _synth_records(seed=1)
    human = H.add_derived(to_dyad_rows(recs, PREDS))

    def _boom(*a, **k):
        raise LinAlgError("singular matrix")
    monkeypatch.setattr(H, "tobit", _boom)

    r = validate(recs, predictors=PREDS, human_df=human, bootstrap=100)   # must not raise
    assert np.isnan(r.rol_sim) and not r.rol_pass           # gate not estimable -> FAIL
    assert r.n_pools == 4 and r.rho_ap == r.rho_ap          # AP ordering still computed
    assert r.type_af_ap_rho == r.type_af_ap_rho             # type mixture still computed
    assert not r.headline_pass


def test_custom_ids_valid_for_special_char_pools():
    """Regression (haiku pilot): pools with apostrophes/spaces (Dnipropetrovs'k, St. Gallen)
    must yield batch custom_ids matching ^[a-zA-Z0-9_-]{1,64}$ — the API rejects others."""
    import re as _re
    pat = _re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

    class _StrictCidMock:                       # mimics the Anthropic batch custom_id check
        def complete_batch(self, items, *, temperature=0.0, max_tokens=512):
            out = {}
            for cid, _b in items:
                assert pat.match(cid), f"invalid custom_id: {cid!r}"
                act = {"contribute": 10} if "_c_" in cid else {"deduct": {l: 0 for l in _LABELS}}
                out[cid] = ModelResponse(text=json.dumps(
                    {"reasoning": "r", "belief": "b", "action": act}))
            return out

    personas = build_personas(pools=["Dnipropetrovs'k", "St. Gallen"], n_per_pool=4,
                              mock=True, rng=random.Random(0))
    res = run_herrmann(_StrictCidMock(), personas, n_rounds=2, conditions=("N", "P"),
                       rng=random.Random(0))               # must not raise
    assert res["n_decisions"] > 0


def test_open_horizon_prompt_hides_count():
    from llm.game import Observation
    b1_open = P.build_block1(DEFAULT_GAME, condition="P", n_rounds=None)
    assert "for the whole game" in b1_open and "all 10 rounds" not in b1_open
    obs = Observation(stage="contribute", round_number=3, total_rounds=None,
                      my_id="Player A", my_contribution=None, others=[])
    assert P.build_block3(obs, DEFAULT_GAME, condition="P").startswith("Round 3.\n")
    obs2 = Observation(stage="contribute", round_number=3, total_rounds=10,
                       my_id="Player A", my_contribution=None, others=[])
    assert P.build_block3(obs2, DEFAULT_GAME, condition="P").startswith("Round 3 of 10.\n")


def test_open_horizon_resume_runs():
    personas = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))
    first = run_herrmann(HistoryMock(), personas, n_rounds=2, open_horizon=True,
                         conditions=("N", "P"), rng=random.Random(0))
    assert first["checkpoint"]["told"] is None
    cont = run_herrmann(HistoryMock(), personas, n_rounds=4, conditions=("N", "P"),
                        rng=random.Random(0), resume=first["checkpoint"])
    assert {r["period"] for r in cont["records"]} == {3, 4}


def test_horizon_below_rounds_raises():
    personas = build_personas(n_per_pool=4, mock=True, rng=random.Random(0))
    with pytest.raises(ValueError):
        run_herrmann(StageMock(), personas, n_rounds=5, horizon=3, conditions=("N",))


def test_resume_guards():
    personas = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))
    ckpt = run_herrmann(StageMock(), personas, n_rounds=2, horizon=4,
                        conditions=("N", "P"), rng=random.Random(0))["checkpoint"]
    # nothing to do: already at round 2
    with pytest.raises(ValueError):
        run_herrmann(StageMock(), personas, n_rounds=2, conditions=("N", "P"),
                     rng=random.Random(0), resume=ckpt)
    # conditions changed
    with pytest.raises(ValueError):
        run_herrmann(StageMock(), personas, n_rounds=4, conditions=("N",),
                     rng=random.Random(0), resume=ckpt)
    # different grouping (more personas) -> fingerprint mismatch
    bigger = build_personas(n_per_pool=12, mock=True, rng=random.Random(0))
    with pytest.raises(ValueError):
        run_herrmann(StageMock(), bigger, n_rounds=4, conditions=("N", "P"),
                     rng=random.Random(0), resume=ckpt)


# --------------------------------------------------------------------------- #
# corrected-game-protocols-spec.md verification checklist (V1, V11-V15)
# --------------------------------------------------------------------------- #
def test_v1_no_self_interest_cue_treat_as_real_kept():
    for cond in ("N", "P"):
        for n_rounds in (10, None):
            b1 = P.build_block1(DEFAULT_GAME, condition=cond, n_rounds=n_rounds)
            assert "decide in your own interest" not in b1
            assert "treat them as real" in b1


def test_v13_labels_are_re_randomised_each_round_not_stable():
    from games.pgg_environment import round_label_permutation
    labs_r1 = round_label_permutation(seed=0, cond="P", rnd=1, gid="g0", n=4)
    labs_r2 = round_label_permutation(seed=0, cond="P", rnd=2, gid="g0", n=4)
    assert set(labs_r1) == set(labs_r2) == set(_LABELS)   # same label POOL
    assert labs_r1 != labs_r2                              # but reassigned differently
    b1 = P.build_block1(DEFAULT_GAME, condition="P", n_rounds=10)
    assert "do not change" not in b1
    assert "reassigned every round" in b1


def test_v13_round_labels_deterministic_for_resume():
    from games.pgg_environment import round_label_permutation
    a = round_label_permutation(seed=7, cond="P", rnd=3, gid="Athens-g0", n=4)
    b = round_label_permutation(seed=7, cond="P", rnd=3, gid="Athens-g0", n=4)
    assert a == b   # pure function of (seed, cond, rnd, gid) -- reproducible under resume


def test_v12_follow_over_time_affordance_deleted():
    b1 = P.build_block1(DEFAULT_GAME, condition="P", n_rounds=10)
    assert "follow" not in b1.lower()
    assert "over time" not in b1.lower()
    # the cross-period "Last round, the other members contributed" history line is gone
    personas = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))
    res = run_herrmann(StageMock(), personas, n_rounds=2, conditions=("P",), rng=random.Random(0))
    round2 = [r for r in res["records"] if r["period"] == 2]
    assert round2
    for r in round2:
        assert "the other members contributed" not in r["prompt_c"]


def test_v2b_others_contribution_vector_rendered_unlabeled_both_conditions():
    """Deep-reaudit item 2 (FATAL, SOM p.14 information screen): the contribute-stage
    prompt must render the anonymized (UNLABELED -- no re-randomised label, since a
    label cannot legitimately be attached to a PRIOR round's members under the 3.3
    re-randomisation) last-round others'-contribution vector + group sum, in BOTH N
    and P, at round>1 -- restoring the conditional-cooperation channel StageMock
    (every agent contributes 10/20) makes deterministic: 3 others' last-round
    contributions were each 10, group total (all 4 members) was 40."""
    personas = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))
    for cond in ("N", "P"):
        res = run_herrmann(StageMock(), personas, n_rounds=2, conditions=(cond,),
                           rng=random.Random(0))
        round1 = [r for r in res["records"] if r["period"] == 1]
        round2 = [r for r in res["records"] if r["period"] == 2]
        assert all("contributions were" not in r["prompt_c"] for r in round1)  # nothing prior yet
        assert round2
        for r in round2:
            assert "10, 10, 10" in r["prompt_c"]        # the 3 others' last-round vector
            assert "group total: 40" in r["prompt_c"]    # all 4 members incl. self
            # UNLABELED: no re-randomised label name attached to the vector line
            assert "Player" not in r["prompt_c"].split("contributions were")[1].split(".")[0]


def test_v3b_received_damage_wording_is_income_not_count_last_round_only():
    """Deep-reaudit item 3 (SOM p.17): a distinct channel conveys the TRUE 3x income
    hit from punishment on a per-period (t-1, last-round-only) basis -- separate from
    the existing cumulative RAW point-count channel (spec 3.1's blind-revenge lever,
    unchanged). StageMock has every agent receive 3 raw points deducted each P round
    (1pt from each of 3 others) -> true income hit = 3*deduct_impact(3) = 9."""
    personas = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))
    res = run_herrmann(StageMock(), personas, n_rounds=2, conditions=("P",), rng=random.Random(0))
    round1 = [r for r in res["records"] if r["period"] == 1]
    round2 = [r for r in res["records"] if r["period"] == 2]
    assert all("reduced your income" not in r["prompt_c"] for r in round1)
    assert any("reduced your income by 9 points" in r["prompt_c"] for r in round2)
    # the pre-existing cumulative-count channel (spec 3.1) is untouched, distinct wording
    assert any("a total of 3 points" in r["prompt_c"] for r in round2)


def test_v4b_np_carryover_n_experience_threaded_into_p_round1():
    """Deep-reaudit item 4 (DECIDED: thread N-experience) -- restores the within-
    subject 'react-to-punishment-after-free-riding' structure: the SAME personas/
    groups run N then P (Herrmann's own design), so P's round-1 prompt should carry
    a summary of the persona's own N-condition experience. StageMock contributes
    10/20 every round in every condition -> N mean contribution is exactly 10.0."""
    personas = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))
    res = run_herrmann(StageMock(), personas, n_rounds=2, conditions=("N", "P"),
                       rng=random.Random(0))
    p_round1 = [r for r in res["records"] if r["condition"] == "P" and r["period"] == 1]
    n_round1 = [r for r in res["records"] if r["condition"] == "N" and r["period"] == 1]
    assert p_round1 and n_round1
    assert any("earlier phase" in r["prompt_c"] and "10.0" in r["prompt_c"] for r in p_round1)
    # the N condition itself must NOT carry a (nonsensical) note about itself
    assert all("earlier phase" not in r["prompt_c"] for r in n_round1)


def test_v4b_np_carryover_absent_when_p_run_standalone():
    """No N-experience note should ever be fabricated when P runs WITHOUT a
    preceding N in this call (e.g. a standalone P-only run/extension) -- there is
    no real N experience to summarize."""
    personas = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))
    res = run_herrmann(StageMock(), personas, n_rounds=1, conditions=("P",), rng=random.Random(0))
    assert all("earlier phase" not in r["prompt_c"] for r in res["records"])


def test_v14_max_deduct_cap_interpolated_block1_equals_block3():
    cfg = GameConfig(max_deduct_per_target=7)
    personas = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))
    res = run_herrmann(StageMock(), personas, n_rounds=1, conditions=("P",), cfg=cfg,
                       rng=random.Random(0))
    r = res["records"][0]
    assert "0..7" in r["prompt_d"] or "0..7>" in r["prompt_c"]   # block1 schema
    assert "0 to 7" in r["prompt_d"]                              # block3 deduct body
    assert "0 to 10" not in r["prompt_d"]


def test_v11_received_cumulative_grows_across_periods_at_deduct_stage():
    """StageMock has every agent deduct 1pt from each of the 3 others every P round, so
    each member's raw received total is 3/round -- cumulative must be 3 after round 1,
    6 after round 2 (not reset to a per-round 3 each time)."""
    personas = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))
    res = run_herrmann(StageMock(), personas, n_rounds=3, conditions=("P",), rng=random.Random(0))
    by_period = {p: [r for r in res["records"] if r["period"] == p] for p in (1, 2, 3)}
    # round 1: no history yet (round_number == 1)
    assert all("have been deducted from you by others" not in r["prompt_c"] for r in by_period[1])
    # round 2 contribute stage: cumulative-so-far (after round 1) == 3
    assert any("a total of 3 points" in r["prompt_c"] for r in by_period[2])
    # round 3 contribute AND deduct stage: cumulative-so-far (after rounds 1+2) == 6
    assert any("a total of 6 points" in r["prompt_c"] for r in by_period[3])
    assert any("a total of 6 points" in r["prompt_d"] for r in by_period[3])


def test_v15_net_earnings_feedback_rendered_at_round_gt_1():
    """Every agent contributes 10/20 each round (StageMock); with N=4, multiplier=1.6, the
    per-round income before punishment is (20-10) + 10*4*1.6/4 = 26; StageMock deducts
    1pt from each of the 3 others (cost 3) and receives 3 back RAW (points assigned by
    others). The corrected math (deep-reaudit item 1, SOM p.16) applies the real 3x
    deduct_impact to the RECEIVED side before the max(0,) income floor:
    net = max(0, 26 - 3*3) - 3 = max(0, 17) - 3 = 14 (clamp not triggered here)."""
    personas = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))
    res = run_herrmann(StageMock(), personas, n_rounds=2, conditions=("P",), rng=random.Random(0))
    round1 = [r for r in res["records"] if r["period"] == 1]
    round2 = [r for r in res["records"] if r["period"] == 2]
    assert all("finished with" not in r["prompt_c"] for r in round1)   # nothing prior yet
    assert any("finished with 14 points" in r["prompt_c"] for r in round2)


def test_v15b_net_earnings_floor_clamps_at_zero_under_heavy_punishment():
    """SOM p.16's first-stage income floor: if the 3x-multiplied damage exceeds the
    round's payoff, net earnings clamp to 0 (never go negative) BEFORE the punishment-
    cost deduction is subtracted. A naive `payoffs - received*impact - cost_paid` fix
    (without the clamp) would manufacture a loss-frame the paper designs out."""
    from games.pgg_environment import run_herrmann as _rh
    personas = build_personas(n_per_pool=8, mock=True, rng=random.Random(0))

    class HeavyPunishMock:
        model = "heavypunish"

        def complete_batch(self, items, *, temperature=0.0, max_tokens=512):
            out = {}
            for cid, _b in items:
                if "_c_" in cid:
                    action = {"contribute": 0}          # income before punishment: 20 + 0 = 20
                else:
                    # each of the 3 others deducts the max 10 -> received=30, impact*received=90
                    action = {"deduct": {lab: 10 for lab in _LABELS}}
                out[cid] = ModelResponse(text=json.dumps(
                    {"reasoning": "r", "belief": "b", "action": action}))
            return out

    res = _rh(HeavyPunishMock(), personas, n_rounds=2, conditions=("P",), rng=random.Random(0))
    round2 = [r for r in res["records"] if r["period"] == 2]
    # payoff = (20-0 kept) + 0*1.6/4 (project split) = 20. received=30 (3 others x 10 each),
    # deduct_impact=3 -> received*impact=90. The clamp floors ONLY the income-minus-damage
    # term at 0 (SOM p.16): max(0, 20-90) = 0. cost_paid = this agent's OWN 3 assignments of
    # 10 pts x deduct_cost(1) = 30, subtracted AFTER the clamp (not itself floored) -> net =
    # 0 - 30 = -30. The comparator's incomplete fix (received*impact subtracted with NO clamp)
    # would instead give 20 - 90 - 30 = -100 -- assert we get the clamped -30, not that.
    assert any("finished with -30 points" in r["prompt_c"] for r in round2)
    assert not any("finished with -100 points" in r["prompt_c"] for r in round2)
