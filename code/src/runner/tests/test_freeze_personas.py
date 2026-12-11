"""Tests for runner.freeze (persona-redesign frozen list, hermetic)."""
from __future__ import annotations

import json
import os
import random

from personas.respondent import Respondent
from personas.sampling import national

from runner.freeze import (
    _fingerprint, _respondent_fingerprint, load_thin_sweep_fingerprints,
    eligible_for_rich_formula, freeze_unit, summarize_reports, FreezeReport,
    MIN_IW_ITEMS_PRESENT, _resolve_repo_relative, _REPO_ROOT,
)


def _rich_respondent(society, i, *, iw_complete=True) -> Respondent:
    values = {"generalized_trust": 1 + i % 2, "just_taxes": 1 + i % 10,
             "just_benefits": 1 + i % 10, "just_fare": 1 + i % 10, "just_bribe": 1 + i % 10,
             "trust_family": 1 + i % 4, "trust_neighborhood": 1 + i % 4,
             "trust_known": 1 + i % 4, "trust_strangers": 1 + i % 4,
             "trust_other_religion": 1 + i % 4, "trust_other_nationality": 1 + i % 4,
             "conf_police": 1 + i % 4, "conf_courts": 1 + i % 4}
    iw = {"importance_of_god": 1 + i % 10, "national_pride": 1 + i % 4,
         "just_abortion": 1 + i % 10, "child_obedience": i % 2,
         "child_religious_faith": i % 2, "child_independence": i % 2,
         "child_imagination": i % 2, "happiness": 1 + i % 4,
         "postmat_4": 1 + i % 3, "petition_signing": 1 + i % 3, "gender_jobs": 1 + i % 3}
    if not iw_complete:
        iw = dict(list(iw.items())[:3])   # only 3/11 -- ineligible
    return Respondent(society=society, respondent_id=f"{society}-{i}", wave="WVS7",
                      age=30 + i, sex="man" if i % 2 else "woman", education="higher",
                      values={**values, **iw})


def test_fingerprint_matches_identical_respondent_and_manifest_row():
    r = _rich_respondent("Testland", 1)
    manifest_row_demo = {"age": r.age, "sex": r.sex, "education": r.education, "town_size": r.town_size}
    manifest_row_values = dict(r.values)
    assert _fingerprint(manifest_row_demo, manifest_row_values) == _respondent_fingerprint(r)


def test_fingerprint_differs_for_different_respondent():
    r1 = _rich_respondent("Testland", 1)
    r2 = _rich_respondent("Testland", 2)
    assert _respondent_fingerprint(r1) != _respondent_fingerprint(r2)


def test_load_thin_sweep_fingerprints_from_real_manifest_shape(tmp_path):
    r = _rich_respondent("Testland", 1)
    row = {
        "persona_id": "Testland-0", "self_nation": "Testland", "wave": "WVS7",
        "respondent_key": None, "seed_item_set": "full", "granularity": "verbatim",
        "include_label": True, "value_items": dict(r.values),
        "demographics": {"age": r.age, "sex": r.sex, "education": r.education,
                        "town_size": r.town_size},
        "block2": "irrelevant", "block2_sha256": "irrelevant",
    }
    path = tmp_path / "herrmann_seed_manifest.jsonl"
    path.write_text(json.dumps(row) + "\n")
    fps = load_thin_sweep_fingerprints([str(path)])
    assert _respondent_fingerprint(r) in fps


def test_load_thin_sweep_fingerprints_missing_file_returns_empty_not_crash():
    assert load_thin_sweep_fingerprints(["/nonexistent/path.jsonl"]) == set()


def test_min_iw_items_present_tightened_to_12():
    """Operator-locked (2026-07-20): complete-case, all 12 IW universal-core
    value items required (the 11 IW_ITEMS + generalized_trust/A165) --
    symmetric with the renderer's 12 value clauses. Was 11 (which excluded
    generalized_trust from the completeness check), earlier 8 (available-case)."""
    assert MIN_IW_ITEMS_PRESENT == 12


def test_eligible_requires_min_iw_items_present():
    complete = _rich_respondent("X", 1, iw_complete=True)
    incomplete = _rich_respondent("X", 2, iw_complete=False)
    assert eligible_for_rich_formula(complete, predicate=national)
    assert not eligible_for_rich_formula(incomplete, predicate=national)


def test_eligible_requires_all_12_not_just_11_of_12():
    """A respondent with exactly 11/12 universal-core items must now be
    INELIGIBLE (complete-case at MIN_IW_ITEMS_PRESENT=12) -- under the old
    MIN=11 rule this respondent would have qualified."""
    r = _rich_respondent("X", 1, iw_complete=True)
    # drop exactly one of the 11 IW_ITEMS (keep 10 IW + generalized_trust = 11/12)
    from personas.codebook import IW_ITEMS
    dropped_key = next(k for k in r.values if k in IW_ITEMS)
    r.values.pop(dropped_key)
    assert not eligible_for_rich_formula(r, predicate=national)


def test_eligible_requires_generalized_trust_present():
    """The 12th universal-core item is generalized_trust (A165), which lives
    in the single r.values dict. A respondent with all 11 IW_ITEMS but no
    generalized_trust is 11/12 -> INELIGIBLE under MIN=12 (would have passed
    the old 11-gate, which excluded generalized_trust)."""
    r = _rich_respondent("X", 1, iw_complete=True)
    assert eligible_for_rich_formula(r, predicate=national)   # 12/12
    r.values.pop("generalized_trust")
    assert not eligible_for_rich_formula(r, predicate=national)   # now 11/12


def test_eligible_respects_the_games_own_predicate():
    r = Respondent(society="X", age=55, education="lower",
                   values={"generalized_trust": 1,   # the 12th universal-core item
                           **{k: 1 for k in ("importance_of_god", "national_pride",
                                             "just_abortion", "child_obedience",
                                             "child_religious_faith", "child_independence",
                                             "child_imagination", "happiness",
                                             "postmat_4", "petition_signing", "gender_jobs")}})
    from personas.sampling import student_like
    assert not eligible_for_rich_formula(r, predicate=student_like)   # too old, wrong education
    assert eligible_for_rich_formula(r, predicate=national)           # no stratum filter


def test_freeze_unit_prefers_thin_overlap_respondents_first():
    pool = [_rich_respondent("X", i) for i in range(10)]
    overlap_fps = {_respondent_fingerprint(pool[3]), _respondent_fingerprint(pool[7])}
    drawn, report = freeze_unit("X", pool, target_n=2, thin_fingerprints=overlap_fps,
                                rng=random.Random(0), predicate=national)
    assert len(drawn) == 2
    assert all(was_overlap for _, was_overlap in drawn)
    assert {r.respondent_id for r, _ in drawn} == {"X-3", "X-7"}
    assert report.n_from_thin_overlap == 2
    assert not report.fell_back_to_fresh


def test_freeze_unit_tops_up_shortfall_with_fresh_when_overlap_insufficient():
    pool = [_rich_respondent("X", i) for i in range(10)]
    overlap_fps = {_respondent_fingerprint(pool[3])}
    drawn, report = freeze_unit("X", pool, target_n=4, thin_fingerprints=overlap_fps,
                                rng=random.Random(0), predicate=national)
    assert len(drawn) == 4
    assert report.n_from_thin_overlap == 1
    assert sum(1 for _, ov in drawn if not ov) == 3
    assert report.n_oversampled == 0


def test_freeze_unit_oversamples_when_eligible_pool_too_small():
    pool = [_rich_respondent("X", i) for i in range(3)]
    drawn, report = freeze_unit("X", pool, target_n=10, thin_fingerprints=set(),
                                rng=random.Random(0), predicate=national)
    assert len(drawn) == 10
    assert report.n_oversampled == 7
    assert report.fell_back_to_fresh   # empty thin_fingerprints -> flagged


def test_freeze_unit_empty_pool_no_crash():
    drawn, report = freeze_unit("X", [], target_n=5, thin_fingerprints=set(),
                                rng=random.Random(0), predicate=national)
    assert drawn == []
    assert report.n_eligible == 0


# --------------------------------------------------------------------------- #
# _resolve_repo_relative (2026-07-20 CWD-relative-footgun fix)
# --------------------------------------------------------------------------- #
def test_resolve_repo_relative_resolves_a_relative_path_against_repo_root():
    resolved = _resolve_repo_relative("results/sweep-seed0-CLEAN")
    assert resolved == os.path.normpath(os.path.join(_REPO_ROOT, "results/sweep-seed0-CLEAN"))
    assert os.path.isabs(resolved)


def test_resolve_repo_relative_leaves_an_absolute_path_unchanged():
    assert _resolve_repo_relative("/tmp/some/abs/path") == "/tmp/some/abs/path"


def test_resolve_repo_relative_is_cwd_independent(monkeypatch, tmp_path):
    """The core bug this fixes: resolving the SAME relative path must give
    the SAME absolute answer regardless of the process's current working
    directory (before the fix, changing cwd silently changed which directory
    got globbed -- 0% overlap with no error)."""
    subdir = tmp_path / "some" / "unrelated" / "subdir"
    subdir.mkdir(parents=True)
    monkeypatch.chdir(subdir)
    resolved = _resolve_repo_relative("results/sweep-seed0-CLEAN")
    assert resolved == os.path.normpath(os.path.join(_REPO_ROOT, "results/sweep-seed0-CLEAN"))


def test_summarize_reports_computes_overlap_percent_and_surfaces_fallbacks():
    reports = [
        FreezeReport(unit="A", n_target=10, n_eligible=20, n_from_thin_overlap=8,
                    n_fresh_new=2, n_oversampled=0, fell_back_to_fresh=False),
        FreezeReport(unit="B", n_target=10, n_eligible=2, n_from_thin_overlap=0,
                    n_fresh_new=2, n_oversampled=8, fell_back_to_fresh=True),
    ]
    summary = summarize_reports(reports)
    assert summary["total_n"] == 20
    assert summary["total_overlap"] == 8
    assert summary["pct_overlap"] == 40.0
    assert summary["units_fell_back_to_fresh_sampling"] == ["B"]
    assert summary["units_oversampled"] == ["B"]
