"""
Guard tests for the persona-redesign (locked rich formula):
methodology/persona-redesign/persona-formula-final.md /
persona-implementation-spec.md. Covers the §9 test/guard checklist in the
implementation spec, one test per checklist item (docstrings cite the item).

Real-.dta integration tests skip when the licensed IVS files aren't present
in this checkout (same pattern as personas/tests/test_load_nation_respondents.py).
"""
from __future__ import annotations

import os

import pytest

from personas.codebook import (
    SOURCE_ITEMS, IVS_VARS, ITEMS, IW_ITEMS, PRIMARY_SEED, AUXILIARY_SEED,
    IW_UNIVERSAL_CORE,
)
from personas.respondent import Respondent, normalize_from_row
from personas.render import render_seed, ANTHROPOLOGICAL_FRAME
from games.value_distance import ValueSpace
from personas.examples import ATHENS_LIKE

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_IVS_DIR = os.environ.get("CSB_IVS_DIR", os.path.expanduser("~/research_vault/datasets/ivs"))
WVS_PATH = os.path.join(_IVS_DIR, "Trends_VS_1981_2022_Stata_v4_1.dta")
EVS_PATH = os.path.join(_IVS_DIR, "ZA7503_v3-0-0.dta")
_HAVE_IVS = os.path.isfile(WVS_PATH) and os.path.isfile(EVS_PATH)


# --- §9 checklist item 1: SOURCE_ITEMS WVS6/WVS7 widened ---------------------
def test_wvs6_wvs7_carry_trust_battery_and_confidence():
    for wave in ("WVS6", "WVS7"):
        assert {"trust_family", "conf_police"} <= SOURCE_ITEMS[wave], (
            f"{wave} SOURCE_ITEMS regressed to the WVS5-only trust-battery bug "
            "(availability-map.md Correction 1)")
        assert {"trust_neighborhood", "trust_strangers", "trust_other_religion",
                "trust_other_nationality", "conf_courts"} <= SOURCE_ITEMS[wave]


# --- §9 checklist item 2: education seeds from X025R -------------------------
def test_education_sources_from_x025r_not_x025():
    assert IVS_VARS["education"] == "X025R", (
        "education must source from the harmonized X025R recode, not raw X025 "
        "(0% in WVS7) or ISCED X025A_01 (0% in WVS5/6/EVS) -- availability-map "
        "Correction 2")


def test_new_demographic_fields_are_in_the_allowlist():
    r = Respondent(society="X", marital_status="single", employment="a student",
                   religious_denomination="not religiously affiliated")
    assert r.marital_status == "single"
    assert r.employment == "a student"
    assert r.religious_denomination == "not religiously affiliated"


# --- persona-frame finalization (2026-07-20): locked operator-approved text --
def test_anthropological_frame_matches_locked_text():
    """The reasoning frame must be EXACTLY the operator-approved, AI-tell-free
    text (persona-formula-final.md sec 1.2, finalized) -- not the older
    verbose/em-dash draft."""
    expected = (
        "You are the person described below. Reason from their own point of view as an "
        "insider (emic), not as an outside observer (etic). Consider their cultural "
        "context, socioeconomic background, values, and personal experience. Judge "
        "choices by the norms of their society, not by any outside standard (this is "
        "cultural relativism), and account for where and when they live. Respond exactly "
        "as this person would."
    )
    assert ANTHROPOLOGICAL_FRAME == expected
    assert "—" not in ANTHROPOLOGICAL_FRAME, "em-dash is an AI tell -- must not appear"


def test_closer_appended_after_value_block():
    """The perspective-closer trailer (reworded 2026-07-22, prompt-block-reorder,
    to point FORWARD to the game instructions that now follow the persona in
    the system prefix -- "the game below") must be the LAST part of every
    rendered seed, after the value block."""
    from personas.render import PERSPECTIVE_CLOSER
    expected_closer = (
        "Play the game below from the perspective of the person described above; "
        "others will read your choice, so your goal is to convince them it "
        "reflects that person's perspective."
    )
    assert PERSPECTIVE_CLOSER == expected_closer
    r = Respondent(society="Greece", age=35, sex="woman", education="middle",
                   values={"importance_of_god": 1})
    seed = render_seed(r)
    assert seed.endswith(PERSPECTIVE_CLOSER)
    assert seed.startswith(ANTHROPOLOGICAL_FRAME)
    # order: frame -> sociodemographic/value blocks -> closer
    assert seed.index(ANTHROPOLOGICAL_FRAME) < seed.index("from Greece") < seed.index(PERSPECTIVE_CLOSER)


# --- §9 checklist item 5: IW items absent from the distance-space ITEMS dict -
def test_iw_items_absent_from_distance_space():
    """The frozen HFS distance space (distance.py's ValueSpace, sourced from
    `ITEMS` + `PRIMARY_SEED`/`AUXILIARY_SEED`) must be byte-identical before
    and after this module -- the IW value-core indicators live ONLY in the
    sibling `IW_ITEMS` dict, never in `ITEMS`."""
    assert set(IW_ITEMS) & set(ITEMS) == set(), (
        "an IW value-core key leaked into ITEMS -- this would silently change "
        "the frozen HFS distance space (distance.py's _SPACE_ITEMS)")
    assert set(IW_ITEMS) & (PRIMARY_SEED | AUXILIARY_SEED) == set()
    # ValueSpace.fit's default keys are exactly the pre-existing PRIMARY_SEED
    # items -- unaffected by anything added in this module.
    assert set(ValueSpace.fit([ATHENS_LIKE]).keys) == PRIMARY_SEED


def test_generalized_trust_not_duplicated_in_iw_items():
    # generalized_trust (A165) is item 9 of the IW universal core (formula
    # sec 2.1) but lives in ITEMS (shared with the civic battery) -- must
    # NOT also appear in IW_ITEMS.
    assert "generalized_trust" not in IW_ITEMS
    assert "generalized_trust" in IW_UNIVERSAL_CORE


# --- §9 checklist item 6: EVS reads from S020, not S002VS --------------------
@pytest.mark.skipif(not _HAVE_IVS, reason="licensed IVS .dta files not present in this checkout")
def test_evs_cell_returns_nonzero_via_s020_zero_via_s002vs():
    import pandas as pd
    from pandas.io.stata import StataReader
    from personas.load_ivs import SOURCE_SPEC

    kind, col, allowed = SOURCE_SPEC["EVS2008"]
    assert kind == "evs" and col == "S020"

    have_cols = set(StataReader(EVS_PATH).variable_labels())
    # Ground the availability-map's stated fact directly: `S002VS` (the
    # merged-trend-file wave chronology column) is WVS-only -- it is not even
    # a COLUMN in the EVS-only source file (ZA7503_v3-0-0.dta), let alone
    # populated. This is a stronger, more literal confirmation than "n=0 when
    # filtered by S002VS" -- the column is structurally absent, which is
    # exactly why load_ivs.py's SOURCE_SPEC routes EVS sources through S020.
    assert "S002VS" not in have_cols, (
        "S002VS unexpectedly present in the EVS-only file -- re-check the "
        "'S002VS is WVS-only' assumption before trusting S020-only reads")

    df = pd.read_stata(EVS_PATH, columns=["S003", "S020"], convert_categoricals=False)
    athens = df[df["S003"] == 300]                       # Greece
    via_s020 = athens[athens["S020"].isin(allowed)]
    assert len(via_s020) > 0, "Athens/EVS2008 must resolve via S020 (year)"


# --- §9 checklist item 7: postmat_4 available-case, no crash, no impute ------
def test_postmat4_missing_drops_only_that_clause_no_crash():
    with_postmat = Respondent(society="X", values={"postmat_4": 3})
    without_postmat = Respondent(society="X", values={})
    s1 = render_seed(with_postmat)
    s2 = render_seed(without_postmat)
    assert "post-materialist" in s1
    assert "post-materialist" not in s2
    assert "materialist" not in s2.replace("post-materialist", "")   # nothing fabricated


# --- §9 checklist item 8: one end-to-end worked persona per game -------------
@pytest.mark.skipif(not _HAVE_IVS, reason="licensed IVS .dta files not present in this checkout")
def test_worked_persona_herrmann_boston_renders_full_block():
    from personas.codebook import POOL_SOURCES
    from personas.load_ivs import load_respondents
    respondents = load_respondents(WVS_PATH, EVS_PATH, pools=["Boston"])
    rs = [r for r in respondents["Boston"] if r.age is not None and r.education is not None]
    assert rs, "no eligible Boston respondents to render"
    seed = render_seed(rs[0])
    assert ANTHROPOLOGICAL_FRAME in seed
    assert "You are a" in seed and "from Boston" not in seed  # society == "United States" for Boston
    assert "United States" in seed


@pytest.mark.skipif(not _HAVE_IVS, reason="licensed IVS .dta files not present in this checkout")
def test_pool_keyed_loader_also_carries_wave_label():
    # Regression companion to test_dorrough6_respondents_carry_their_wave_label
    # for the OTHER loader path (_rows_to_respondents, pool-keyed).
    from personas.load_ivs import load_respondents
    respondents = load_respondents(WVS_PATH, EVS_PATH, pools=["Boston"])
    assert all(r.wave == "WVS5" for r in respondents["Boston"])


def test_worked_persona_mock_renders_7_demographics_and_iw_core():
    """Hermetic worked-persona check (no .dta needed): a fully-populated mock
    respondent renders all 7 demographics + all present IW items + batteries,
    dropping only genuinely-absent items -- §9 checklist item 8, hermetic half."""
    r = Respondent(
        society="Boston", respondent_id="8400520001", wave="WVS5",
        age=35, sex="woman", education="middle",
        marital_status="single", employment="in other work",
        religious_denomination="a religious minority",
        values={**{"generalized_trust": 2, "just_taxes": 5, "just_benefits": 3,
                "just_fare": 6, "just_bribe": 1, "conf_police": 3, "conf_courts": 3,
                "trust_family": 1, "trust_neighborhood": 2, "trust_known": 2,
                "trust_strangers": 4, "trust_other_religion": 4, "trust_other_nationality": 3}, **{"importance_of_god": 1, "national_pride": 3, "just_abortion": 10,
                  "child_obedience": 0, "child_religious_faith": 0,
                  "child_independence": 1, "child_imagination": 1,
                  "happiness": 2, "postmat_4": 3, "petition_signing": 1,
                  "gender_jobs": 2}},
    )
    seed = render_seed(r)
    assert seed.startswith(ANTHROPOLOGICAL_FRAME)
    # 7 demographics
    assert "35-year-old" in seed and "woman" in seed and "from Boston" in seed
    assert "a secondary level of education" in seed
    assert "single" in seed and "in other work" in seed and "a religious minority" in seed
    # 12-item value narrative present (numbered 1..12, nothing skipped since
    # every item is populated on this fixture)
    for n in range(1, 13):
        assert f"{n}. " in seed, f"clause {n} missing from a fully-populated persona"


# --- persona value-block rendering fix (2026-07-22): items 10-12 must verbalize
# deterministically, in the SAME style as items 1/3/5, instead of dumping raw
# scores ("on a 1-10 scale ... you answered N") ------------------------------
def test_civic_honesty_verbalizes_not_raw_dump():
    """Item 10 (civic honesty) in verbatim mode must read as a bin phrase +
    score-in-parens (matching item 3/abortion's style), never the old raw
    'on a 1-10 scale ... you answered N' dump."""
    r = Respondent(society="X", values={
        "just_taxes": 1, "just_benefits": 5, "just_fare": 8, "just_bribe": 9,
    })
    seed = render_seed(r)
    assert "you answered" not in seed
    assert "cheating on taxes is never justifiable (1/10)" in seed
    assert "claiming benefits you're not entitled to is rarely justifiable (5/10)" in seed
    assert "dodging a public-transport fare is often justifiable (8/10)" in seed
    assert "accepting a bribe is almost always justifiable (9/10)" in seed


def test_civic_honesty_reuses_abortion_justifiability_cutpoints():
    """Item 10 must reuse the SAME 1-10 justifiability cutpoints/labels item 3
    (abortion) already uses -- not a second, conflicting scheme."""
    for v, expect in ((1, "never"), (3, "never"), (4, "rarely"), (6, "sometimes"),
                      (8, "often"), (9, "almost always"), (10, "almost always")):
        r_civic = Respondent(society="X", values={"just_taxes": v})
        r_abortion = Respondent(society="X", values={"just_abortion": v})
        civic_seed = render_seed(r_civic)
        abortion_seed = render_seed(r_abortion)
        assert f"is {expect} justifiable ({v}/10)" in civic_seed, civic_seed
        assert f"as {expect} justifiable ({v}/10)" in abortion_seed, abortion_seed


def test_trust_radius_verbalizes_not_raw_dump():
    """Item 11 (trust battery) in verbatim mode must verbalize each of the 1-4
    levels deterministically, never a raw 'family 1; neighbourhood 3' dump."""
    r = Respondent(society="X", values={
        "trust_family": 1, "trust_neighborhood": 2,
        "trust_known": 3, "trust_strangers": 4,
    })
    seed = render_seed(r)
    assert "trust_family" not in seed  # no raw dict-style dump
    assert "you trust your family completely" in seed
    assert "you trust people in your neighbourhood somewhat" in seed
    assert "you trust people you know personally only a little" in seed
    assert "you do not trust people you meet for the first time at all" in seed


def test_institutional_confidence_verbalizes_not_raw_dump():
    """Item 12 (institutional confidence) in verbatim mode must verbalize each
    1-4 level deterministically, never a raw 'courts 2; police 3' dump."""
    r = Respondent(society="X", values={"conf_courts": 1, "conf_police": 2})
    seed = render_seed(r)
    assert "you answered" not in seed
    assert "a great deal of confidence in the courts" in seed
    assert "quite a lot of confidence in the police" in seed


def test_items_10_12_deterministic_no_sampling():
    """Identical respondent -> identical text, always (no RNG anywhere in the
    new lookups)."""
    r = Respondent(society="X", values={
        "just_taxes": 4, "conf_courts": 3,
        "trust_family": 2, "trust_strangers": 4,
    })
    renders = {render_seed(r) for _ in range(20)}
    assert len(renders) == 1


def test_items_10_12_available_case_missing_item_drops_only_that_clause():
    """A respondent missing one civic/trust/institution item drops just that
    clause -- the omit-never-impute behaviour must be preserved."""
    full = Respondent(society="X", values={
        "just_taxes": 2, "just_benefits": 3, "just_fare": 5, "just_bribe": 8,
        "conf_courts": 1, "conf_police": 2,
        "trust_family": 1, "trust_neighborhood": 2, "trust_known": 2,
        "trust_strangers": 3, "trust_other_religion": 4, "trust_other_nationality": 3,
    })
    missing_one = Respondent(society="X", values={
        "just_taxes": 2, "just_benefits": 3, "just_fare": 5,
        # just_bribe missing
        "conf_courts": 1, "conf_police": 2,
        "trust_family": 1, "trust_neighborhood": 2, "trust_known": 2,
        "trust_strangers": 3, "trust_other_religion": 4, "trust_other_nationality": 3,
    })
    s_full = render_seed(full)
    s_missing = render_seed(missing_one)
    assert "accepting a bribe" in s_full
    assert "accepting a bribe" not in s_missing
    # everything else about item 10's clause is unaffected
    assert "cheating on taxes is never justifiable (2/10)" in s_missing


# --- persona value-block score-in-parens fold-in (D-092, 2026-07-22): every
# numeric Likert item (1-4 or 1-10) must show its raw score in parens in
# "verbatim" mode -- score-in-parens was already present for the 1-10 items
# (religion/abortion/civic-honesty) but had been dropped for the 1-4 items
# (pride/happiness/trust/confidence). Non-numeric items (binary child-rearing,
# categorical postmat/petition/gender-jobs) stay score-free. -----------------
def test_pride_shows_score_in_parens():
    r = Respondent(society="X", values={"national_pride": 1})
    seed = render_seed(r)
    assert "You are very proud of your nationality (1/4)." in seed


def test_happiness_shows_score_in_parens():
    r = Respondent(society="X", values={"happiness": 2})
    seed = render_seed(r)
    assert "You describe yourself as quite happy (2/4)." in seed


def test_trust_battery_shows_score_in_parens():
    r = Respondent(society="X", values={
        "trust_family": 1, "trust_neighborhood": 2,
        "trust_known": 3, "trust_strangers": 4,
    })
    seed = render_seed(r)
    assert "you trust your family completely (1/4)" in seed
    assert "you trust people in your neighbourhood somewhat (2/4)" in seed
    assert "you trust people you know personally only a little (3/4)" in seed
    assert "you do not trust people you meet for the first time at all (4/4)" in seed


def test_institutional_confidence_shows_score_in_parens():
    r = Respondent(society="X", values={"conf_courts": 1, "conf_police": 2})
    seed = render_seed(r)
    assert "a great deal of confidence in the courts (1/4)" in seed
    assert "quite a lot of confidence in the police (2/4)" in seed


def test_graded_mode_1to4_items_stay_score_free():
    """The "graded"/comparison-arm path must NOT gain scores -- the fold-in is
    scoped to "verbatim" mode only, matching the existing 1-10 items' behavior."""
    r = Respondent(society="X", values={**{"national_pride": 1, "happiness": 2}, **{"trust_family": 1, "conf_courts": 1}})
    seed = render_seed(r, granularity="graded")
    assert "/4)" not in seed
    assert "/10)" not in seed


def test_nonnumeric_items_never_show_scores():
    """Binary child-rearing + categorical postmat/petition/gender-jobs items
    are NOT numeric Likert scales -- a "(x/y)" would be meaningless for them,
    so they must never gain a parenthetical score."""
    r = Respondent(society="X", values={
        "child_independence": 1, "child_obedience": 0,
        "postmat_4": 2, "petition_signing": 1, "gender_jobs": 1,
    })
    seed = render_seed(r)
    assert "(1/" not in seed and "(0/" not in seed and "(2/" not in seed


if __name__ == "__main__":
    import pytest as _pytest
    raise SystemExit(_pytest.main([__file__, "-q"]))
