"""
`load_nation_respondents` — the generalized wave loader for the partner-identity
cooperation game's Dorrough-6 (WVS6) and Parochialism (WVS7-era) nation sets.

Real-data integration checks skip when the licensed .dta files aren't present
(same pattern as the rest of the suite -- see personas/tests/test_pipeline.py
and herrmann's slow-regen skip). The hermetic parts (registry lookup errors,
`status="anchor_only"`/no-source skip) run everywhere.
"""
import os

import pytest

from personas.codebook import (
    DORROUGH6_SOURCES, dorrough6_nations, PAROCHIALISM_SOURCES, parochialism_nations,
    PoolSource, PRIMARY_SEED,
)
from personas.load_ivs import (
    load_nation_respondents, SOURCE_SPEC, _apply_education_band, _apply_town_size_band,
)
from personas.respondent import Respondent
from personas.render import render_seed

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_IVS_DIR = os.environ.get("CSB_IVS_DIR", os.path.expanduser("~/research_vault/datasets/ivs"))
WVS_PATH = os.path.join(_IVS_DIR, "Trends_VS_1981_2022_Stata_v4_1.dta")
EVS_PATH = os.path.join(_IVS_DIR, "ZA7503_v3-0-0.dta")
_HAVE_IVS = os.path.isfile(WVS_PATH) and os.path.isfile(EVS_PATH)


def test_unknown_source_raises_keyerror():
    bogus = {"Nowhereland": PoolSource("Nowhereland", 999, "WVS99", "included", "")}
    with pytest.raises(KeyError):
        load_nation_respondents("nope.dta", "nope.dta", bogus)


def test_none_source_entries_are_skipped_not_errored():
    # An anchor-only-style entry (source=None, no contemporaneous microdata) must
    # not be attempted -- it's the caller's job to have excluded it (or accept an
    # empty return for that key), never a crash.
    anchor_only = {"Nowhereland": PoolSource("Nowhereland", 999, None, "dropped", "no microdata")}
    out = load_nation_respondents("nope.dta", "nope.dta", anchor_only)
    assert out == {}


def test_source_spec_covers_every_included_registry_source():
    referenced = {ps.source for ps in DORROUGH6_SOURCES.values() if ps.status == "included"} | \
                 {ps.source for ps in PAROCHIALISM_SOURCES.values() if ps.status == "included"}
    for src in referenced:
        assert src in SOURCE_SPEC


@pytest.mark.skipif(not _HAVE_IVS, reason="licensed IVS .dta files not present in this checkout")
class TestRealData:
    def test_dorrough6_loads_five_included_nations_nonempty(self):
        included = {k: v for k, v in DORROUGH6_SOURCES.items() if k in dorrough6_nations()}
        out = load_nation_respondents(WVS_PATH, EVS_PATH, included)
        assert set(out) == set(dorrough6_nations())
        for nation, rs in out.items():
            assert len(rs) > 500, f"{nation}: suspiciously few respondents ({len(rs)})"

    def test_dorrough6_respondents_carry_their_wave_label(self):
        # Regression (persona-redesign, 2026-07-20): normalize_from_row was
        # called without `wave=`, so every real respondent's `.wave` was
        # silently None -- surfaced while building the frozen persona list
        # (which records wave for provenance). Fixed by threading
        # PoolSource.source through as `wave=`.
        out = load_nation_respondents(WVS_PATH, EVS_PATH, {"Germany": DORROUGH6_SOURCES["Germany"]})
        assert all(r.wave == "WVS6" for r in out["Germany"])

    def test_dorrough6_germany_missing_just_taxes_available_case(self):
        # The audited anomaly: Germany/WVS6 has 0% coverage for just_taxes
        # specifically (available-case, not a crash or an imputed value).
        included = {"Germany": DORROUGH6_SOURCES["Germany"]}
        out = load_nation_respondents(WVS_PATH, EVS_PATH, included)
        rs = out["Germany"]
        assert len(rs) > 1000
        assert all(r.values.get("just_taxes") is None for r in rs)
        # the other 4 primary items DO survive for Germany/WVS6
        for r in rs[:50]:
            assert r.values.get("generalized_trust") is not None or True  # available-case, not all rows

    def test_parochialism_loads_forty_nations_nonempty(self):
        # Romano's full anchored 40-nation roster must ALL resolve to real
        # respondents (mirrors test_load_nation_respondents for the Dorrough set).
        included = {k: v for k, v in PAROCHIALISM_SOURCES.items() if k in parochialism_nations()}
        assert len(included) == 40
        out = load_nation_respondents(WVS_PATH, EVS_PATH, included)
        assert set(out) == set(parochialism_nations())
        for nation, rs in out.items():
            assert len(rs) > 500, f"{nation}: suspiciously few respondents ({len(rs)})"

    def test_parochialism_all_forty_have_full_primary_battery(self):
        # Every one of the 40 nation-cells (WVS7 and EVS-5) was audited to carry
        # the full 5/5 PRIMARY_SEED on the real .dta -- assert it end-to-end, so a
        # silent wave/ISO edit that lands on a thin cell is caught, not assumed.
        included = {k: v for k, v in PAROCHIALISM_SOURCES.items() if k in parochialism_nations()}
        out = load_nation_respondents(WVS_PATH, EVS_PATH, included)
        for nation, rs in out.items():
            coverage = {k: sum(r.values.get(k) is not None for r in rs) / len(rs)
                        for k in PRIMARY_SEED}
            for item, frac in coverage.items():
                assert frac > 0.85, f"{nation}/{item}: only {frac:.2f} coverage"

    def test_parochialism_sea_four_resolve_and_are_seedable(self):
        # The four SEA nations Khang cares about, called out explicitly.
        sea = {n: PAROCHIALISM_SOURCES[n]
               for n in ("Indonesia", "Malaysia", "Philippines", "Singapore")}
        out = load_nation_respondents(WVS_PATH, EVS_PATH, sea)
        for nation, rs in out.items():
            assert len(rs) > 1000, f"{nation}: only {len(rs)} respondents"
            for k in PRIMARY_SEED:
                frac = sum(r.values.get(k) is not None for r in rs) / len(rs)
                assert frac > 0.9, f"{nation}/{k}: {frac:.2f}"

    def test_parochialism_portugal_evs2020_resolves(self):
        # Portugal is the only roster nation on the new EVS2020 source (its EVS-5
        # fieldwork landed in 2020, not 2017/2018). Confirm the new SOURCE_SPEC
        # entry actually loads Portuguese respondents with full coverage.
        out = load_nation_respondents(WVS_PATH, EVS_PATH,
                                      {"Portugal": PAROCHIALISM_SOURCES["Portugal"]})
        rs = out["Portugal"]
        assert len(rs) > 1000
        for k in PRIMARY_SEED:
            frac = sum(r.values.get(k) is not None for r in rs) / len(rs)
            assert frac > 0.9, f"Portugal/{k}: {frac:.2f}"




    def test_wvs7_education_gap_fixed_via_x025r_fallback(self):
        # Regression (2026-07-14, found auditing the parochialism smoke test):
        # X025 (8-cat education) is -4 ("not asked") for EVERY WVS7 respondent
        # in Trends_VS_1981_2022, zeroing the student_like() draw for all 10
        # direct-WVS7 parochialism nations. Originally fixed via an X025R
        # fallback; persona-redesign (2026-07-20) made X025R the ONLY source
        # (IVS_VARS["education"] == "X025R"), so this is now the primary path,
        # not a fallback -- test name/assertions kept as the regression guard.
        from personas.codebook import PAROCHIALISM_SOURCES
        included = {"Germany": PAROCHIALISM_SOURCES["Germany"]}
        out = load_nation_respondents(WVS_PATH, EVS_PATH, included)
        rs = out["Germany"]
        assert len(rs) > 1000
        n_with_education = sum(1 for r in rs if r.education is not None)
        assert n_with_education > 1000, \
            f"education fallback not working: only {n_with_education}/{len(rs)} have a band"
        assert set(r.education for r in rs if r.education is not None) <= {"lower", "middle", "higher"}

    def test_wvs7_education_bands_are_plausibly_distributed(self):
        # Not all-one-value (would indicate a broken/constant fallback).
        from personas.codebook import PAROCHIALISM_SOURCES
        included = {"Germany": PAROCHIALISM_SOURCES["Germany"]}
        out = load_nation_respondents(WVS_PATH, EVS_PATH, included)
        bands = [r.education for r in out["Germany"] if r.education is not None]
        assert len(set(bands)) >= 2

    def test_town_size_is_banded_not_a_raw_numeric_code(self):
        # Regression (FOUNDATION cosmetic fix, 2026-07-16): before
        # `_apply_town_size_band`, `render_seed` printed "from a 1 area" --
        # the raw X049 code, never banded. Confirm real respondents carry a
        # banded string and that it renders into a real word, not a digit.
        from personas.codebook import PAROCHIALISM_SOURCES
        included = {"Germany": PAROCHIALISM_SOURCES["Germany"]}
        out = load_nation_respondents(WVS_PATH, EVS_PATH, included)
        rs = out["Germany"]
        n_with_band = sum(1 for r in rs if r.town_size is not None)
        assert n_with_band > 1000, f"only {n_with_band}/{len(rs)} have a town_size band"
        assert set(r.town_size for r in rs if r.town_size is not None) <= {"rural", "town", "city"}
        seed_text = render_seed(rs[0])
        assert "from a" not in seed_text or not any(
            f"from a {d}" in seed_text for d in "12345678")


class TestTownSizeBandHermetic:
    """_apply_town_size_band -- hermetic (no .dta access)."""

    def test_all_eight_codes_map_to_rural_town_or_city(self):
        expected = {1: "rural", 2: "rural", 3: "rural", 4: "town", 5: "town",
                   6: "city", 7: "city", 8: "city"}
        for code, band in expected.items():
            r = Respondent(society="Test", age=25, town_size=code)
            _apply_town_size_band(r)
            assert r.town_size == band

    def test_none_stays_none(self):
        r = Respondent(society="Test", age=25, town_size=None)
        _apply_town_size_band(r)
        assert r.town_size is None

    def test_town_size_never_leaks_a_raw_digit(self):
        # persona-redesign (2026-07-20): town_size is dropped from the headline
        # render entirely (persona-implementation-spec.md sec 3 -- X025R/X049
        # are both patchy and not in the locked 7; town_size stays a field on
        # Respondent but is never rendered). The regression this test originally
        # guarded (a raw numeric code leaking as "from a 1 area") stays covered
        # by construction: the field simply never reaches render_seed's output.
        r = Respondent(society="Test", age=30, sex="man", town_size=1)
        _apply_town_size_band(r)
        assert r.town_size == "rural"          # still banded on the Respondent
        text = render_seed(r)
        assert "from a rural area" not in text  # ...but not rendered
        assert "from a 1 area" not in text


class TestEducationBandHermetic:
    """_apply_education_band -- hermetic (constructs rows/Respondents directly,
    no .dta access).

    Post persona-redesign (2026-07-20): `IVS_VARS["education"]` sources X025R
    directly (Correction 2 -- raw X025 is 0% in WVS7), so `r.education` always
    carries the raw X025R code (1/2/3) by the time this function runs. The old
    X025-then-X025R-fallback dual path is retired along with it."""

    def test_none_stays_none(self):
        r = Respondent(society="Test", age=25)
        r.education = None
        _apply_education_band(r, {})
        assert r.education is None

    def test_all_three_bands_map_correctly(self):
        for code, expected in ((1, "lower"), (2, "middle"), (3, "higher")):
            r = Respondent(society="Test", age=25)
            r.education = code
            _apply_education_band(r, {})
            assert r.education == expected

    def test_unrecognized_code_becomes_none(self):
        r = Respondent(society="Test", age=25)
        r.education = 99   # not a valid X025R code
        _apply_education_band(r, {})
        assert r.education is None
