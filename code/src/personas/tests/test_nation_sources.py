"""
Frozen nation-source registries for the two new pre-registered experiments
(national-parochialism-dissociation, stereotype-recall-expectation-behavior).

These tests pin the AUDITED registry contents (codebook.DORROUGH6_SOURCES /
PAROCHIALISM_SOURCES) so a silent edit to the frozen wave/nation lists is caught --
the same role test_pipeline.py plays for POOL_SOURCES. They do NOT touch the real
.dta files (hermetic; the audit that produced these numbers is recorded in the
codebook.py comments + DEVLOG.md, not re-run here).
"""
from personas.codebook import (
    DORROUGH6_SOURCES, dorrough6_nations, dorrough6_partner_nations,
    PAROCHIALISM_SOURCES, parochialism_nations,
    SOURCE_ITEMS, PRIMARY_SEED,
)
from personas.load_ivs import SOURCE_SPEC


# --------------------------------------------------------------------------- #
# Dorrough-6 (WVS6 target)
# --------------------------------------------------------------------------- #
def test_dorrough6_has_all_six_named_nations():
    # Dorrough & Glockner's 6 nations are all REGISTERED (even the dropped one) so
    # the drop is visible, not silently absent.
    assert set(DORROUGH6_SOURCES) == {
        "Germany", "India", "Israel", "Japan", "Mexico", "United States"}


def test_israel_is_dropped_with_a_reason():
    assert DORROUGH6_SOURCES["Israel"].status == "dropped"
    assert DORROUGH6_SOURCES["Israel"].note  # non-empty rationale, not a silent drop


def test_dorrough6_nations_excludes_israel():
    included = dorrough6_nations()
    assert "Israel" not in included
    assert set(included) == {"Germany", "India", "Japan", "Mexico", "United States"}
    assert len(included) == 5




def test_dorrough6_partner_nations_includes_israel_as_partner_only():
    # Blocking fix (2026-07-14): Israel is excluded from dorrough6_nations()
    # (the seedable self-nation set, no IVS microdata) but MUST be present in
    # dorrough6_partner_nations() (the partner-label set, no microdata needed).
    partners = dorrough6_partner_nations()
    assert "Israel" in partners
    assert set(partners) == {"Germany", "India", "Israel", "Japan", "Mexico", "United States"}
    assert len(partners) == 6


def test_dorrough6_included_nations_pinned_to_wvs6_or_documented_fallback():
    # WVS6 is the frozen target wave for this experiment (Dorrough & Glockner
    # ~2015 fieldwork). Every INCLUDED nation must be pinned to WVS6 exactly --
    # there is no fallback case among the 5 survivors (audited 2026-07-13).
    for name in dorrough6_nations():
        assert DORROUGH6_SOURCES[name].source == "WVS6", \
            f"{name} pinned to {DORROUGH6_SOURCES[name].source}, expected WVS6"


def test_dorrough6_iso_codes_match_standard_iso3166_numeric():
    expected_iso = {"Germany": 276, "India": 356, "Israel": 376,
                     "Japan": 392, "Mexico": 484, "United States": 840}
    for name, iso in expected_iso.items():
        assert DORROUGH6_SOURCES[name].iso == iso


# --------------------------------------------------------------------------- #
# Parochialism (WVS7 target) -- Romano's full anchored 40-nation set
# --------------------------------------------------------------------------- #
_PAROCHIALISM_40 = {
    "Argentina", "Australia", "Bolivia", "Brazil", "Canada", "China", "Colombia",
    "Egypt", "Finland", "Germany", "Great Britain", "Greece", "Hong Kong SAR",
    "Hungary", "India", "Indonesia", "Italy", "Japan", "Kenya", "Malaysia",
    "Mexico", "Morocco", "Netherlands", "New Zealand", "Nigeria", "Pakistan",
    "Peru", "Philippines", "Poland", "Portugal", "Russia", "Serbia", "Singapore",
    "South Korea", "Spain", "Sweden", "Taiwan ROC", "Turkey", "United States",
    "Venezuela",
}
# EVS-5 (2017-2020) fallback nations (absent from WVS7) and their pinned source.
_PAROCHIALISM_EVS = {"Finland": "EVS2017", "Hungary": "EVS2018", "Italy": "EVS2018",
                     "Poland": "EVS2017", "Portugal": "EVS2020", "Spain": "EVS2017",
                     "Sweden": "EVS2017"}
# ISO numeric codes (== S003 value labels; verified 2026-07-14 against the .dta).
_PAROCHIALISM_ISO = {
    "Argentina": 32, "Australia": 36, "Bolivia": 68, "Brazil": 76, "Canada": 124,
    "China": 156, "Colombia": 170, "Egypt": 818, "Finland": 246, "Germany": 276,
    "Great Britain": 826, "Greece": 300, "Hong Kong SAR": 344, "Hungary": 348,
    "India": 356, "Indonesia": 360, "Italy": 380, "Japan": 392, "Kenya": 404,
    "Malaysia": 458, "Mexico": 484, "Morocco": 504, "Netherlands": 528,
    "New Zealand": 554, "Nigeria": 566, "Pakistan": 586, "Peru": 604,
    "Philippines": 608, "Poland": 616, "Portugal": 620, "Russia": 643,
    "Serbia": 688, "Singapore": 702, "South Korea": 410, "Spain": 724,
    "Sweden": 752, "Taiwan ROC": 158, "Turkey": 792, "United States": 840,
    "Venezuela": 862,
}


def test_parochialism_set_is_40_nations_none_dropped():
    included = parochialism_nations()
    assert len(included) == 40
    assert len(included) == len(PAROCHIALISM_SOURCES)  # nobody dropped
    assert all(ps.status == "included" for ps in PAROCHIALISM_SOURCES.values())


def test_parochialism_set_matches_romano_anchored_forty():
    # Romano's full anchored set: every nation with BOTH a Romano baseline AND a
    # time-matched IVS seed (40 of 42; Panama/South Africa lack a time-matched seed).
    assert set(parochialism_nations()) == _PAROCHIALISM_40


def test_parochialism_drops_the_four_prediction_only_nations():
    # The old inherited-13 carried 4 nations with NO Romano baseline. They are
    # removed from the anchored roster (documented in PAROCHIALISM_SOURCES header).
    for prediction_only in ("Switzerland", "Denmark", "Belarus", "Ukraine"):
        assert prediction_only not in PAROCHIALISM_SOURCES


def test_parochialism_iso_codes_match_s003_value_labels():
    for name, iso in _PAROCHIALISM_ISO.items():
        assert PAROCHIALISM_SOURCES[name].iso == iso, \
            f"{name}: iso {PAROCHIALISM_SOURCES[name].iso}, expected {iso}"


def test_parochialism_waves_are_wvs7_or_documented_evs_fallback():
    # Romano fielded Dec 2018 -> WVS7 (2017-2022) where the nation has a 2017+
    # WVS wave; else the nation's EVS-5 round (European nations absent from WVS7).
    for name, ps in PAROCHIALISM_SOURCES.items():
        if name in _PAROCHIALISM_EVS:
            assert ps.source == _PAROCHIALISM_EVS[name], \
                f"{name}: expected {_PAROCHIALISM_EVS[name]}, got {ps.source}"
        else:
            assert ps.source == "WVS7", f"{name}: expected WVS7, got {ps.source}"


def test_every_parochialism_and_dorrough6_source_is_registered_in_source_items():
    # The item-availability registry must cover every INCLUDED source these two
    # registries reference, or items_for()/rendering silently sees an empty set.
    # (Israel's WVS4 is deliberately excluded here -- its thin battery IS the
    # reason it's dropped, not a registry gap; see test_israel_is_dropped_with_a_reason.)
    referenced = {ps.source for ps in DORROUGH6_SOURCES.values() if ps.status == "included"} | \
                 {ps.source for ps in PAROCHIALISM_SOURCES.values() if ps.status == "included"}
    for src in referenced:
        assert src in SOURCE_ITEMS, f"source {src!r} has no SOURCE_ITEMS entry"
        assert PRIMARY_SEED <= SOURCE_ITEMS[src], \
            f"source {src!r} does not carry the full PRIMARY_SEED battery: " \
            f"missing {PRIMARY_SEED - SOURCE_ITEMS[src]}"
























