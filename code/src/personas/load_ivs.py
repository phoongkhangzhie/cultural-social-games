"""Load real personas from the IVS trend files (pandas — NOT part of the stdlib core).

Routes each Herrmann pool to its source wave via ``POOL_SOURCES``, reads the IVS
harmonized columns (``IVS_VARS``), maps each survey row to a ``Respondent`` with the
X025 education band applied, and provides two Phase-0 analyses:

  * ``coverage_report`` — non-missing % per seed item per pool, validating the
    ``SOURCE_ITEMS`` map against *real respondents* (not just the dictionary).
  * ``recompute_civic`` — each society's civic norm from the contemporaneous wave
    (Knack-Keefer items, reverse-coded), for the predictor-provenance comparison to
    Herrmann's published values (decision-register item 12).

Switzerland has two Herrmann pools (Zurich, St. Gallen) but one WVS national sample,
so both pools draw from the same respondents.

Usage:
    from personas.load_ivs import load_respondents, coverage_report, recompute_civic
    pools = load_respondents("Trends_VS_1981_2022.dta", "ZA7503.dta")
"""
from __future__ import annotations

from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd
from pandas.io.stata import StataReader

from .codebook import IVS_VARS, POOL_SOURCES, MISSING, simulated_pools, PoolSource
from .respondent import Respondent, normalize_from_row

# IVS X025 (8-category education) -> band. Verified from the trend-file value labels.
EDU_BAND = {1: "lower", 2: "lower", 3: "lower",
            4: "middle", 5: "middle", 6: "middle",
            7: "higher", 8: "higher"}

# FALLBACK education band for waves where X025 (8-category) was NOT fielded but
# X025R (the IVS-harmonized 3-category recode) was -- discovered 2026-07-14
# auditing the parochialism smoke test: X025 is -4 ("not asked") for EVERY
# WVS7 respondent in ALL 10 direct-WVS7 nations (Trends_VS_1981_2022), zeroing
# the student_like() persona draw for the entire parochialism roster except
# the 3 EVS-fallback nations. X025R IS present at WVS7 and its 1/2/3 categories
# are VERIFIED to reproduce EDU_BAND's own grouping exactly: cross-tabulated
# against WVS5 Germany (where BOTH columns exist), X025 in {1,2}->X025R=1,
# {3,4,5,6}->X025R=2, {7,8}->X025R=3 -- i.e. X025R already IS the EDU_BAND
# recode, computed upstream by the IVS team. Not a new judgment call, just
# picking up the harmonized column when the 8-category one is missing.
EDU_BAND_R = {1: "lower", 2: "middle", 3: "higher"}

# IVS X049 (8-category town size, "under 2,000" .. "500,000 and more") -> band,
# matching Respondent.town_size's documented "rural"/"town"/"city" vocabulary
# (respondent.py) and personas/tests/mock_data.py's fixtures. VERIFIED against
# both trend files' Stata value labels (Trends_VS_1981_2022 + ZA7503): codes 1-8
# have identical bucket boundaries in both. Without this band, `render.py` rendered
# the raw numeric code verbatim ("from a 1 area") -- the FOUNDATION cosmetic fix
# (2026-07-16), mirroring EDU_BAND's pattern.
TOWN_SIZE_BAND = {1: "rural", 2: "rural", 3: "rural",
                  4: "town", 5: "town",
                  6: "city", 7: "city", 8: "city"}

WVS_WAVE5_CODE = 5                 # S002VS chronology: 5 = 2005-2009
EVS2008_YEARS = (2008, 2009, 2010)
# Herrmann's civic-norms index = these three justifiability items (not bribe).
KNACK_KEEFER = ["just_taxes", "just_benefits", "just_fare"]

# --------------------------------------------------------------------------- #
# Source-wave registry (generalizes the WVS5/EVS2008 special-casing below).
#
# Each entry: source id -> (file: "wvs" | "evs", filter column, allowed values).
# "wvs" reads Trends_VS_1981_2022 filtered by S002VS (the harmonized WVS-EVS
# chronology code); "evs" reads ZA7503 filtered by S020 (fieldwork year -- the
# EVS-only trend file lacks S002VS, per the codebook.py IVS_KEYS comment).
#
# WVS6/WVS7 and EVS2017/EVS2018 added 2026-07-13 for the national-parochialism-
# dissociation (target WVS7) and stereotype-recall-expectation-behavior (target
# WVS6) pre-registrations -- verified against the .dta files the same way WVS5/
# EVS2008 were (see codebook.py SOURCE_ITEMS comments + DEVLOG.md for the audit).
# --------------------------------------------------------------------------- #
SOURCE_SPEC: dict[str, tuple[str, str, frozenset]] = {
    "WVS1":     ("wvs", "S002VS", frozenset({1})),
    "WVS2":     ("wvs", "S002VS", frozenset({2})),
    "WVS3":     ("wvs", "S002VS", frozenset({3})),
    "WVS4":     ("wvs", "S002VS", frozenset({4})),
    "WVS5":     ("wvs", "S002VS", frozenset({WVS_WAVE5_CODE})),
    "WVS6":     ("wvs", "S002VS", frozenset({6})),
    "WVS7":     ("wvs", "S002VS", frozenset({7})),
    "EVS2008":  ("evs", "S020",   frozenset(EVS2008_YEARS)),
    "EVS2017":  ("evs", "S020",   frozenset({2017})),
    "EVS2018":  ("evs", "S020",   frozenset({2018})),
    # Portugal's EVS-5 (2017-2020) fieldwork landed in 2020 (S020=2020) -- the
    # nearest-available wave to Romano's Dec 2018 for a nation absent from WVS7.
    # Added 2026-07-14 for the 40-nation parochialism roster (Portugal is the only
    # roster nation whose EVS wave falls in 2020). Verified full 5/5 primary battery.
    "EVS2020":  ("evs", "S020",   frozenset({2020})),
}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _available(path: str, wanted: list[str]) -> list[str]:
    """Columns from `wanted` that actually exist in the .dta (robust to gaps)."""
    have = set(StataReader(path).variable_labels())
    return [c for c in wanted if c in have]


def _load_source(path: str, isos: list[int], wave_col: str, keep) -> pd.DataFrame:
    # "X025R" is not in IVS_VARS (that map feeds normalize_from_row's construct
    # keys; education's fallback is applied post-hoc, see _apply_education) but
    # must still be loaded from the .dta -- added explicitly here.
    base = list(dict.fromkeys(list(IVS_VARS.values()) + ["S003", wave_col, "X025R"]))
    cols = _available(path, base)
    df = pd.read_stata(path, columns=cols, convert_categoricals=False)
    df = df[df["S003"].isin(isos)]
    return df[keep(df)].copy()


def load_respondents(wvs_path: str, evs_path: str,
                     pools: Optional[list[str]] = None) -> dict[str, list[Respondent]]:
    """Return {pool: [Respondent, ...]} for the simulated pools (national samples)."""
    pools = pools or simulated_pools()
    by_source: dict[str, list[str]] = defaultdict(list)
    for p in pools:
        by_source[POOL_SOURCES[p].source].append(p)

    out: dict[str, list[Respondent]] = {}
    if "WVS5" in by_source:
        ps = by_source["WVS5"]
        df = _load_source(wvs_path, [POOL_SOURCES[p].iso for p in ps],
                          "S002VS", lambda d: d["S002VS"] == WVS_WAVE5_CODE)
        out.update(_rows_to_respondents(df, ps))
    if "EVS2008" in by_source:
        ps = by_source["EVS2008"]
        df = _load_source(evs_path, [POOL_SOURCES[p].iso for p in ps],
                          "S020", lambda d: d["S020"].isin(EVS2008_YEARS))
        out.update(_rows_to_respondents(df, ps))
    return out


def load_nation_respondents(wvs_path: str, evs_path: str,
                            nation_sources: dict[str, PoolSource]) -> dict[str, list[Respondent]]:
    """Return {nation_key: [Respondent, ...]} using each entry's PINNED source wave.

    Generalizes `load_respondents` beyond the Herrmann-pool/WVS5-or-EVS2008 special
    case: `nation_sources` is keyed by whatever label the caller wants back (a
    country name, for the partner-identity cooperation game -- not a Herrmann city
    fiction), and each `PoolSource.source` selects its row filter from `SOURCE_SPEC`.
    Entries with `status != "included"`/`"simulated"`-equivalent are the caller's
    business to filter beforehand (e.g. `dorrough6_nations()` already excludes the
    dropped Israel entry) -- this function loads whatever it is given.
    """
    by_source: dict[str, list[str]] = defaultdict(list)
    for key, ps in nation_sources.items():
        if ps.source is None:
            continue   # anchor-only / no contemporaneous microdata (e.g. Muscat-like)
        by_source[ps.source].append(key)

    out: dict[str, list[Respondent]] = {}
    for source, keys in by_source.items():
        if source not in SOURCE_SPEC:
            raise KeyError(f"no SOURCE_SPEC entry for source {source!r} "
                           f"(referenced by {keys})")
        kind, col, allowed = SOURCE_SPEC[source]
        path = wvs_path if kind == "wvs" else evs_path
        isos = [nation_sources[k].iso for k in keys]
        df = _load_source(path, isos, col, lambda d, col=col, allowed=allowed: d[col].isin(allowed))
        out.update(_rows_to_respondents_by_key(df, keys, nation_sources))
    return out


def _apply_education_band(r: Respondent, row: dict) -> None:
    """r.education -> band, IN PLACE.

    persona-implementation-spec.md sec 2 / availability-map Correction 2:
    `IVS_VARS["education"]` now points directly at X025R (not raw X025), so
    `r.education` already carries the X025R code (1/2/3) by the time this
    runs -- decode via EDU_BAND_R only. (X025 the 8-category code is 0% in
    WVS7 and is no longer sourced at all; the old EDU_BAND/X025 path is dead
    -- kept in this module only for SINGLE_WAVE_VARS-based callers, if any.)
    `row` is accepted for signature compatibility with the old
    X025-then-X025R-fallback shape but is unused now that the fallback IS the
    primary path.
    """
    if r.education is None:
        return
    try:
        r.education = EDU_BAND_R.get(int(r.education))
    except (ValueError, TypeError):
        r.education = None


def _apply_town_size_band(r: Respondent) -> None:
    """r.town_size (raw X049 code, or None) -> band ("rural"/"town"/"city"), IN
    PLACE -- same shape as `_apply_education_band`, no wave-specific fallback
    needed (X049 is present wherever IVS_VARS maps town_size)."""
    if r.town_size is None:
        return
    try:
        r.town_size = TOWN_SIZE_BAND.get(int(r.town_size))
    except (ValueError, TypeError):
        r.town_size = None


def _rows_to_respondents_by_key(df: pd.DataFrame, keys: list[str],
                                nation_sources: dict[str, PoolSource]) -> dict[str, list[Respondent]]:
    """Like `_rows_to_respondents` but keyed by an arbitrary label, not a Herrmann pool."""
    iso_to_keys: dict[int, list[str]] = defaultdict(list)
    for k in keys:
        iso_to_keys[nation_sources[k].iso].append(k)

    out: dict[str, list[Respondent]] = {k: [] for k in keys}
    for row in df.to_dict("records"):
        targets = iso_to_keys.get(row.get("S003"))
        if not targets:
            continue
        for key in targets:
            r = normalize_from_row(row, society=nation_sources[key].country,
                                   wave=nation_sources[key].source, varmap=IVS_VARS)
            _apply_education_band(r, row)
            _apply_town_size_band(r)
            out[key].append(r)
    return out


def _rows_to_respondents(df: pd.DataFrame, pools: list[str]) -> dict[str, list[Respondent]]:
    iso_to_pools: dict[int, list[str]] = defaultdict(list)
    for p in pools:
        iso_to_pools[POOL_SOURCES[p].iso].append(p)   # Switzerland -> [Zurich, St. Gallen]

    out: dict[str, list[Respondent]] = {p: [] for p in pools}
    for row in df.to_dict("records"):
        targets = iso_to_pools.get(row.get("S003"))
        if not targets:
            continue
        for pool in targets:
            r = normalize_from_row(row, society=POOL_SOURCES[pool].country,
                                   wave=POOL_SOURCES[pool].source, varmap=IVS_VARS)
            _apply_education_band(r, row)
            _apply_town_size_band(r)
            out[pool].append(r)
    return out




