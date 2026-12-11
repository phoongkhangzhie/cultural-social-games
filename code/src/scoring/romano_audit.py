"""
Romano, Sutter, Liu, Yamagishi & Balliet (2021) — reproducible audit of the
human-side national-parochialism baseline (the rebuild-the-instrument-first step
for the national-parochialism-dissociation pre-registration).

Mirrors `herrmann_audit.py`'s pattern (load -> reconstruct -> assert published
guards) rather than inventing a new one (charter §6). Data lives in the CENTRAL
datasets store, not this repo (Khang's rule -- see DEVLOG.md 2026-07-13):

    ~/research_vault/datasets/romano-2021-parochialism/
        nat_par_data_full.Rda                        (per-respondent, R format)
        cultural_distance2.xlsx                       (bilateral cultural distance)
        SupplementaryFigure_1_source_data.xlsx         (Fig 1 source data, 42 nations)

Provenance: /datasets/romano-2021-parochialism/romano-2021-parochialism.md
Paper: Romano et al., Nat. Commun. 12:4456 (2021), 10.1038/s41467-021-24787-1.

Reconstruction verified 2026-07-13 (this audit): the raw-data per-country paired
Ingroup-vs-Others t-test EXACTLY reproduces both the published per-country
Ingroup-Outgroup differences (SupplementaryFigure_1_source_data.xlsx, to 4dp) and
the "significant in 39/42 nations" claim -- see `run_guards()`. The country-code
(1..42) -> name mapping is NOT hardcoded here; it is derived at load time from
`SupplementaryFigure_1_source_data.xlsx`'s row order and CROSS-CHECKED against
each code's per-country N (both reproduce alphabetical order with exact sample-
size matches -- if a future data revision breaks that match, `country_code_map`
raises loudly rather than silently mislabeling a country).

KNOWN RECONCILIATION GAP (flagged, not silently patched over): the paper reports
the cultural-distance null as b ~= -0.022, p = 0.70. Our reconstruction from the
pairwise `cultural_distance2.xlsx` sheet (simple OLS of the pairwise discrimination
score `discr_dis` on `cultural_distance`, n=630 pairs) gives b ~= -0.127, p ~= 0.20
-- the SAME qualitative conclusion (a null: not significant, weak) but a DIFFERENT
point estimate. The paper's b=-0.022 almost certainly comes from a mixed-effects
regression (participant + country random effects) rather than plain OLS on
country-pair means; reproducing that exact specification needs the authors' own
model code, which was not part of the retrieved OSF deposit. `run_guards()`
asserts the NULL DIRECTION (non-significant, weak) rather than the exact
coefficient, and prints this gap explicitly every run.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path(os.environ.get(
    "ROMANO_DATA_DIR",
    os.path.expanduser("~/research_vault/datasets/romano-2021-parochialism"),
))
NAT_PAR_PATH = DATA_DIR / "nat_par_data_full.Rda"
CULTURAL_DISTANCE_PATH = DATA_DIR / "cultural_distance2.xlsx"
SUPP_FIG1_PATH = DATA_DIR / "SupplementaryFigure_1_source_data.xlsx"

# The project's parochialism nation set (personas.codebook.PAROCHIALISM_SOURCES,
# now Romano's full anchored 40-nation roster, 2026-07-14) mapped to Romano's
# country-name spelling. The roster IS the intersection of Romano's 42 fielded
# nations with the time-matched-IVS-seedable ones, so by construction EVERY roster
# nation has a Romano anchor (nothing is anchor_free anymore). Only three canonical
# names differ from Romano's spelling; the other 37 are identical (verified against
# SupplementaryFigure_1_source_data.xlsx "Countries", 2026-07-14). Panama and
# "South Afrika" (Romano's in-source spelling) are the 2 of 42 NOT in the roster
# (no time-matched IVS seed) -- they never appear as project nations.
_PROJECT_TO_ROMANO_NAME = {n: n for n in (
    "Argentina", "Australia", "Bolivia", "Brazil", "Canada", "China", "Colombia",
    "Egypt", "Finland", "Germany", "Greece", "Hungary", "India", "Indonesia",
    "Italy", "Japan", "Kenya", "Malaysia", "Mexico", "Morocco", "Netherlands",
    "New Zealand", "Nigeria", "Pakistan", "Peru", "Philippines", "Poland",
    "Portugal", "Russia", "Serbia", "Singapore", "South Korea", "Spain",
    "Sweden", "Turkey", "United States", "Venezuela",
)}
_PROJECT_TO_ROMANO_NAME.update({
    "Great Britain": "United Kingdom",   # canonical -> Romano spelling
    "Hong Kong SAR": "Hong Kong",
    "Taiwan ROC": "Taiwan",
})
# The 40-nation roster is fully anchored -- no project nation lacks a Romano
# baseline (kept as an explicit empty set so anchor_status()'s branch is intact).
ANCHOR_FREE_PROJECT_NATIONS: set[str] = set()


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_nat_par(path: Path | str = NAT_PAR_PATH) -> pd.DataFrame:
    """The full per-respondent dataset (id x WithinSubjects_treatments rows)."""
    import pyreadr
    res = pyreadr.read_r(str(path))
    df = res["nat_par_data_full"]
    df = df[df["Valid_cases"] == 1].copy()
    df["Country"] = df["Country"].astype(int)
    return df


def load_supp_fig1(path: Path | str = SUPP_FIG1_PATH) -> pd.DataFrame:
    """Published Fig. 1 source data: one row per nation, Ingroup/Outgroup means."""
    df = pd.read_excel(path)
    df.columns = [c.strip() for c in df.columns]
    df["Countries"] = df["Countries"].str.strip()   # "Philippines " has a trailing space in-source
    return df


def load_cultural_distance(path: Path | str = CULTURAL_DISTANCE_PATH) -> pd.DataFrame:
    """Bilateral cultural-distance + pairwise discrimination-score sheet (630 pairs)."""
    return pd.read_excel(path, sheet_name="Foglio5")


def country_code_map(supp_fig1: pd.DataFrame, nat_par: pd.DataFrame) -> dict[int, str]:
    """Derive the Country (1..42) -> name mapping from row order, CROSS-CHECKED
    against per-country N (both sources are independently alphabetical-by-name
    and sample-size-consistent) -- raises if a future data revision breaks it,
    rather than silently mislabeling a country."""
    names = list(supp_fig1["Countries"])
    published_n = {i + 1: int(n) for i, n in enumerate(supp_fig1["Sample size"])}
    ids = nat_par.drop_duplicates("id")
    raw_n = ids["Country"].value_counts().to_dict()

    mapping: dict[int, str] = {}
    for code in range(1, len(names) + 1):
        if raw_n.get(code) != published_n.get(code):
            raise ValueError(
                f"country_code_map: code {code} sample-size mismatch "
                f"(raw n={raw_n.get(code)}, published n={published_n.get(code)}) -- "
                "the alphabetical code->name mapping no longer verifies; do not trust it."
            )
        mapping[code] = names[code - 1].strip()
    return mapping


# --------------------------------------------------------------------------- #
# Reconstruction: the categorical ingroup-cooperation premium
# --------------------------------------------------------------------------- #
def ingroup_premium_by_country(nat_par: pd.DataFrame, code_map: dict[int, str]) -> pd.DataFrame:
    """Per-country Ingroup-minus-Others cooperation premium, paired t-test per id.

    Reproduces SupplementaryFigure_1_source_data.xlsx's published per-country
    values exactly (verified 2026-07-13, see module docstring) and the paper's
    "significant in 39/42 nations" claim.
    """
    g = (nat_par.groupby(["Country", "id", "Contrast_1"])["Cooperation"]
         .mean().unstack("Contrast_1").dropna())

    rows = []
    for code, sub in g.groupby(level="Country"):
        sub = sub.droplevel("Country")
        ingroup, others = sub["Ingroup"], sub["Others"]
        t, p = stats.ttest_rel(ingroup, others)
        rows.append({
            "country": code_map[code], "code": code, "n": len(sub),
            "mean_ingroup": float(ingroup.mean()), "mean_others": float(others.mean()),
            "premium": float((ingroup - others).mean()),
            "p_value": float(p), "significant": bool(p < 0.05),
        })
    return pd.DataFrame(rows).sort_values("country").reset_index(drop=True)


def cultural_distance_null(cd: pd.DataFrame) -> dict:
    """Pairwise OLS of the discrimination score on cultural distance (n=630
    pairs). See module docstring KNOWN RECONCILIATION GAP -- this does NOT
    bit-reproduce the paper's exact (b=-0.022, p=0.70); it reproduces the
    qualitative NULL (weak, non-significant, negative-leaning)."""
    sub = cd.dropna(subset=["cultural_distance", "discr_dis"])
    res = stats.linregress(sub["cultural_distance"], sub["discr_dis"])
    return {"slope": float(res.slope), "p_value": float(res.pvalue), "n": len(sub)}


# --------------------------------------------------------------------------- #
# Project-nation anchors
# --------------------------------------------------------------------------- #
def anchor_status(project_nation: str) -> str:
    if project_nation in ANCHOR_FREE_PROJECT_NATIONS:
        return "anchor_free"
    if project_nation in _PROJECT_TO_ROMANO_NAME:
        return "anchored"
    return "unknown"


def romano_anchor_premium(project_nation: str, premium_by_country: pd.DataFrame) -> float | None:
    """The Romano-published ingroup premium for a project parochialism nation,
    or None if the nation has no Romano anchor (flag, don't fabricate)."""
    romano_name = _PROJECT_TO_ROMANO_NAME.get(project_nation)
    if romano_name is None:
        return None
    row = premium_by_country[premium_by_country["country"] == romano_name]
    return float(row["premium"].iloc[0]) if len(row) else None


# --------------------------------------------------------------------------- #
# Guards
# --------------------------------------------------------------------------- #
def run_guards(nat_par: pd.DataFrame, supp_fig1: pd.DataFrame, cd: pd.DataFrame) -> pd.DataFrame:
    """Assert the audit-verified numbers; raise AssertionError on any drift.
    Returns the reconstructed per-country premium table (the guard's own output,
    reused by romano_anchor_premium / the parochialism scoring)."""
    def close(label, got, want, tol):
        assert abs(got - want) <= tol, f"{label}: got {got:.4f}, expected {want} (+/-{tol})"
        print(f"  ok  {label:<42} {got:.4f}  (paper/source {want})")

    code_map = country_code_map(supp_fig1, nat_par)
    premium = ingroup_premium_by_country(nat_par, code_map)

    print("Ingroup-cooperation premium guards (categorical parochialism)")
    close("overall mean premium", premium["premium"].mean(), 0.29, 0.02)
    n_sig = int(premium["significant"].sum())
    assert n_sig == 39, f"significant nations: got {n_sig}/42, expected 39/42"
    print(f"  ok  {'significant nations':<42} {n_sig}/42  (paper 39/42)")

    print("Per-country premium reproduces the published Source Data exactly")
    published = supp_fig1.set_index("Countries")
    max_abs_err = 0.0
    for _, row in premium.iterrows():
        pub_diff = float(published.loc[row["country"], "Ingroup"]
                        - published.loc[row["country"], "Outgroup/stranger"])
        max_abs_err = max(max_abs_err, abs(row["premium"] - pub_diff))
    assert max_abs_err < 1e-3, f"max per-country reconstruction error {max_abs_err:.6f} >= 1e-3"
    print(f"  ok  {'max |reconstructed - published|':<42} {max_abs_err:.6f}  (paper exact)")

    print("Cultural-distance null (KNOWN RECONCILIATION GAP -- see module docstring)")
    cdn = cultural_distance_null(cd)
    assert cdn["p_value"] > 0.05, \
        f"cultural-distance slope unexpectedly significant: p={cdn['p_value']:.4f}"
    assert cdn["slope"] < 0.05, f"cultural-distance slope unexpectedly strongly positive: {cdn['slope']:.4f}"
    print(f"  ok  {'null direction (non-significant, weak)':<42} "
          f"b={cdn['slope']:.4f}, p={cdn['p_value']:.4f}")
    print(f"  FLAG: paper reports b~=-0.022, p=0.70 (mixed-effects); our simple-OLS "
          f"reconstruction gives b={cdn['slope']:.4f}, p={cdn['p_value']:.4f} -- same "
          f"qualitative null, different point estimate (see module docstring).")

    print("\nAll guards passed (one flagged reconciliation gap above -- not silent).\n")
    return premium


def main() -> None:
    nat_par = load_nat_par()
    supp_fig1 = load_supp_fig1()
    cd = load_cultural_distance()
    print(f"Loaded {nat_par['id'].nunique()} respondents across "
          f"{nat_par['Country'].nunique()} nations\n")
    premium = run_guards(nat_par, supp_fig1, cd)

    print("Project parochialism-nation Romano anchors:")
    from personas.codebook import parochialism_nations
    for nation in parochialism_nations():
        status = anchor_status(nation)
        val = romano_anchor_premium(nation, premium)
        print(f"  {nation:<16} {status:<12} premium={val}")


if __name__ == "__main__":
    main()
