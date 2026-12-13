"""Rebuild Romano et al. (2021)'s human baseline from the published data.

Loads the released dataset, reconstructs the national-parochialism statistics,
and asserts them against the values printed in the paper, so the human side of
every PCG comparison is known to reproduce the source rather than being
transcribed from it.

The dataset is not redistributed here; see the README on obtaining it. Run the
audit with

    cd code/src && python -m scoring.romano_audit
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from scoring.paths import REPO

import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path(os.environ.get(
    "ROMANO_DATA_DIR",
    str(REPO / "data" / "romano-2021-parochialism"),
))
NAT_PAR_PATH = DATA_DIR / "nat_par_data_full.Rda"
CULTURAL_DISTANCE_PATH = DATA_DIR / "cultural_distance2.xlsx"
SUPP_FIG1_PATH = DATA_DIR / "SupplementaryFigure_1_source_data.xlsx"

# The project's parochialism nation set (personas.codebook.PAROCHIALISM_SOURCES,
# now Romano's full anchored 40-nation roster) mapped to Romano's
# country-name spelling. The roster IS the intersection of Romano's 42 fielded
# nations with the time-matched-IVS-seedable ones, so by construction EVERY roster
# nation has a Romano anchor (nothing is anchor_free anymore). Only three canonical
# names differ from Romano's spelling; the other 37 are identical (verified against
# SupplementaryFigure_1_source_data.xlsx "Countries"). Panama and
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
    values exactly (verified , see module docstring) and the paper's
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






# --------------------------------------------------------------------------- #
# Audit CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m scoring.romano_audit",
        description="Rebuild Romano et al. (2021)'s human parochialism baseline from "
                    "the released data, run the guards, and report the per-country "
                    "in-group premium table.")
    ap.add_argument("--data-dir", default=str(DATA_DIR), metavar="DIR",
                    help="the released Romano dataset directory "
                         "(default: ROMANO_DATA_DIR, else data/romano-2021-parochialism)")
    ap.add_argument("--out", metavar="CSV",
                    help="also write the per-country premium table here")
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    nat_par_path = data_dir / NAT_PAR_PATH.name
    supp_fig1_path = data_dir / SUPP_FIG1_PATH.name
    cd_path = data_dir / CULTURAL_DISTANCE_PATH.name

    missing = [str(p) for p in (nat_par_path, supp_fig1_path, cd_path) if not p.is_file()]
    if missing:
        print("missing Romano source file(s):", file=sys.stderr)
        for p in missing:
            print(f"  {p}", file=sys.stderr)
        print("point --data-dir or ROMANO_DATA_DIR at the released dataset.",
              file=sys.stderr)
        return 1

    print(f"data: {data_dir}\n")
    nat_par = load_nat_par(nat_par_path)
    supp_fig1 = load_supp_fig1(supp_fig1_path)
    cd = load_cultural_distance(cd_path)

    premium = run_guards(nat_par, supp_fig1, cd)

    print(premium.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n{len(premium)} countries, "
          f"{int(premium['significant'].sum())} with a significant premium")
    if args.out:
        premium.to_csv(args.out, index=False)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
