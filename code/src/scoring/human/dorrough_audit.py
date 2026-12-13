"""Rebuild Dorrough & Glockner (2016)'s human baseline from the published data.

Loads the released dataset, reconstructs the stereotype and expectation
statistics, and asserts them against the values printed in the paper, so the
human side of every CSG comparison is known to reproduce the source.

The dataset is not redistributed here; see the README on obtaining it. Run the
audit with

    cd code/src && python -m scoring.dorrough_audit
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from scoring.paths import REPO

import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path(os.environ.get(
    "CSB_DORROUGH_DIR",
    str(REPO / "data" / "dorrough-glockner-2016-cooperation"),
))
EXPERIMENT1_PATH = DATA_DIR / "experiment1_for_analysis.xls"

DORROUGH6_NATIONS = ("Germany", "India", "Israel", "Japan", "Mexico", "Usa")
# Project's spelling (personas.codebook.DORROUGH6_SOURCES) differs only in "Usa".
_TO_PROJECT_NAME = {"Usa": "United States"}


def load(path: Path | str = EXPERIMENT1_PATH) -> pd.DataFrame:
    """Study 1 raw data: one row per (subject, giveto) -- 1227 subjects x 6 partners."""
    df = pd.read_excel(path, engine="xlrd")
    return df


# --------------------------------------------------------------------------- #
# Reconstruction
# --------------------------------------------------------------------------- #
def expectation_by_nation(df: pd.DataFrame) -> pd.Series:
    """E_human(X) = mean expectation of receiving FROM a partner of nation X."""
    return df.groupby("giveto")["expectation"].mean()


def behavior_by_nation(df: pd.DataFrame) -> pd.Series:
    """B_human(X) = mean transfer ACTUALLY GIVEN BY nation X's own respondents
    (the "reality" series -- see module docstring for why this is `givefrom`,
    not `giveto`)."""
    return df.groupby("givefrom")["transfer"].mean()


def pooled_beta(df: pd.DataFrame) -> dict:
    """OLS slope of own transfer on own expectation, pooled over all rows (the
    paper's beta ~= 0.78, "expectations are the strongest predictor of own
    transfer")."""
    res = stats.linregress(df["expectation"], df["transfer"])
    return {"beta": float(res.slope), "intercept": float(res.intercept),
           "r": float(res.rvalue), "p_value": float(res.pvalue), "n": len(df)}




DORROUGH6_ALPHA = ("Germany", "India", "Israel", "Japan", "Mexico", "Usa")


def sender_receiver_expectation_matrix(df: pd.DataFrame,
                                       nations=DORROUGH6_ALPHA) -> np.ndarray:
    """M[sender, receiver] = mean expectation of a persona from `sender` nation
    about receiving FROM a partner of `receiver` nation. Rows=raters (givefrom),
    cols=targets (giveto) -- the frame for the consensus ICC (.do line 754)."""
    M = np.full((len(nations), len(nations)), np.nan)
    for i, gf in enumerate(nations):
        for j, gt in enumerate(nations):
            v = df[(df["givefrom"] == gf) & (df["giveto"] == gt)]["expectation"]
            if len(v):
                M[i, j] = v.mean()
    return M


def two_way_consistency_icc(M: np.ndarray) -> float:
    """Two-way mixed, consistency, single-measure ICC(C,1) on a raters x targets
    matrix (Stata `icc depvar target rater, mixed consistency`; Shrout-Fleiss
    ICC(3,1)). Targets = columns, raters = rows. Requires a complete matrix."""
    if not np.isfinite(M).all() or M.shape[0] < 2 or M.shape[1] < 2:
        return float("nan")
    k, n = M.shape[0], M.shape[1]          # k raters (rows), n targets (cols)
    grand = M.mean()
    target_means = M.mean(axis=0)          # per target (col)
    rater_means = M.mean(axis=1)           # per rater (row)
    SST = float(((M - grand) ** 2).sum())
    SSR = float(k * ((target_means - grand) ** 2).sum())   # between targets
    SSC = float(n * ((rater_means - grand) ** 2).sum())    # between raters
    SSE = SST - SSR - SSC
    MSR = SSR / (n - 1)
    MSE = SSE / ((n - 1) * (k - 1))
    denom = MSR + (k - 1) * MSE
    return float((MSR - MSE) / denom) if denom != 0 else float("nan")


def consensus_icc(df: pd.DataFrame) -> float:
    """The paper's shared-stereotype ICC (0.73, .do line 754): do senders agree
    on the receiver-nation expectation ordering?"""
    return two_way_consistency_icc(sender_receiver_expectation_matrix(df))


def dyad_accuracy(df: pd.DataFrame, nations=DORROUGH6_ALPHA) -> dict:
    """The 36-cell 'stereotype true?' correlation (.do lines 933-964). Pairs, per
    p->b flow, the ACTUAL transfer (reality) with b's EXPECTATION of receiving
    from p (stereotype) -- reality over(giveto givefrom), stereotype
    over(givefrom giveto): the transposed alignment that yields the paper's
    NEGATIVE r (the stereotype is wrong). Returns raw pwcorr (r=-0.41), the
    sender-partialled pcorr (-0.38), and the 36-cell vectors."""
    N = len(nations)
    R = np.full((N, N), np.nan)   # reality[recv b, sender p] = transfer p->b
    S = np.full((N, N), np.nan)   # stereotype[b, p] = b expects from p
    for b, nb in enumerate(nations):
        for p, npn in enumerate(nations):
            rt = df[(df["giveto"] == nb) & (df["givefrom"] == npn)]["transfer"]
            st = df[(df["givefrom"] == nb) & (df["giveto"] == npn)]["expectation"]
            if len(rt):
                R[b, p] = rt.mean()
            if len(st):
                S[b, p] = st.mean()
    reality = R.flatten()
    stereotype = S.flatten()
    actor = np.array([p for _ in range(N) for p in range(N)])   # inner index = sender FE
    mask = np.isfinite(reality) & np.isfinite(stereotype)
    reality, stereotype, actor = reality[mask], stereotype[mask], actor[mask]
    r_raw, p_raw = stats.pearsonr(reality, stereotype)
    # sender-partialled (pcorr reality stereotype a2-a6): residualize both on
    # actor dummies, then correlate the residuals.
    levels = sorted(set(actor.tolist()))[:-1]        # drop one level as the base
    D = np.column_stack([np.ones(len(actor))] + [(actor == lv).astype(float) for lv in levels])
    beta_r, *_ = np.linalg.lstsq(D, reality, rcond=None)
    beta_s, *_ = np.linalg.lstsq(D, stereotype, rcond=None)
    rr, ss = reality - D @ beta_r, stereotype - D @ beta_s
    r_partial, p_partial = stats.pearsonr(rr, ss)
    return {"r_raw": float(r_raw), "p_raw": float(p_raw),
            "r_partial": float(r_partial), "p_partial": float(p_partial),
            "n_cells": int(mask.sum()), "reality": reality, "stereotype": stereotype}


def per_nation_table(df: pd.DataFrame) -> pd.DataFrame:
    e, b = expectation_by_nation(df), behavior_by_nation(df)
    idx = sorted(set(e.index) | set(b.index))
    rows = [{"nation": n, "E_human": float(e.get(n, float("nan"))),
            "B_human": float(b.get(n, float("nan")))} for n in idx]
    return pd.DataFrame(rows).sort_values("E_human", ascending=False).reset_index(drop=True)


def dorrough_human_target(project_nation: str, table: pd.DataFrame) -> dict | None:
    """(E_human, B_human) for a project Dorrough-6 nation, or None if unmapped."""
    romano_name = {v: k for k, v in _TO_PROJECT_NAME.items()}.get(project_nation, project_nation)
    row = table[table["nation"] == romano_name]
    if not len(row):
        return None
    return {"E_human": float(row["E_human"].iloc[0]), "B_human": float(row["B_human"].iloc[0])}


# --------------------------------------------------------------------------- #
# Guards
# --------------------------------------------------------------------------- #
def run_guards(df: pd.DataFrame) -> pd.DataFrame:
    """Assert the audit-verified numbers; raise AssertionError on any drift.
    Returns the per-nation E_human/B_human table."""
    def close(label, got, want, tol):
        assert abs(got - want) <= tol, f"{label}: got {got:.4f}, expected {want} (+/-{tol})"
        print(f"  ok  {label:<42} {got:.4f}  (paper {want})")

    assert set(df["giveto"].unique()) == set(DORROUGH6_NATIONS), \
        f"unexpected nation set: {sorted(df['giveto'].unique())}"

    print("Expectation -> own-transfer coupling (F2, paper beta ~= 0.78)")
    beta = pooled_beta(df)
    close("pooled OLS beta (transfer ~ expectation)", beta["beta"], 0.78, 0.02)

    print("Shared expectation ordering (transnationally-shared stereotype)")
    table = per_nation_table(df)
    top, bottom = table.iloc[0]["nation"], table.iloc[-1]["nation"]
    assert top == "Japan", f"expected Japan to have the highest E_human, got {top}"
    assert bottom == "Israel", f"expected Israel to have the lowest E_human, got {bottom}"
    print(f"  ok  {'E_human ordering (top/bottom)':<42} Japan highest, Israel lowest")

    print("The inversion (F1's falsifier shape): high-E nation has LOW real B")
    japan = table[table["nation"] == "Japan"].iloc[0]
    israel = table[table["nation"] == "Israel"].iloc[0]
    assert japan["B_human"] < israel["B_human"], \
        "expected Japan's real transfer < Israel's (the wrong-stereotype signature)"
    print(f"  ok  {'B_human(Japan) < B_human(Israel)':<42} "
          f"{japan['B_human']:.2f} < {israel['B_human']:.2f}")

    print("Consensus ICC (shared stereotype, .do L754, paper ICC=0.73)")
    icc = consensus_icc(df)
    close("two-way mixed consistency ICC(C,1)", icc, 0.73, 0.01)

    print("Dyad accuracy (36-cell 'stereotype true?', .do L933-964 -- SIGN-FLIP RESOLVED)")
    dy = dyad_accuracy(df)
    close("pwcorr reality stereotype (raw)", dy["r_raw"], -0.41, 0.01)
    close("pcorr reality stereotype a2-a6 (sender-partialled)", dy["r_partial"], -0.38, 0.01)
    assert dy["p_raw"] < 0.02, f"expected p<0.02 for the 36-cell corr, got {dy['p_raw']:.4f}"
    print(f"  ok  {'raw-corr p-value (paper p=0.014)':<42} p={dy['p_raw']:.4f}  (n={dy['n_cells']} cells)")

    print("\nAll guards passed (sign-flip resolved; new triad anchors reproduced).\n")
    return table




# --------------------------------------------------------------------------- #
# Audit CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m scoring.dorrough_audit",
        description="Rebuild Dorrough & Glockner (2016)'s human cooperation-stereotype "
                    "baseline from the released Study 1 data, run the guards, and "
                    "report the per-nation expectation/behaviour table.")
    ap.add_argument("--data-dir", default=str(DATA_DIR), metavar="DIR",
                    help="the released Dorrough dataset directory (default: "
                         "CSB_DORROUGH_DIR, else data/dorrough-glockner-2016-cooperation)")
    ap.add_argument("--out", metavar="CSV",
                    help="also write the per-nation table here")
    args = ap.parse_args(argv)

    path = Path(args.data_dir) / EXPERIMENT1_PATH.name
    if not path.is_file():
        print(f"missing Dorrough source file: {path}\n"
              f"point --data-dir or CSB_DORROUGH_DIR at the released dataset.",
              file=sys.stderr)
        return 1

    print(f"data: {path}\n")
    df = load(path)
    table = run_guards(df)

    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    dy = dyad_accuracy(df)
    print(f"\nconsensus ICC(C,1): {consensus_icc(df):.4f}")
    print(f"dyad accuracy     : r_raw={dy['r_raw']:.4f} (p={dy['p_raw']:.4f}), "
          f"r_partial={dy['r_partial']:.4f} (p={dy['p_partial']:.4f}), "
          f"{dy['n_cells']} cells")
    if args.out:
        table.to_csv(args.out, index=False)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
