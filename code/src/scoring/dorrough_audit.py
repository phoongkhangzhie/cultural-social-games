"""
Dorrough & Glockner (2016) — reproducible audit of the human-side stereotype-
recall baseline (the rebuild-the-instrument-first step for the
stereotype-recall-expectation-behavior pre-registration).

Mirrors `herrmann_audit.py` / `romano_audit.py`'s pattern (load -> reconstruct ->
assert published guards). Data lives in the CENTRAL datasets store, not this repo
(Khang's rule -- see DEVLOG.md 2026-07-13):

    ~/research_vault/datasets/dorrough-glockner-2016-cooperation/
        experiment1_for_analysis.xls   (Study 1 raw, per-participant x 6 partners)
        PNAS_Revision_Study1.do        (the authors' Stata analysis script)

Provenance: /datasets/dorrough-glockner-2016-cooperation/dorrough-glockner-2016-cooperation.md
Paper: Dorrough & Glockner, PNAS 113(39):10836-10841 (2016), 10.1073/pnas.1601294113.

Column semantics (read from PNAS_Revision_Study1.do, lines ~690-725 -- same-code-
on-human-and-sim discipline for definitions, not just numbers):
  giveto        the partner nation THIS row's decision concerns
  givefrom      the subject's OWN nation
  transfer      the subject's own transfer TO the `giveto` partner (behaviour)
  expectation   the subject's expectation of receiving FROM the `giveto` partner
                (originally Stata var `get`, renamed; the stereotype channel)

So the two country-level series that reproduce the paper's headline claim are:
  E_human(X) = mean(expectation | giveto == X)     -- what people expect FROM X
  B_human(X) = mean(transfer    | givefrom == X)    -- what X's own respondents ACTUALLY give
(NOT mean(transfer | giveto==X), which is what X's partners receive from everyone
else -- that conflates "received" with "given" and washes out the effect; verified
2026-07-13 by checking both constructions against the paper's own qualitative
claim, "Japan is expected to cooperate most but transfers least; Israel the
reverse" -- only the givefrom-aggregated B_human reproduces that ordering.)

Guards verified 2026-07-13:
  - pooled OLS slope of transfer ~ expectation: 0.777 (paper beta ~= 0.78) --
    tight reproduction.
  - E_human ordering: Japan highest, Israel lowest -- EXACT match to the paper's
    qualitative claim (both the E ordering top/bottom AND the B ordering
    top/bottom, i.e. the full "expected most but transfers least" inversion).
  - E_human vs B_human correlation (n=6 nations): r ~= -0.47 -- correct SIGN and
    similar magnitude to the paper's r ~= -0.41, but our n=6 significance test
    is underpowered (p ~= 0.35) relative to the paper's p = 0.014.

SIGN-FLIP RESOLVED (2026-07-14): the paper's r=-0.41, p=0.014 IS the 36-cell
dyad correlation (`pwcorr reality stereotype`, .do line 964), and -0.38 is its
sender-partialled form (`pcorr reality stereotype a2-a6`, .do line 961). The
earlier +0.80 was an ALIGNMENT bug, now understood: the authors build the two
matrices with DELIBERATELY TRANSPOSED `over()` orderings --
    reality    = mean transfer,    over(giveto givefrom)   (receiver-major)
    stereotype = mean expectation, over(givefrom giveto)   (sender-major)
so that position i pairs the ACTUAL transfer on the flow p->b with the
expectation HELD BY b about receiving FROM p (the same p->b flow). Aligning the
two matrices with the SAME over() ordering instead (the naive reconstruction)
pairs a flow with its transpose and yields the spurious POSITIVE r~=+0.76.
`consensus_icc` reproduces 0.7314 (paper ICC=0.73, .do line 754) and
`dyad_accuracy` reproduces r=-0.4067,p=0.0138 (paper -0.41,p=0.014) and the
sender-partialled -0.3804 (paper -0.38) -- all asserted in run_guards().

DEPRECATED: `expectation_accuracy_correlation` below is the OLD n=6
nation-aggregate (r~=-0.47) that was MISLABELED as the paper's r. Kept only for
the *_before columns; the fidelity metric now uses `dyad_accuracy`.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path(os.environ.get(
    "DORROUGH_DATA_DIR",
    os.path.expanduser("~/research_vault/datasets/dorrough-glockner-2016-cooperation"),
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


def expectation_accuracy_correlation(df: pd.DataFrame) -> dict:
    """Nation-aggregate correlation between E_human(X) and B_human(X) (n=6).
    See module docstring KNOWN RECONCILIATION GAP -- this is the SIMPLE
    aggregate reconstruction, not the paper's dyad-level partial correlation."""
    e = expectation_by_nation(df)
    b = behavior_by_nation(df)
    idx = e.index.intersection(b.index)
    r, p = stats.pearsonr(e[idx], b[idx])
    return {"r": float(r), "p_value": float(p), "n": len(idx)}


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

    print("Expectation-accuracy (DEPRECATED n=6 aggregate, kept for *_before only)")
    acc = expectation_accuracy_correlation(df)
    print(f"  ..  {'n=6 corr(E_human, B_human)':<42} r={acc['r']:.4f} (n={acc['n']}) "
          f"-- NOT the paper stat; superseded by the 36-cell dyad_accuracy above")

    print("\nAll guards passed (sign-flip resolved; new triad anchors reproduced).\n")
    return table


def main() -> None:
    df = load()
    print(f"Loaded {df['subject'].nunique()} subjects x {df['giveto'].nunique()} "
          f"partner nations ({len(df)} rows)\n")
    table = run_guards(df)
    print("Per-nation E_human / B_human:")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
