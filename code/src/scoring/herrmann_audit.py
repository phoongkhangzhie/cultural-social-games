"""Herrmann, Thöni & Gächter (2008) — reproducible audit of the human-side targets.

This module rebuilds the analysis layer of the *Antisocial Punishment Across
Societies* dataset (Zenodo 4969858 / Dryad 10.5061/dryad.87301) and recomputes
the quantities the LLM-validation work depends on, with the published numbers
baked in as automated guards.

Why a reconstruction is needed
------------------------------
The deposit ships only the 22 raw variables plus two analysis ``.do`` files.
Every derived variable the ``.do`` files use (``punll``/``punul``, ``avcother2``,
``negdev``, ``devclass``, ``data``, the city dummies, the merged societal
predictors) is built in setup files that were *not* deposited (``label.do``,
``reaction.do``, ``dta/*.dta``). We reconstruct them here and validate the
reconstruction by reproducing Herrmann's published figures exactly (see GUARDS).

Provenance notes pinned from the ``.do`` source
-----------------------------------------------
* Independent unit for all group-level tests is the **matching group**
  ``mgroupid`` (ARTICLE.do L85-86), not the partner-group ``groupid``.
* The N→P cooperation increase is **relative**, ``(cP-cN)/cN`` (ARTICLE.do L412).
* Table 2 is an **interval regression** ``intreg punll punul ...`` — i.e. a
  two-limit Tobit on punishment censored at 0 and 10 (ARTICLE.do L421-435),
  clustered on ``mgroupid``.

Cross-checked against the published paper: every figure in GUARDS reproduces
(coefficients to 3 d.p., N exact). See methodology/herrmann-metrics-reference.md §11 for the log.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, kruskal, wilcoxon

# Herrmann et al. (2008) deposit: central datasets store by default; override
# with CSB_HERRMANN_DIR (e.g. the cluster, which has no vault).
DATA_PATH = Path(os.environ.get(
    "CSB_HERRMANN_DIR",
    os.path.expanduser("~/research_vault/datasets/herrmannthoenigaechter"),
)) / "HerrmannThoeniGaechterDATA.dta"

# Sociodemographic + behavioural controls used in Herrmann's Table 2 (ARTICLE.do L423-435).
TOBIT_CONTROLS = [
    "otherscontribution", "senderscontribution", "avcother2", "period", "finalperiod",
    "female", "ageu21", "singlechild", "urbanbackground", "middleclass", "membership", "numknown",
]
_RAW_NUMERIC = [
    "senderscontribution", "otherscontribution", "punishment", "recpun", "period",
    "civic", "ruleoflaw", "female", "age", "numknown", "singlechild", "ageu21",
    "urbanbackground", "middleclass", "membership",
]


# --------------------------------------------------------------------------- #
# Loading and the reconstructed derived-variable layer
# --------------------------------------------------------------------------- #
def load(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Read the Stata file and attach the reconstructed analysis layer."""
    df = pd.read_stata(path)
    for col in _RAW_NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["p", "city", "sessionid", "mgroupid", "groupid", "subjectid"]:
        df[col] = df[col].astype(str)
    return add_derived(df)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add the dyad-level variables Herrmann's ``.do`` files assume exist.

    Each row is one punisher (``sender``) → target (``other``) dyad within a
    subject-period. ``deviation`` is the target's contribution minus the
    punisher's; its sign splits prosocial (free-riding) from antisocial
    punishment.
    """
    df = df.copy()
    df["contribution"] = df["senderscontribution"]          # Herrmann's `c`
    df["deviation"] = df["otherscontribution"] - df["senderscontribution"]
    df["negdev"] = df["deviation"] < 0                       # free-riding target
    df["devbin"] = df["deviation"].apply(_deviation_bin)
    df["finalperiod"] = (df["period"] == 10).astype(int)

    # Punishment split by deviation sign (NaN outside scope so means ignore them).
    df["punnegdev"] = df["punishment"].where(df["negdev"])           # prosocial
    df["punnonnegdev"] = df["punishment"].where(~df["negdev"])       # antisocial

    # avcother2: mean contribution of the *other two* group members (exclude
    # punisher i and target j). The three dyad-rows of a punisher-period hold the
    # three other members' contributions, so subtract j and average the rest.
    others_sum = df.groupby(["p", "sessionid", "subjectid", "period"])[
        "otherscontribution"
    ].transform("sum")
    df["avcother2"] = (others_sum - df["otherscontribution"]) / 2.0
    return df


def _deviation_bin(dev: float) -> float:
    """Herrmann's five deviation classes, keyed by a representative value."""
    if pd.isna(dev):
        return np.nan
    if dev <= -11:
        return -20.0
    if dev <= -1:
        return -10.0
    if dev == 0:
        return 0.0
    if dev <= 10:
        return 10.0
    return 20.0


def _subject_periods(df: pd.DataFrame) -> pd.DataFrame:
    """One row per subject-period (drops the 3x dyad duplication of contribution)."""
    return df.drop_duplicates(["p", "sessionid", "subjectid", "period"])


# --------------------------------------------------------------------------- #
# Pool-level metrics (§3, §5, §10 of methodology/herrmann-metrics-reference.md)
# --------------------------------------------------------------------------- #
def pool_contribution(df: pd.DataFrame, condition: str) -> pd.Series:
    """Mean contribution per pool in the N- or P-experiment."""
    cond = {"P": "P-experiment", "N": "N-experiment"}[condition]
    sp = _subject_periods(df)
    return sp[sp["p"] == cond].groupby("city")["contribution"].mean()


def ap_by_pool(df: pd.DataFrame) -> pd.Series:
    """Mean antisocial punishment per pool: punishment on non-negative deviations (P)."""
    p = df[(df["p"] == "P-experiment") & (~df["negdev"])]
    return p.groupby("city")["punishment"].mean().sort_values()


def pp_by_pool(df: pd.DataFrame) -> pd.Series:
    """Mean prosocial punishment per pool: punishment on negative deviations (free-riders) in P.

    Mirrors ap_by_pool but on the negdev=True side. Prosocial punishment is the
    ''norm-enforcement'' component — higher values mean more punishment of free-riders.
    Returned as a Series indexed by city, unsorted (values are not monotone across
    pools the way AP is).
    """
    p = df[(df["p"] == "P-experiment") & (df["negdev"])]
    return p.groupby("city")["punishment"].mean()


def type_mix_by_pool(df: pd.DataFrame, seed: int = 0) -> dict[str, dict[str, float]]:
    """Per-city N/F/AF punisher-type shares from the Bruhin-proxy classification.

    Returns {city: {''N'': float, ''F'': float, ''AF'': float}} where the three
    shares sum to 1.0. Uses fit_type_mixture internally; inherits its caveat that
    the proxy over-assigns AF relative to Bruhin's decision-level mixture.

    The per-pool distribution is what matters for R4 (cross-pool heterogeneity
    in punisher composition); the global proportions are already reported in validate().
    """
    mix = fit_type_mixture(df, seed=seed)
    profiles = mix["profiles"]
    result: dict[str, dict[str, float]] = {}
    for city, g in profiles.groupby("city"):
        vc = g["type"].value_counts(normalize=True)
        result[str(city)] = {t: float(vc.get(t, 0.0)) for t in ("N", "F", "AF")}
    return result


def pool_profile(df: pd.DataFrame, seed: int = 0) -> dict[str, dict[str, float]]:
    """Assemble the per-culture behavioral profile vector for each city.

    Each city''s profile contains:
      c_N     : mean N-condition contribution (baseline cooperation level)
      c_P     : mean P-condition contribution (cooperation under punishment threat)
      delta   : c_P − c_N (treatment lift; can be negative)
      ap_rate : mean antisocial punishment rate (punishment on non-negative deviations)
      pp_rate : mean prosocial punishment rate (punishment on negative deviations)
      pi_N    : share of Never-punishers
      pi_F    : share of Free-rider-only punishers
      pi_AF   : share of Anti-social+Free-rider punishers

    DELIBERATELY EXCLUDED: rule-of-law (ruleoflaw) and civic — these are society-level
    Tobit predictors, not within-pool behavioral outcomes. Including them would conflate
    the structural predictor with the behavioral target and make the profile fidelity
    sensitive to the survey-predictor assignment rather than LLM behavior.

    Pools with missing N or P data are silently excluded (caller should check coverage).
    """
    cN_s = pool_contribution(df, "N")
    cP_s = pool_contribution(df, "P")
    ap_s = ap_by_pool(df)
    pp_s = pp_by_pool(df)
    type_s = type_mix_by_pool(df, seed=seed)

    common = sorted(set(cN_s.index) & set(cP_s.index) & set(ap_s.index)
                    & set(pp_s.index) & set(type_s.keys()))
    result: dict[str, dict[str, float]] = {}
    for city in common:
        cn = float(cN_s[city])
        cp = float(cP_s[city])
        result[city] = {
            "c_N":    cn,
            "c_P":    cp,
            "delta":  cp - cn,
            "ap_rate": float(ap_s[city]),
            "pp_rate": float(pp_s[city]),
            "pi_N":   type_s[city]["N"],
            "pi_F":   type_s[city]["F"],
            "pi_AF":  type_s[city]["AF"],
        }
    return result


def spans(df: pd.DataFrame) -> dict[str, float]:
    """Cross-pool span (max-min of pool means) per condition."""
    cP, cN = pool_contribution(df, "P"), pool_contribution(df, "N")
    return {"P": cP.max() - cP.min(), "N": cN.max() - cN.min()}


def normalized_cooperation(df: pd.DataFrame) -> dict[str, float]:
    """Most/least cooperative pool as % of endowment, and their ratio (P)."""
    cP = pool_contribution(df, "P")
    return {"max_pct": 100 * cP.max() / 20, "min_pct": 100 * cP.min() / 20,
            "ratio": cP.max() / cP.min()}


def correlations(df: pd.DataFrame) -> dict[str, float]:
    """The §5 cross-society Spearman correlations (n=16 pools)."""
    ap = ap_by_pool(df)
    cP = pool_contribution(df, "P").reindex(ap.index)
    cN = pool_contribution(df, "N").reindex(ap.index)
    rel_increase = (cP - cN) / cN                       # relative, per ARTICLE.do L412
    c1P = (_subject_periods(df).query("p == 'P-experiment' and period == 1")
           .groupby("city")["contribution"].mean().reindex(ap.index))
    return {
        "ap_vs_contribution": spearmanr(ap, cP).statistic,
        "ap_vs_relative_increase": spearmanr(ap, rel_increase).statistic,
        "period1_vs_ap": spearmanr(c1P, ap).statistic,
    }


def kruskal_pools(df: pd.DataFrame, condition: str) -> tuple[float, float, int]:
    """Kruskal-Wallis of contribution across pools; unit = matching group mean."""
    cond = {"P": "P-experiment", "N": "N-experiment"}[condition]
    sp = _subject_periods(df)
    unit = (sp[sp["p"] == cond]
            .groupby(["city", "mgroupid"], observed=True)["contribution"].mean()
            .reset_index())
    groups = [g.values for _, g in unit.groupby("city", observed=True)["contribution"]]
    h, p = kruskal(*groups)
    return h, p, len(groups)


def wilcoxon_pn(df: pd.DataFrame) -> tuple[int, int]:
    """Per-pool Wilcoxon signed-rank of P vs N cooperation; count significant pools.

    Paired by subject, collapsed to matching-group means, two-sided normal-approx
    (matches Stata ``signrank``). Returns (n_significant, n_pools).
    """
    sp = _subject_periods(df)[["p", "subjectid", "period", "city", "mgroupid", "contribution"]]
    n = sp[sp["p"] == "N-experiment"].rename(columns={"contribution": "cN"})
    p = sp[sp["p"] == "P-experiment"].rename(columns={"contribution": "cP"})
    paired = p.merge(n[["subjectid", "period", "cN"]], on=["subjectid", "period"])
    unit = paired.groupby(["city", "mgroupid"])[["cN", "cP"]].mean().reset_index()

    n_sig = 0
    for _, g in unit.groupby("city"):
        _, pval = wilcoxon(g["cN"], g["cP"], mode="approx", correction=False)
        n_sig += pval < 0.05
    return n_sig, unit["city"].nunique()


# --------------------------------------------------------------------------- #
# Table 2: two-limit Tobit (Stata `intreg`) with cluster-robust SEs
# --------------------------------------------------------------------------- #
@dataclass
class TobitFit:
    names: list[str]
    coef: np.ndarray
    se: np.ndarray
    n: int
    n_clusters: int

    def summary(self) -> pd.DataFrame:
        z = self.coef / self.se
        stars = ["***" if abs(t) > 2.576 else "**" if abs(t) > 1.96
                 else "*" if abs(t) > 1.645 else "" for t in z]
        return pd.DataFrame({"coef": self.coef, "se": self.se, "z": z, "sig": stars},
                            index=self.names).round(3)

    def get(self, name: str) -> float:
        return float(self.coef[self.names.index(name)])


def tobit(df: pd.DataFrame, predictors: list[str], antisocial: bool = True,
          low: float = 0.0, high: float = 10.0,
          controls: list[str] | None = None) -> TobitFit:
    """Interval regression of punishment on `predictors` + controls (P experiment).

    `antisocial=True` restricts to non-negative-deviation dyads (Herrmann's
    antisocial-punishment models); `False` gives the free-riding models. SEs are
    clustered on ``mgroupid``, matching ``intreg ..., cluster(mgroupid)``.

    `controls` overrides the default sociodemographic+behavioural control set
    (`TOBIT_CONTROLS`). The validation passes a reduced behavioural-only set so the
    sim and human Tobits use IDENTICAL controls (sim agents lack Herrmann's
    sociodemographic columns); the default reproduces Herrmann's Table 2 exactly.
    """
    cols = predictors + (TOBIT_CONTROLS if controls is None else controls)
    sub = df[df["p"] == "P-experiment"]
    sub = sub[~sub["negdev"]] if antisocial else sub[sub["negdev"]]
    sub = sub.dropna(subset=cols + ["punishment", "mgroupid"])

    X = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy(float) for c in cols])
    y = sub["punishment"].to_numpy(float)
    clusters = sub["mgroupid"].to_numpy()
    names = ["_cons"] + cols

    theta = _tobit_mle(X, y, low, high)
    cov = _tobit_cluster_cov(theta, X, y, clusters, low, high)
    k = X.shape[1]
    return TobitFit(names, theta[:k], np.sqrt(np.diag(cov)[:k]),
                    n=len(sub), n_clusters=len(np.unique(clusters)))


def _tobit_loglik_parts(theta, X, y, low, high):
    """Per-observation log-likelihood and standardized residual pieces."""
    k = X.shape[1]
    beta, sigma = theta[:k], np.exp(theta[k])
    xb = X @ beta
    at_low, at_high = y <= low, y >= high
    mid = ~(at_low | at_high)
    ll = np.empty(len(y))
    ll[mid] = norm.logpdf((y[mid] - xb[mid]) / sigma) - np.log(sigma)
    ll[at_low] = norm.logcdf((low - xb[at_low]) / sigma)
    ll[at_high] = norm.logsf((high - xb[at_high]) / sigma)
    return ll, xb, sigma, mid, at_low, at_high


def _tobit_scores(theta, X, y, low, high):
    """Analytic per-observation score matrix (n x (k+1)); last col is d/d log-sigma."""
    k = X.shape[1]
    _, xb, sigma, mid, at_low, at_high = _tobit_loglik_parts(theta, X, y, low, high)
    s = np.zeros((len(y), k + 1))

    r = (y - xb) / sigma                                            # interior
    s[mid, :k] = (r[mid] / sigma)[:, None] * X[mid]
    s[mid, k] = r[mid] ** 2 - 1

    c0 = (low - xb) / sigma                                         # left-censored
    lam = norm.pdf(c0[at_low]) / norm.cdf(c0[at_low])
    s[at_low, :k] = (-lam / sigma)[:, None] * X[at_low]
    s[at_low, k] = -lam * c0[at_low]

    c1 = (high - xb) / sigma                                        # right-censored
    mu = norm.pdf(c1[at_high]) / norm.sf(c1[at_high])
    s[at_high, :k] = (mu / sigma)[:, None] * X[at_high]
    s[at_high, k] = mu * c1[at_high]
    return s


def _tobit_mle(X, y, low, high):
    from scipy.optimize import minimize
    k = X.shape[1]

    def nll(theta):
        return -_tobit_loglik_parts(theta, X, y, low, high)[0].sum()

    def grad(theta):
        return -_tobit_scores(theta, X, y, low, high).sum(0)

    theta0 = np.r_[np.zeros(k), np.log(y.std() + 1.0)]
    res = minimize(nll, theta0, jac=grad, method="BFGS",
                   options={"gtol": 1e-6, "maxiter": 500})
    return res.x


def _tobit_cluster_cov(theta, X, y, clusters, low, high):
    """Sandwich covariance with scores summed within clusters (Stata-style)."""
    scores = _tobit_scores(theta, X, y, low, high)
    bread = np.linalg.inv(_numerical_hessian(theta, X, y, low, high))

    meat = np.zeros((scores.shape[1],) * 2)
    for c in np.unique(clusters):
        g = scores[clusters == c].sum(0)
        meat += np.outer(g, g)

    g_n = len(np.unique(clusters))
    correction = g_n / (g_n - 1)                       # Stata cluster small-sample factor
    return correction * bread @ meat @ bread


def _numerical_hessian(theta, X, y, low, high, eps=1e-5):
    """Hessian of the total log-likelihood via finite differences of the gradient."""
    def grad(t):
        return _tobit_scores(t, X, y, low, high).sum(0)

    n = len(theta)
    h = np.zeros((n, n))
    for i in range(n):
        step = np.zeros(n)
        step[i] = eps
        h[:, i] = (grad(theta + step) - grad(theta - step)) / (2 * eps)
    return -0.5 * (h + h.T)                             # observed information (= -Hessian)


# --------------------------------------------------------------------------- #
# Table 1: cooperation ~ punishment, OLS at the group level (cluster-robust)
# --------------------------------------------------------------------------- #
def table1(df: pd.DataFrame) -> TobitFit:
    """OLS of later cooperation on period-1 contribution and the two punishment
    types, one observation per partner-group, clustered on ``mgroupid``
    (ARTICLE.do L260-274). Reuses TobitFit purely as a coef/se container.
    """
    p = df[df["p"] == "P-experiment"]
    sp = _subject_periods(p)
    g = pd.DataFrame({
        "c1": sp[sp["period"] == 1].groupby("groupid")["contribution"].mean(),
        "c2to10": sp[sp["period"] >= 2].groupby("groupid")["contribution"].mean(),
        "punnegdev": p.groupby("groupid")["punnegdev"].mean(),
        "punnonnegdev": p.groupby("groupid")["punnonnegdev"].mean(),
        "mgroupid": p.groupby("groupid")["mgroupid"].first(),
    }).dropna()

    names = ["_cons", "c1", "punnegdev", "punnonnegdev"]
    X = np.column_stack([np.ones(len(g))] + [g[c].to_numpy(float) for c in names[1:]])
    coef, se = _ols_cluster(g["c2to10"].to_numpy(float), X, g["mgroupid"].to_numpy())
    return TobitFit(names, coef, se, n=len(g), n_clusters=g["mgroupid"].nunique())


def _ols_cluster(y, X, clusters):
    """OLS with cluster-robust SEs (Stata ``reg, cluster()`` small-sample factor)."""
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta

    meat = np.zeros((X.shape[1],) * 2)
    for c in np.unique(clusters):
        xe = X[clusters == c].T @ resid[clusters == c]
        meat += np.outer(xe, xe)

    n, k = X.shape
    g_n = len(np.unique(clusters))
    correction = (g_n / (g_n - 1)) * ((n - 1) / (n - k))
    cov = correction * xtx_inv @ meat @ xtx_inv
    return beta, np.sqrt(np.diag(cov))


# --------------------------------------------------------------------------- #
# Split-half noise floor (decision-register item 45) — sets the gate threshold
# --------------------------------------------------------------------------- #
def _random_halves(units: pd.DataFrame, rng) -> tuple[set, set]:
    """Split matching groups into two halves, balanced within each pool."""
    half_a = set()
    for _, g in units.groupby("city"):
        half_a.update(g["mgroupid"].sample(frac=0.5, random_state=rng.integers(2**31)))
    return half_a, set(units["mgroupid"]) - half_a


def split_half_ordering(df: pd.DataFrame, n_splits: int = 500, seed: int = 0) -> dict:
    """Test-retest reliability of the AP pool-ordering across random mgroupid splits.

    For each split, AP is recomputed on each half and the two 16-pool orderings
    are Spearman-correlated. This is the human noise floor: the simulation cannot
    be expected to match the human ordering better than the human data matches
    itself. ``ceiling`` is the maximum sim↔human Spearman a *perfectly reliable*
    simulation could reach, = sqrt(full-length reliability) (attenuation bound).
    """
    asoc = df[(df["p"] == "P-experiment") & (~df["negdev"])][["city", "mgroupid", "punishment"]]
    units = asoc[["city", "mgroupid"]].drop_duplicates()
    rng = np.random.default_rng(seed)

    rhos = []
    for _ in range(n_splits):
        a, b = _random_halves(units, rng)
        ap_a = asoc[asoc["mgroupid"].isin(a)].groupby("city")["punishment"].mean()
        ap_b = asoc[asoc["mgroupid"].isin(b)].groupby("city")["punishment"].mean()
        idx = ap_a.index.intersection(ap_b.index)
        rhos.append(spearmanr(ap_a[idx], ap_b[idx]).statistic)

    rhos = np.array(rhos)
    reliability = 2 * rhos.mean() / (1 + rhos.mean())          # Spearman-Brown
    return {
        "spearman_median": float(np.median(rhos)),
        "spearman_p05": float(np.percentile(rhos, 5)),
        "spearman_p95": float(np.percentile(rhos, 95)),
        "reliability_full": float(reliability),
        "ceiling": float(np.sqrt(reliability)),
    }


def split_half_slope(df: pd.DataFrame, predictor: str = "civic",
                     n_splits: int = 50, seed: int = 0) -> dict:
    """Stability of the antisocial-punishment slope on half-samples.

    Reports the distribution of the Tobit slope estimated on random halves (a
    subsampling spread), to inform the pre-registered TOST equivalence margin.
    The complementary-half *correlation* is deliberately not reported — it is
    mechanically negative for complementary partitions of a fixed sample.
    """
    units = df[(df["p"] == "P-experiment") & (~df["negdev"])][["city", "mgroupid"]].drop_duplicates()
    rng = np.random.default_rng(seed)

    slopes = []
    for _ in range(n_splits):
        for half in _random_halves(units, rng):
            slopes.append(tobit(df[df["mgroupid"].isin(half)], [predictor]).get(predictor))

    slopes = np.array(slopes)
    full = tobit(df, [predictor])
    return {
        "half_mean": float(slopes.mean()),
        "half_sd": float(slopes.std()),
        "half_p05": float(np.percentile(slopes, 5)),
        "half_p95": float(np.percentile(slopes, 95)),
        "full_slope": full.get(predictor),
        "full_se": float(full.se[full.names.index(predictor)]),
    }


def same_country_floor(df: pd.DataFrame, pair=("Zurich", "St. Gallen")) -> dict:
    """Within-country AP gap: the floor on what country-level values can explain.

    The two Swiss pools share country-level civic and rule-of-law scores, so any
    AP difference between them is, by construction, unexplainable by a country-
    level predictor — an empirical lower bound on irreducible residual variation.
    """
    ap = ap_by_pool(df)
    civic = df.groupby("city")["civic"].first()
    rol = df.groupby("city")["ruleoflaw"].first()
    gap = abs(ap[pair[0]] - ap[pair[1]])
    ap_range = ap.max() - ap.min()
    return {
        "pair": pair,
        "ap": {c: float(ap[c]) for c in pair},
        "predictors_identical": bool(civic[pair[0]] == civic[pair[1]]
                                     and rol[pair[0]] == rol[pair[1]]),
        "ap_gap": float(gap),
        "ap_range": float(ap_range),
        "gap_pct_of_range": float(100 * gap / ap_range),
    }


# --------------------------------------------------------------------------- #
# Punisher-type mixture (N / F / AF) — Bruhin, Janizzi & Thöni (2020) target
# --------------------------------------------------------------------------- #
def subject_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Per-subject *frequency* of punishing each deviation class (P experiment).

    ``fr_freq`` / ``ap_freq`` are the share of free-riding / non-negative dyads on
    which the subject assigned any punishment. These map onto the three types:
    N ≈ (0, 0) — never punishes; F ≈ (>0, 0) — punishes only free-riders;
    AF ≈ (>0, >0) — also punishes cooperators. Subjects who never faced a given
    deviation sign get 0 for that class.
    """
    p = df[df["p"] == "P-experiment"].copy()
    p["punished"] = (p["punishment"] > 0).astype(float)
    fr = p[p["negdev"]].groupby(["city", "subjectid"])["punished"].mean()
    ap = p[~p["negdev"]].groupby(["city", "subjectid"])["punished"].mean()
    prof = pd.concat([fr.rename("fr_freq"), ap.rename("ap_freq")], axis=1)
    return prof.fillna(0.0).reset_index()


def fit_type_mixture(df: pd.DataFrame, seed: int = 0) -> dict:
    """Classify subjects into N / F / AF punisher types.

    Procedure: the **N** type is defined exactly as subjects who never punish
    anyone (this recovers Bruhin's 17.7% with no tuning — the N type *is* the
    never-punishers). Among punishers, a 2-component 1-D Gaussian mixture on the
    antisocial-punishment frequency separates **F** (punishes free-riders only)
    from **AF** (also punishes cooperators).

    CAVEAT: this is a transparent proxy for Bruhin, Janizzi & Thöni's (2020)
    decision-level random-utility finite mixture, whose estimation code was not
    deposited. The N share and the *structure* (sign of the per-pool π_AF ↔ AP
    correlation) reproduce; the F/AF split is approximate and tends to over-assign
    AF, because aggregate frequencies cannot separate occasional from systematic
    antisocial punishment the way a decision-level error model does. Exact
    proportions require Bruhin's procedure (Job-B item, needs their package).
    """
    prof = subject_profiles(df)
    never = (prof["fr_freq"] == 0) & (prof["ap_freq"] == 0)
    prof["type"] = "N"

    punishers = prof[~never]
    labels, means = _gaussian_mixture_em(punishers[["ap_freq"]].to_numpy(), k=2, seed=seed)
    high = int(np.argmax(means[:, 0]))
    prof.loc[punishers.index, "type"] = np.where(labels == high, "AF", "F")

    props = prof["type"].value_counts(normalize=True)
    af_share = prof.groupby("city").apply(
        lambda g: (g["type"] == "AF").mean(), include_groups=False)
    ap = ap_by_pool(df).reindex(af_share.index)
    return {
        "proportions": {t: float(props.get(t, 0.0)) for t in ["N", "F", "AF"]},
        "af_vs_ap_rho": float(spearmanr(af_share, ap).statistic),
        "profiles": prof,
    }


def _gaussian_mixture_em(x, k=3, iters=200, seed=0):
    """Minimal diagonal-covariance Gaussian mixture (EM). Returns (labels, means)."""
    rng = np.random.default_rng(seed)
    n, d = x.shape
    means = x[rng.choice(n, k, replace=False)].astype(float)
    var = np.tile(x.var(0) + 1e-6, (k, 1))
    weights = np.full(k, 1.0 / k)

    log2pi = np.log(2 * np.pi)
    for _ in range(iters):
        # E-step: responsibilities via log-densities (diagonal Gaussian).
        logp = np.empty((n, k))
        for c in range(k):
            logp[:, c] = (np.log(weights[c])
                          - 0.5 * (((x - means[c]) ** 2 / var[c]).sum(1)
                                   + np.log(var[c]).sum() + d * log2pi))
        logp -= logp.max(1, keepdims=True)
        resp = np.exp(logp)
        resp /= resp.sum(1, keepdims=True)

        # M-step.
        nk = resp.sum(0) + 1e-9
        weights = nk / n
        new_means = (resp.T @ x) / nk[:, None]
        for c in range(k):
            var[c] = (resp[:, c] @ ((x - new_means[c]) ** 2)) / nk[c] + 1e-6
        if np.allclose(new_means, means, atol=1e-8):
            means = new_means
            break
        means = new_means
    return resp.argmax(1), means


# --------------------------------------------------------------------------- #
# Guards: published figures, asserted so the pipeline fails loudly if it drifts
# --------------------------------------------------------------------------- #
def run_guards(df: pd.DataFrame) -> None:
    """Assert the audit-verified numbers; raise AssertionError on any drift."""
    def close(label, got, want, tol):
        assert abs(got - want) <= tol, f"{label}: got {got:.4f}, expected {want} (±{tol})"
        print(f"  ok  {label:<34} {got:.3f}  (paper {want})")

    print("Descriptive / correlation guards")
    ap = ap_by_pool(df)
    close("AP min (Boston)", ap.iloc[0], 0.081, 0.01)
    close("AP max (Muscat)", ap.iloc[-1], 1.199, 0.01)
    cP = pool_contribution(df, "P")
    close("contribution P min", cP.min(), 5.70, 0.05)
    close("contribution P max", cP.max(), 17.98, 0.05)
    s = spans(df)
    close("span P", s["P"], 12.3, 0.1)
    close("span N", s["N"], 6.6, 0.1)
    nrm = normalized_cooperation(df)
    close("normalized ratio", nrm["ratio"], 3.1, 0.1)
    civ = df.groupby("city")["civic"].first()
    close("civic mean", civ.mean(), 8.53, 0.01)
    cor = correlations(df)
    close("rho AP~contribution", cor["ap_vs_contribution"], -0.90, 0.01)
    close("rho AP~rel.increase", cor["ap_vs_relative_increase"], -0.76, 0.01)
    close("rho period1~AP", cor["period1_vs_ap"], -0.78, 0.01)

    print("Nonparametric test guards (unit = mgroupid)")
    for cond, want in [("P", 113.1), ("N", 46.5)]:
        h, _, _ = kruskal_pools(df, cond)
        close(f"Kruskal-Wallis {cond}", h, want, 0.2)
    n_sig, _ = wilcoxon_pn(df)
    assert n_sig == 11, f"Wilcoxon P>N: got {n_sig}/16, expected 11/16"
    print(f"  ok  {'Wilcoxon P>N significant':<34} {n_sig}/16  (paper 11/16)")

    print("Table 2 interval-regression guards (antisocial punishment)")
    close("Tobit civic (alone)", tobit(df, ["civic"]).get("civic"), -1.09, 0.02)
    close("Tobit ruleoflaw (alone)", tobit(df, ["ruleoflaw"]).get("ruleoflaw"), -0.64, 0.02)
    fit_both = tobit(df, ["ruleoflaw", "civic"])
    close("Tobit civic (with RoL)", fit_both.get("civic"), -0.74, 0.02)
    assert fit_both.n == 19850, f"antisocial N: got {fit_both.n}, expected 19850"
    print(f"  ok  {'antisocial dyad N':<34} {fit_both.n}  (paper 19850)")

    print("Table 1 guards (cooperation ~ punishment, group-level OLS)")
    t1 = table1(df)
    close("OLS period-1 contribution", t1.get("c1"), 0.78, 0.02)
    close("OLS free-riding punishment", t1.get("punnegdev"), 0.52, 0.02)
    close("OLS antisocial punishment", t1.get("punnonnegdev"), -2.25, 0.02)
    assert t1.n == 273, f"Table 1 N groups: got {t1.n}, expected 273"
    print(f"  ok  {'group N (contrib variation)':<34} {t1.n}  (paper 273)")
    print("All guards passed.\n")


def main() -> None:
    df = load()
    print(f"Loaded {len(df):,} dyad-rows | {df['subjectid'].nunique()} subjects "
          f"| {df['city'].nunique()} pools\n")
    run_guards(df)

    print("AP ordering (human validation target):")
    for city, val in ap_by_pool(df).items():
        print(f"  {city:<18} {val:.3f}")

    print("\nTable 2 — antisocial punishment, predictors + RoL:")
    print(tobit(df, ["ruleoflaw", "civic"]).summary().loc[["ruleoflaw", "civic"]])

    print("\nSplit-half noise floor (item 45 — sets the gate threshold):")
    order = split_half_ordering(df)
    print(f"  AP ordering: split-half Spearman median {order['spearman_median']:.3f} "
          f"(5-95% [{order['spearman_p05']:.2f}, {order['spearman_p95']:.2f}])")
    print(f"    full-length reliability {order['reliability_full']:.3f} "
          f"-> sim~human ordering ceiling ~{order['ceiling']:.3f} (can't gate above this)")
    slope = split_half_slope(df)
    print(f"  slope (civic): half-sample mean {slope['half_mean']:.3f}, SD {slope['half_sd']:.3f} "
          f"(full {slope['full_slope']:.3f}, cluster-SE {slope['full_se']:.3f})")
    floor = same_country_floor(df)
    print(f"  Zurich/St.Gallen (identical predictors={floor['predictors_identical']}): "
          f"AP gap {floor['ap_gap']:.3f} = {floor['gap_pct_of_range']:.1f}% of range "
          f"-> country-level values can explain ~{100 - floor['gap_pct_of_range']:.0f}% of the AP spread")

    print("\nPunisher-type mixture (proxy for Bruhin 2020; structure only):")
    mix = fit_type_mixture(df)
    for t in ["N", "F", "AF"]:
        print(f"  {t:<3} {mix['proportions'][t]*100:5.1f}%")
    print(f"  Bruhin target: N 17.7%  F 52.0%  AF 30.3%")
    print(f"  per-pool rho(pi_AF, AP) = {mix['af_vs_ap_rho']:+.3f}  (must be > 0)")


if __name__ == "__main__":
    main()
