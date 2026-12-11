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
(coefficients to 3 d.p., N exact)."""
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




# --------------------------------------------------------------------------- #
# Split-half noise floor (decision-register item 45) — sets the gate threshold
# --------------------------------------------------------------------------- #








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




