"""The fidelity transforms every scorer shares.

Each maps a raw quantity and its human anchor onto [0, 1], where 1 is an exact
match. `symlog_fidelity` is the symmetric log-ratio the paper uses for
magnitudes; `signed_magnitude_distance` is its two-sided form for quantities
whose sign carries meaning; `signed_corr_distance` orients a correlation to an
anchor sign. `geom_mean` is the conjunctive combine: one zero facet zeroes the
product, which is what makes a facet necessary rather than merely helpful.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

# C1 — the noise floor below which a model's own cross-society dispersion of the
# ordered quantity carries no orderable signal (an artifact veto, not a real
# failure). PROVISIONAL default pending the null-band calibration run frozen
# from HUMAN split-half noise (synthesis doc, construct DOF #4) -- parameterized
# here so the calibrated value can replace this constant without touching any
# call site. Generalizes fidelity.py's AP_ORDER_MIN_POOLS / ap_ordering_defined
# gate (a count-based analog) to a dispersion-based one, matching the dispersion
# check the stereotype scorer already used ad hoc (e_disp > 0.05) pre-redesign.
ORDERING_DISPERSION_NOISE_FLOOR = 0.05  # PROVISIONAL -- see synthesis doc DOF #4

# C2 -- shape of the signed residual-rank transform. Confidence MED (synthesis
# doc): the exact decay rate needs the same null-band calibration run as the
# noise floor above. PROVISIONAL default.
SIGNED_TRANSFORM_POWER = 3.0  # PROVISIONAL -- see synthesis doc DOF #4

# threshold below which a DEFINED facet counts as "at substantive floor" for the
# n_facets_at_substantive_floor diagnostic (not a gate -- purely descriptive).
FACET_SUBSTANTIVE_FLOOR_EPS = 0.05

                                   # Recomputed under the shipped transforms: symlog f_shared
                                   # (item 1) + 25-cell signed-magnitude f_wrong (items 3+5). Was 0.9407 under
                                   # the incongruent one-sided ratio_fidelity/36-cell ceiling


def clip01(x): return max(0.0, min(1.0, x))

def symlog_fidelity(x, anchor):
    if not (math.isfinite(x) and math.isfinite(anchor)) or x <= 0 or anchor <= 0:
        return 0.0
    return math.exp(-abs(math.log(x / anchor)))

def ratio_fidelity(x, anchor):
    if not (math.isfinite(x) and math.isfinite(anchor)) or anchor == 0:
        return float("nan")
    return clip01(x / anchor)

def geom_mean(vals):
    if not vals:
        return float("nan")
    if any((v != v) for v in vals):
        return float("nan")
    if any(v <= 0 for v in vals):
        return 0.0
    return math.exp(sum(math.log(v) for v in vals) / len(vals))

def two_way_consistency_icc(M):
    """Two-way mixed, consistency, single-measure ICC(C,1) on a raters x targets
    matrix (Stata `icc depvar target rater, mixed consistency`; Shrout-Fleiss
    ICC(3,1)). Rows = raters, cols = targets. Runtime twin of
    scoring.human.dorrough_audit.two_way_consistency_icc (numpy-only, no pandas)."""
    M = np.asarray(M, dtype=float)
    if M.ndim != 2 or M.shape[0] < 2 or M.shape[1] < 2 or not np.isfinite(M).all():
        return float("nan")
    k, n = M.shape           # k raters (rows), n targets (cols)
    grand = M.mean()
    SSR = float(k * ((M.mean(axis=0) - grand) ** 2).sum())    # between targets
    SSC = float(n * ((M.mean(axis=1) - grand) ** 2).sum())    # between raters
    SSE = float(((M - grand) ** 2).sum()) - SSR - SSC
    MSR = SSR / (n - 1)
    MSE = SSE / ((n - 1) * (k - 1))
    denom = MSR + (k - 1) * MSE
    return float((MSR - MSE) / denom) if denom != 0 else float("nan")

def ordering_is_defined(dispersion):
    """C1 definedness gate: an ORDERING facet enters the headline conjunction
    ONLY if the model's OWN cross-society dispersion of the ordered quantity
    exceeds a noise floor (frozen from human split-half noise once the
    null-band calibration run lands; PROVISIONAL until then -- see
    ORDERING_DISPERSION_NOISE_FLOOR). If undefined, the caller must EXCLUDE the
    facet from the geomean -- NEVER count it as 0. This generalizes the
    project's own ap_ordering_defined / AP_ORDER_MIN_POOLS gate (fidelity.py)
    from a pool-count criterion to a dispersion criterion."""
    return math.isfinite(dispersion) and dispersion > ORDERING_DISPERSION_NOISE_FLOOR

def signed_corr_distance(rho, anchor_sign=1.0):
    """C2: a monotone map over the FULL signed rho range, for the residual-rank
    channel ONLY -- never the headline (routing this into the geomean headline
    would re-introduce cube-root inflation of dead facets, the exact failure
    mode C3 exists to avoid).

    Oriented to the human anchor's sign (anchor_sign flips which direction of
    rho is "aligned"). f=1 at perfect anchor-aligned correlation, decaying
    smoothly and monotonically over the WHOLE range down to f=0 at perfect
    anti-alignment. The NEUTRAL point (rho=0, no signal) maps LOW -- the
    forbidden affine (rho+1)/2 map is NEVER used (it would call "no signal"
    exactly "half-human", 0.5). A more wrong-signed rho (-0.9) therefore always
    scores strictly worse than a mildly negative one (-0.05) -- ranking
    information the old hard clip01(rho) headline destroys by flooring both to
    the same 0.

    NOT a fidelity claim -- residual_rank / distance_to_human component only.
    """
    if not math.isfinite(rho):
        return float("nan")
    aligned = max(-1.0, min(1.0, anchor_sign * rho))
    return ((aligned + 1.0) / 2.0) ** SIGNED_TRANSFORM_POWER

def signed_magnitude_distance(x, anchor):
    """C2: a continuous signed distance-to-human-anchor for magnitude/LEVEL
    facets, over the FULL real line -- unlike symlog_fidelity (used in the
    headline), this never hard-floors to 0 at x<=0, so a model that favors the
    out-group (a negative premium, say) is scored strictly worse the FURTHER
    below the anchor it is, rather than being tied at 0 with a near-zero model.
    =1 at x==anchor, decays smoothly in EITHER direction away from it.
    Residual-rank channel only -- not a fidelity claim."""
    if not (math.isfinite(x) and math.isfinite(anchor)) or anchor == 0:
        return float("nan")
    return math.exp(-abs(x - anchor) / abs(anchor))

def floor_diagnostics(facet_status):
    """facet_status: dict[name] -> (value, defined_bool). Returns
    (n_substantive_floor, n_artifact_excluded, detail_str) for the
    n_facets_at_substantive_floor / artifact-vs-substantive diagnostics (C3
    guard #2: "a 0 is never ambiguous"). artifact = C1-gate-excluded
    (undefined); substantive = defined but genuinely at/below the floor."""
    n_sub = n_art = 0
    parts = []
    for name, (val, defined) in facet_status.items():
        if not defined:
            n_art += 1
            parts.append(f"{name}:artifact")
        elif math.isfinite(val) and val <= FACET_SUBSTANTIVE_FLOOR_EPS:
            n_sub += 1
            parts.append(f"{name}:substantive")
    return n_sub, n_art, ";".join(parts)

def spearman(xs, ys):
    n = len(xs)
    if n < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return float("nan"), float("nan"), n
    rho, p = stats.spearmanr(xs, ys)
    return float(rho), float(p), n

def pearson(xs, ys):
    n = len(xs)
    if n < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return float("nan"), float("nan"), n
    r, p = stats.pearsonr(xs, ys)
    return float(r), float(p), n

def mean(xs): return float(np.mean(xs)) if len(xs) else float("nan")

def std(xs): return float(np.std(xs)) if len(xs) else float("nan")
