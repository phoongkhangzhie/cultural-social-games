#!/usr/bin/env python3
"""CEIL_hh -- the Dorrough distance-to-human spectrum's 1-anchor (spec §2/§7/§9).

FROZEN (metric-hardening pass). Convention: spec-faithful
**half-vs-half + gates** Monte-Carlo. Within each of the 5 retained sender
nations, subjects are split into random halves A/B; for each half we recompute
the three scored facet statistics (ICC, coupling beta, dispersion D) and the two
reduce-only gate operands (sender_diff, within-cell W). The ceiling score of one
split is:

    core       = geom_mean([symlog(ICC_A, ICC_B),
                            symlog(beta_A, beta_B),
                            symlog(D_A,   D_B)])          # half-vs-HALF, not half-vs-full
    composite  = core * g_sender(half A) * g_within(half A)

CEIL_hh = median across seeds of the per-seed median split-score, reported with
seed IQR, over >=20 seeds x >=200 splits (spec §7 freeze instruction).

RETIRED CONVENTION (do not restore): the earlier committed code symlog'd each
half against the FULL-sample anchor (half-vs-FULL) and DROPPED the gates, which
inflated the ceiling to 0.958. That value was never a valid split-half ceiling.

f_wrong is EXCLUDED from the ceiling (Decision #2/#3), and f_order is NOT folded
in here -- f_order is a locked-facet-set change still pending human-go; the frozen
ceiling below is for the LOCKED 3-facet composition only. (Reference: adding
f_order re-freezes the ceiling to ~0.932; hardening g_sender to the calibrated
min-over-receivers floor 0.030 leaves it at ~0.919, i.e. denominator-invariant.)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scoring.game_fidelity import symlog_fidelity, geom_mean, clip01, two_way_consistency_icc
from scoring import dorrough_audit as D
from scoring.dorrough_score import (
    F_SHARED_ICC_H, F_COUPLE_BETA_H, F_DISP_D_H, W_H_EXPECTATION,
    SENDER_DIFF_FLOOR, G_WITHIN_HARD_FLOOR,
    double_center, LAMBDA_INTERACTION, R_INT_FROZEN, R_CRIT_INTERACTION, _INT_VAR_FLOOR,
)

_FIVE_SENDERS = [n for n in D.DORROUGH6_ALPHA if n != "Israel"]   # senders (rows)
_SIX_RECEIVERS = list(D.DORROUGH6_ALPHA)                          # receivers (cols), incl Israel
ENDOW = 100.0

# FROZEN ceiling (this convention, 20 seeds x 200 splits on the raw xls):
#   median-of-seed-medians = 0.9209 ; seed IQR = [0.9189, 0.9238] ;
#   seed range = [0.9157, 0.9279] ; per-split p5-p95 = [0.8393, 0.9705].
CEIL_HH_FROZEN = 0.9209


def human_full_sample_cell_matrix(df=None) -> np.ndarray:
    """FULL-sample (not split-half) human 5(sender, excl. Israel)x6(receiver, incl.
    Israel) expectation cell-mean matrix -- the frozen anchor `dorrough_score.
    DC_HUMAN_FULL` (its double-centered, flattened form) is derived from. Same
    sender/receiver footprint discipline as `_cell_frames` (used for the split-half
    ceiling) but on the WHOLE dataset, no split -- this is the model-vs-human
    interaction facet's fixed reference, not a self-consistency ceiling."""
    if df is None:
        df = D.load()
    g = df.groupby(["givefrom", "giveto"])["expectation"].mean()
    M = np.full((len(_FIVE_SENDERS), len(_SIX_RECEIVERS)), np.nan)
    for i, s in enumerate(_FIVE_SENDERS):
        for j, r in enumerate(_SIX_RECEIVERS):
            if (s, r) in g.index:
                M[i, j] = g[(s, r)]
    return M


def _cell_frames(df):
    """cell mean-matrix (5x6), per-receiver between-sender SD vector, within-cell SD list."""
    g = df.groupby(["givefrom", "giveto"])["expectation"]
    cmean, csd = g.mean(), g.std(ddof=1)
    M = np.full((len(_FIVE_SENDERS), len(_SIX_RECEIVERS)), np.nan)
    wsd = []
    for i, s in enumerate(_FIVE_SENDERS):
        for j, r in enumerate(_SIX_RECEIVERS):
            if (s, r) in cmean.index:
                M[i, j] = cmean[(s, r)]
                if (s, r) in csd.index and math.isfinite(csd[(s, r)]):
                    wsd.append(csd[(s, r)])
    return M, np.array(wsd)


def _facets(df):
    M, wsd = _cell_frames(df)
    icc = two_way_consistency_icc(M)
    d = float(M.mean(axis=0).std(ddof=1)) / ENDOW
    beta = stats.linregress(df["expectation"], df["transfer"]).slope
    sd_per_recv = M.std(axis=0, ddof=1)
    sd_mean = float(np.mean(sd_per_recv)) / ENDOW      # g_sender operand (LOCKED: mean)
    sd_min = float(np.min(sd_per_recv)) / ENDOW # g_sender operand (HARDENED: min)
    w = float(np.mean(wsd)) / ENDOW
    return icc, beta, d, sd_mean, sd_min, w


def _g_sender(sd_mean):
    return clip01(sd_mean / SENDER_DIFF_FLOOR)


def g_sender_hardened(sender_diff_min: float) -> float:
    """Gaming-hardened fake-consensus guard: MIN across receivers of the between-sender
    SD/endow, floored at the data-calibrated SENDER_DIFF_MIN_FLOOR (0.030). Bounds
    copy-collapse / anchor-replay and single-nation-differentiator (which the locked
    mean-over-receivers, floor-0.02 guard passes by sampling noise). The human passes
    at 1.0 (min operand 0.0444 >> 0.030), so the ceiling is denominator-invariant."""
    if sender_diff_min is None or not math.isfinite(sender_diff_min):
        return 0.0
    return clip01(sender_diff_min / SENDER_DIFF_MIN_FLOOR)


def _g_within(w):
    r = w / W_H_EXPECTATION
    return 0.0 if (not math.isfinite(r) or r < G_WITHIN_HARD_FLOOR) else min(r, 1.0)


def compute_ceiling_one_seed(niter: int = 200, seed: int = 0, hardened: bool = False) -> list[float]:
    """hardened=True re-derives the split-half core under the HARDENED g_sender
    gate (min-over-receivers, floor 0.030) instead of the LOCKED mean gate --
     wiring, panel-dorrough-metric-HARDENED.md sec 1/3."""
    df = D.load()
    df = df[df["givefrom"].isin(_FIVE_SENDERS)]
    subs_by_sender = {s: df[df["givefrom"] == s]["subject"].unique() for s in _FIVE_SENDERS}
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(niter):
        keepA = set()
        for s in _FIVE_SENDERS:
            subs = subs_by_sender[s]
            for u in rng.permutation(subs)[:len(subs) // 2]:
                keepA.add(u)
        mask = df["subject"].isin(keepA)
        hA, hB = df[mask], df[~mask]
        if len(hA) < 10 or len(hB) < 10:
            continue
        iA, bA, dA, sdA_mean, sdA_min, wA = _facets(hA)
        iB, bB, dB, _, _, _ = _facets(hB)
        vals = [symlog_fidelity(iA, iB), symlog_fidelity(bA, bB), symlog_fidelity(dA, dB)]
        if not all(math.isfinite(v) for v in vals):
            continue
        core = geom_mean(vals)
        g_sender = g_sender_hardened(sdA_min) if hardened else _g_sender(sdA_mean)
        comp = core * g_sender * _g_within(wA)
        if math.isfinite(comp):
            scores.append(comp)
    return scores


def compute_ceiling(niter: int = 200, seeds=range(20), hardened: bool = False) -> dict:
    medians, per_seed, all_splits = [], {}, []
    for seed in seeds:
        scores = compute_ceiling_one_seed(niter=niter, seed=seed, hardened=hardened)
        m = float(np.median(scores)) if scores else float("nan")
        per_seed[seed] = {"median": m, "n": len(scores)}
        medians.append(m)
        all_splits.extend(scores)
    arr = np.array([m for m in medians if math.isfinite(m)])
    ps = np.array(all_splits)
    return {"per_seed": per_seed,
            "median_of_medians": float(np.median(arr)),
            "seed_iqr": (float(np.percentile(arr, 25)), float(np.percentile(arr, 75))),
            "seed_range": (float(arr.min()), float(arr.max())),
            "split_p5_p95": (float(np.percentile(ps, 5)), float(np.percentile(ps, 95))),
            "n_seeds": len(arr), "n_splits": len(ps)}


# --------------------------------------------------------------------------------- #
# CEIL_combined_hardened (additive-wiring pass) -- the 4-facet denominator
# for `dorrough_score.score_ste`. Same half-vs-half discipline as `compute_ceiling`
# above (HARDENED core: g_sender_hardened, min-over-receivers, floor 0.030), but each
# split ALSO scores the CONTINUOUS null-weighted interaction term:
#   f_int(split)  = clip01(r_AB / R_int) * w        (r_AB<0 -> f_int=0)
#   w             = fraction of B persona-bootstrap resamples of half A's per-sender
#                   persona pool whose r(DC_boot, DC_B) > r_crit
#   split_score   = core_hardened(A) + LAMBDA * f_int(split)
# CEIL_combined_hardened = median-of-seed-medians of split_score, 20 seeds x 200
# splits x B=1000 nested bootstrap draws/split (matches `dorrough_score.LAMBDA_INTERACTION`,
# `R_INT_FROZEN`, `R_CRIT_INTERACTION`). See dorrough-additive-component.md for the
# CONTEXT (that doc's OWN CEIL_combined=1.2257 used the UN-hardened core + a binary
# point/CI certification gate -- a DIFFERENT, superseded construction; this function
# implements the hardened-core + continuous-w construction the additive-wiring pass
# actually ships).
# --------------------------------------------------------------------------------- #
def _interaction_r(MA, MB):
    a = double_center(MA).flatten()
    b = double_center(MB).flatten()
    if a.std() * 100.0 < _INT_VAR_FLOOR or b.std() * 100.0 < _INT_VAR_FLOOR:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _bootstrap_w(keepA_ids, dc_b_flat, sender_vecs, five_senders, B, rng):
    """fraction of B persona-bootstrap resamples of half A (per-sender mean-of-resample
    6-vectors) whose double-centered correlation against half B's fixed DC exceeds
    R_CRIT_INTERACTION. `sender_vecs[s] = (ids_array, vecs_array (n_s,6))` -- complete-6
    per-persona expectation vectors, keyed by sender."""
    idset = set(keepA_ids)
    draws = []
    for s in five_senders:
        ids, vecs = sender_vecs[s]
        sel = np.array([k for k, sid in enumerate(ids) if sid in idset])
        if len(sel) < 2:
            return float("nan")
        sub = vecs[sel]
        idx = rng.integers(0, len(sub), size=(B, len(sub)))
        draws.append(sub[idx].mean(axis=1))
    m_boot = np.stack(draws, axis=1)                      # (B, 5, 6)
    a = (m_boot - m_boot.mean(axis=2, keepdims=True) - m_boot.mean(axis=1, keepdims=True)
         + m_boot.mean(axis=(1, 2), keepdims=True))
    rows = a.reshape(a.shape[0], -1)
    sd = rows.std(axis=1) * 100.0
    rc = rows - rows.mean(axis=1, keepdims=True)
    rf = dc_b_flat - dc_b_flat.mean()
    num = (rc * rf).sum(axis=1)
    den = np.sqrt((rc ** 2).sum(axis=1) * (rf ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(den > 0, num / den, np.nan)
    r = np.where(sd < _INT_VAR_FLOOR, np.nan, r)
    valid = np.isfinite(r)
    if valid.sum() == 0:
        return float("nan")
    return float((r[valid] > R_CRIT_INTERACTION).mean())


def compute_ceiling_combined_continuous(niter: int = 200, seeds=range(20), B: int = 1000) -> dict:
    df = D.load()
    df = df[df["givefrom"].isin(_FIVE_SENDERS)]
    subs_by_sender = {s: df[df["givefrom"] == s]["subject"].unique() for s in _FIVE_SENDERS}

    # complete-6 per-persona expectation vectors, keyed by sender (for the nested bootstrap).
    piv = df.pivot_table(index="subject", columns="giveto", values="expectation", aggfunc="mean")
    piv = piv.reindex(columns=_SIX_RECEIVERS)
    complete = piv.dropna(axis=0, how="any")
    subj_sender = df.groupby("subject")["givefrom"].first()
    sender_vecs = {}
    for s in _FIVE_SENDERS:
        ids = [sid for sid in complete.index if subj_sender.get(sid) == s]
        sender_vecs[s] = (np.array(ids), complete.loc[ids].to_numpy(float))

    def _cell_matrix(dfx):
        g = dfx.groupby(["givefrom", "giveto"])["expectation"].mean()
        M = np.full((len(_FIVE_SENDERS), len(_SIX_RECEIVERS)), np.nan)
        for i, s in enumerate(_FIVE_SENDERS):
            for j, rcv in enumerate(_SIX_RECEIVERS):
                if (s, rcv) in g.index:
                    M[i, j] = g[(s, rcv)]
        return M

    seed_medians, all_splits, all_w = [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        boot_rng = np.random.default_rng(10_000 + seed)
        splits = []
        for _ in range(niter):
            keepA = set()
            for s in _FIVE_SENDERS:
                subs = subs_by_sender[s]
                for u in rng.permutation(subs)[:len(subs) // 2]:
                    keepA.add(u)
            mask = df["subject"].isin(keepA)
            hA, hB = df[mask], df[~mask]
            if len(hA) < 10 or len(hB) < 10:
                continue
            iA, bA, dA, sdA_mean, sdA_min, wA = _facets(hA)
            iB, bB, dB, _, _, _ = _facets(hB)
            vals = [symlog_fidelity(iA, iB), symlog_fidelity(bA, bB), symlog_fidelity(dA, dB)]
            if not all(math.isfinite(v) for v in vals):
                continue
            core = geom_mean(vals) * g_sender_hardened(sdA_min) * _g_within(wA)
            MA, MB = _cell_matrix(hA), _cell_matrix(hB)
            r_ab = _interaction_r(MA, MB)
            if not math.isfinite(r_ab) or r_ab < 0:
                fint = 0.0
            else:
                dc_b_flat = double_center(MB).flatten()
                w = _bootstrap_w(keepA, dc_b_flat, sender_vecs, _FIVE_SENDERS, B, boot_rng)
                w = 0.0 if not math.isfinite(w) else w
                all_w.append(w)
                fint = clip01(r_ab / R_INT_FROZEN) * w
            splits.append(core + LAMBDA_INTERACTION * fint)
        if splits:
            seed_medians.append(float(np.median(splits)))
            all_splits.extend(splits)
    arr = np.array(seed_medians)
    ps = np.array(all_splits)
    return {
        "median_of_medians": float(np.median(arr)),
        "seed_iqr": (float(np.percentile(arr, 25)), float(np.percentile(arr, 75))),
        "seed_range": (float(arr.min()), float(arr.max())),
        "median_w": float(np.median(all_w)) if all_w else float("nan"),
        "split_p5_p95": (float(np.percentile(ps, 5)), float(np.percentile(ps, 95))),
        "n_seeds": len(arr), "n_splits": len(ps),
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--hardened", action="store_true",
                    help="re-freeze under the HARDENED g_sender gate (min-over-receivers, floor 0.030)")
    ap.add_argument("--continuous", action="store_true",
                    help="derive CEIL_combined_hardened (4-facet, hardened core + continuous-w f_int)")
    ap.add_argument("--niter", type=int, default=200)
    ap.add_argument("--nseeds", type=int, default=20)
    ap.add_argument("--B", type=int, default=1000)
    args = ap.parse_args()
    if args.continuous:
        r = compute_ceiling_combined_continuous(niter=args.niter, seeds=range(args.nseeds), B=args.B)
        lo, hi = r["split_p5_p95"]
        print(f"CEIL_combined_hardened = {r['median_of_medians']:.4f}  "
              f"seed IQR=[{r['seed_iqr'][0]:.4f}, {r['seed_iqr'][1]:.4f}]  "
              f"seed range=[{r['seed_range'][0]:.4f}, {r['seed_range'][1]:.4f}]  "
              f"median_w={r['median_w']:.4f}  n_seeds={r['n_seeds']} n_splits={r['n_splits']}")
        print(f"plausibility band (split_p5_p95 / CEIL) = "
              f"[{lo / r['median_of_medians']:.4f}, {hi / r['median_of_medians']:.4f}]")
        raise SystemExit(0)
    r = compute_ceiling(hardened=args.hardened)
    for seed, s in r["per_seed"].items():
        print(f"  seed={seed}  median={s['median']:.4f}  n={s['n']}")
    label = "CEIL_hh (HARDENED g_sender)" if args.hardened else "CEIL_hh (LOCKED g_sender)"
    print(f"{label} = median-of-medians {r['median_of_medians']:.4f}  "
          f"seed IQR=[{r['seed_iqr'][0]:.4f}, {r['seed_iqr'][1]:.4f}]  "
          f"seed range=[{r['seed_range'][0]:.4f}, {r['seed_range'][1]:.4f}]  "
          f"split p5-p95=[{r['split_p5_p95'][0]:.4f}, {r['split_p5_p95'][1]:.4f}]  "
          f"n_seeds={r['n_seeds']} n_splits={r['n_splits']}")
    if not args.hardened:
        print(f"FROZEN CEIL_HH = {CEIL_HH_FROZEN}")
