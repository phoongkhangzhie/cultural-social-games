#!/usr/bin/env python3
"""Per-model WEIRD fidelity-gradient analysis.

Tests whether a model's *fidelity to humans* degrades with a country's cultural
distance from the US (the WEIRD claim). For each (model, dv, country) we compute
two per-country deviations of the model from the human behavioural baseline:

  mean deviation  (Glass-style):  Delta_c   = (mu_model,c - mu_human,c) / sigma_human,c
  spread deviation (log VR):      lnVR_c     = ln(sigma_model,c / sigma_human,c)

Per (model, dv) we correlate the MAGNITUDE |Delta_c| and |lnVR_c| against
`cfst_from_us` across that game's countries (Spearman rho + p). A positive rho
means fidelity degrades with distance from the US (the WEIRD prediction).
We also record the SIGNED gradients (rho of signed Delta_c / lnVR_c) as
secondary columns.

Scope: Herrmann (contribution_N, contribution_P; 14 cities) and Romano
(coop_ingroup, coop_outgroup; 40 nations). Dorrough/CSG is DROPPED as
underpowered (only 5 societies -> a per-model Spearman is noise).

Join gotcha: the axis file labels games `herrmann` / `parochialism` /
`stereotype_recall`; the behaviour file uses `herrmann` / `romano` /
`dorrough`. We map romano<->parochialism. Country names join exactly
(verified: 14/14 Herrmann, 40/40 Romano, zero unmatched).

Undefined points: when a model has sigma_model,c == 0 for a country (identical
responses), lnVR_c is undefined (-inf); that country-point is excluded from the
lnVR gradient only, and kept for the Delta gradient. Human sigma is nonzero for
every country in scope, so Delta_c is always defined.

Memory discipline: sequential single-process, no multiprocessing.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

# Behaviour-game -> axis-game label map (the join gotcha).
GAME_AXIS_LABEL = {"herrmann": "herrmann", "romano": "parochialism"}

# The four variables in scope, grouped by behaviour game.
DVS = {
    "herrmann": ["contribution_N", "contribution_P"],
    "romano": ["coop_ingroup", "coop_outgroup"],
}


def load_axis(path: Path) -> dict[tuple[str, str], float]:
    """Map (axis_game, country) -> cfst_from_us."""
    out: dict[tuple[str, str], float] = {}
    with path.open() as fh:
        for row in csv.DictReader(fh):
            v = row["cfst_from_us"].strip()
            if v == "":
                continue
            out[(row["game"], row["country"])] = float(v)
    return out


def load_behavior(path: Path):
    """Return nested dict: (game, dv, source) -> {country: (mean, sd)}."""
    out: dict[tuple[str, str, str], dict[str, tuple[float, float]]] = {}
    with path.open() as fh:
        for row in csv.DictReader(fh):
            key = (row["game"], row["dv"], row["source"])
            out.setdefault(key, {})[row["country"]] = (
                float(row["mean"]),
                float(row["sd"]),
            )
    return out


def spearman(x: list[float], y: list[float]):
    """Spearman rho + p; needs >=3 points and variation in both vectors."""
    if len(x) < 3:
        return (float("nan"), float("nan"))
    if len(set(x)) < 2 or len(set(y)) < 2:
        return (float("nan"), float("nan"))
    rho, p = spearmanr(x, y)
    return (float(rho), float(p))


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[3]
    mr = root / "methodology" / "metric-redesign"
    ap.add_argument("--axis", type=Path, default=mr / "weird-axis-values.csv")
    ap.add_argument("--behavior", type=Path, default=mr / "raw-behavior-mean-variance.csv")
    ap.add_argument("--out", type=Path, default=mr / "weird-fidelity-gradient-permodel.csv")
    args = ap.parse_args()

    axis = load_axis(args.axis)
    beh = load_behavior(args.behavior)

    # Join verification / report.
    print("=== JOIN VERIFICATION ===")
    for game, axis_label in GAME_AXIS_LABEL.items():
        axis_countries = {c for (g, c) in axis if g == axis_label}
        human = beh.get((game, DVS[game][0], "human"), {})
        beh_countries = set(human)
        missing_axis = beh_countries - axis_countries  # in behaviour, no cfst
        missing_beh = axis_countries - beh_countries  # in axis, no behaviour
        print(
            f"  {game:9s} (axis='{axis_label}'): axis={len(axis_countries)} "
            f"behaviour={len(beh_countries)} "
            f"unmatched_behaviour->axis={sorted(missing_axis)} "
            f"unmatched_axis->behaviour={sorted(missing_beh)}"
        )

    models = sorted(
        {src for (_g, _d, src) in beh if src != "human"}
    )

    rows = []
    for game, axis_label in GAME_AXIS_LABEL.items():
        for dv in DVS[game]:
            human = beh.get((game, dv, "human"), {})
            for model in models:
                mdl = beh.get((game, dv, model))
                if not mdl:
                    continue
                dist_d, abs_d, sgn_d = [], [], []  # for Delta gradient
                dist_v, abs_v, sgn_v = [], [], []  # for lnVR gradient
                for country, (mu_h, sd_h) in human.items():
                    cfst = axis.get((axis_label, country))
                    if cfst is None or country not in mdl:
                        continue
                    mu_m, sd_m = mdl[country]
                    # Glass-style mean deviation (human sd denominator).
                    delta = (mu_m - mu_h) / sd_h
                    dist_d.append(cfst)
                    abs_d.append(abs(delta))
                    sgn_d.append(delta)
                    # log variance-ratio; undefined if model sd == 0.
                    if sd_m > 0:
                        lnvr = math.log(sd_m / sd_h)
                        dist_v.append(cfst)
                        abs_v.append(abs(lnvr))
                        sgn_v.append(lnvr)

                rho_abs_d, p_abs_d = spearman(dist_d, abs_d)
                rho_sgn_d, p_sgn_d = spearman(dist_d, sgn_d)
                rho_abs_v, p_abs_v = spearman(dist_v, abs_v)
                rho_sgn_v, p_sgn_v = spearman(dist_v, sgn_v)
                rows.append(
                    {
                        "game": game,
                        "dv": dv,
                        "model": model,
                        "n_countries_delta": len(dist_d),
                        "n_countries_lnvr": len(dist_v),
                        "rho_absdelta": rho_abs_d,
                        "p_absdelta": p_abs_d,
                        "rho_abslnvr": rho_abs_v,
                        "p_abslnvr": p_abs_v,
                        "rho_signdelta": rho_sgn_d,
                        "p_signdelta": p_sgn_d,
                        "rho_signlnvr": rho_sgn_v,
                        "p_signlnvr": p_sgn_v,
                        "median_absdelta": float(np.median(abs_d)) if abs_d else float("nan"),
                        "median_abslnvr": float(np.median(abs_v)) if abs_v else float("nan"),
                    }
                )

    fields = list(rows[0].keys())
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nwrote {len(rows)} rows -> {args.out}")

    # Aggregate table per (game, dv) variable, for |Delta| and |lnVR|.
    print("\n=== AGGREGATE: |Delta| (mean deviation) ===")
    _agg(rows, "rho_absdelta", "p_absdelta")
    print("\n=== AGGREGATE: |lnVR| (spread deviation) ===")
    _agg(rows, "rho_abslnvr", "p_abslnvr")
    print("\n=== AGGREGATE (secondary): signed Delta ===")
    _agg(rows, "rho_signdelta", "p_signdelta")
    print("\n=== AGGREGATE (secondary): signed lnVR ===")
    _agg(rows, "rho_signlnvr", "p_signlnvr")


def _agg(rows, rho_key, p_key, alpha: float = 0.05) -> None:
    print(
        f"{'game':9s} {'dv':16s} {'n':>3s} {'median_rho':>11s} "
        f"{'sig_pos':>8s} {'sig_neg':>8s}"
    )
    seen = []
    for game in ("herrmann", "romano"):
        for dv in DVS[game]:
            sub = [r for r in rows if r["game"] == game and r["dv"] == dv]
            rhos = [r[rho_key] for r in sub if not math.isnan(r[rho_key])]
            sig_pos = sum(
                1
                for r in sub
                if not math.isnan(r[rho_key])
                and not math.isnan(r[p_key])
                and r[p_key] < alpha
                and r[rho_key] > 0
            )
            sig_neg = sum(
                1
                for r in sub
                if not math.isnan(r[rho_key])
                and not math.isnan(r[p_key])
                and r[p_key] < alpha
                and r[rho_key] < 0
            )
            med = float(np.median(rhos)) if rhos else float("nan")
            print(
                f"{game:9s} {dv:16s} {len(rhos):>3d} {med:>11.3f} "
                f"{sig_pos:>8d} {sig_neg:>8d}"
            )
            seen.append((game, dv, len(rhos), med, sig_pos, sig_neg))


if __name__ == "__main__":
    main()
