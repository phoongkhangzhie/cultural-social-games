#!/usr/bin/env python3
"""Per-model, per-game "beats chance" flag: is a model's fidelity score
significantly ABOVE the uniform-random ("play by chance") baseline?

METHOD -- CI NON-OVERLAP (independent bootstraps), NOT a paired difference test.
Both distributions are the SAME persona-within-unit bootstrap (B=1000, seed=0,
`null_defense.py`), but they resample DISJOINT design units: the model bootstrap
resamples that model's OWN personas within its OWN pools/nations/senders, while the
random baseline resamples the synthetic chance agent on osim-4b's grid. The two
bootstraps therefore share no resample units -- they are INDEPENDENT draws, so a
paired bootstrap-difference test (which would require the same resampled indices on
both sides each iteration) is not defined. The methodologically correct fallback is
independent-sample CI non-overlap:

    beats_chance  <=>  model_boot_lo (2.5%ile)  >  baseline_boot_hi (97.5%ile)

This is CONSERVATIVE (non-overlap of two 95% CIs is a stricter-than-0.05 test), and
it uses the already-committed, same-method bootstrap CIs verbatim -- no re-inference.

Inputs (committed):
  methodology/metric-redesign/phaseD-nulldefense-score-cis.csv   (37 models x 3 games)
  methodology/metric-redesign/phaseD-random-baseline.csv         (the chance row)
Output:
  methodology/metric-redesign/phaseD-beats-chance.csv
"""
from __future__ import annotations

import csv
import os
from scoring.paths import SWEEP_DIR, METRICS_DIR, metric  # noqa: E402

_MRD = str(METRICS_DIR)
GAMES = [("herrmann", "S_pgg"), ("romano", "S_par"), ("dorrough", "S_ste")]


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def load_baseline_hi():
    hi = {}
    with open(os.path.join(_MRD, "phaseD-random-baseline.csv")) as fh:
        for row in csv.DictReader(fh):
            hi[row["game"]] = _f(row["boot_hi"])
    return hi


def load_model_cis():
    rows = {}
    with open(os.path.join(_MRD, "phaseD-nulldefense-score-cis.csv")) as fh:
        for row in csv.DictReader(fh):
            rows[(row["model"], row["game"])] = row
    return rows


def build():
    base_hi = load_baseline_hi()
    model_cis = load_model_cis()
    models = sorted({m for (m, _g) in model_cis})
    out = []
    counts = {g: 0 for g, _c in GAMES}
    fails = {g: [] for g, _c in GAMES}
    for m in models:
        for game, col in GAMES:
            row = model_cis.get((m, game), {})
            pt = _f(row.get("point_recomputed"))
            lo = _f(row.get("boot_lo"))
            hi = _f(row.get("boot_hi"))
            b_hi = base_hi[game]
            beats = bool(lo == lo and b_hi == b_hi and lo > b_hi)
            margin = (lo - b_hi) if (lo == lo and b_hi == b_hi) else float("nan")
            if beats:
                counts[game] += 1
            else:
                fails[game].append(m)
            out.append({
                "model": m, "game": game, "score_col": col,
                "model_point": round(pt, 6) if pt == pt else "",
                "model_boot_lo": round(lo, 6) if lo == lo else "",
                "model_boot_hi": round(hi, 6) if hi == hi else "",
                "baseline_boot_hi": round(b_hi, 6) if b_hi == b_hi else "",
                "margin_lo_minus_baseHi": round(margin, 6) if margin == margin else "",
                "beats_chance": beats,
            })
    return out, counts, fails, len(models)


def main():
    out, counts, fails, n = build()
    path = os.path.join(_MRD, "phaseD-beats-chance.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {path}  ({len(out)} rows)")
    print("\nMethod: CI non-overlap (model_boot_lo > baseline_boot_hi); independent bootstraps.")
    for game, col in GAMES:
        print(f"\n{col} ({game}): {counts[game]}/{n} beat chance")
        print(f"  do NOT beat chance ({len(fails[game])}): {', '.join(fails[game]) or '(none)'}")


if __name__ == "__main__":
    main()
