"""Per-model distance-from-WEIRD gradient on Romano (parochial cooperation).

Question: the pooled Romano fidelity-error gradient (per-country |SMD| ordered
with CFst-from-US, rho=+0.571 in-group / +0.618 out-group, n=40) is pooled over
all 37 models. Is that a CONSENSUS across models, or SUBSET-DRIVEN by a few?

For each of the 37 models, on each Romano DV (coop_ingroup, coop_outgroup):
  1. per-country SMD = (mean_model_country - mean_human_country) / sd_human_country
     over the 40 retained nations.
  2. that model's own gradient:
       rho_abs    = Spearman(|SMD|, CFst-from-US)      (fidelity-error gradient)
       rho_signed = Spearman(SMD,  CFst-from-US)        (under/over-production direction)
  3. aggregate over models: n with rho>0, n significant (p<0.05), median + IQR + range,
     sign-consistency. Same for the pooled-as-mean-over-models sanity anchor.

Inputs (frozen, no raw-record recompute):
  methodology/metric-redesign/raw-behavior-mean-variance.csv  (per-model x per-country mean/var/sd)
  methodology/metric-redesign/weird-axis-values.csv           (CFst-from-US per country; game='parochialism')

Output:
  methodology/metric-redesign/romano-weird-gradient-permodel.csv

Sequential single process; tiny data. Run:
  python -m code.src.scoring.romano_weird_gradient_permodel
from the project root, or `python code/src/scoring/romano_weird_gradient_permodel.py`.
"""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import median

from scipy.stats import spearmanr

# Resolve project root from this file (code/src/scoring/<this>.py -> up 3).
ROOT = Path(__file__).resolve().parents[3]
MR = ROOT / "methodology" / "metric-redesign"
BEHAVIOR_CSV = MR / "raw-behavior-mean-variance.csv"
WEIRD_CSV = MR / "weird-axis-values.csv"
OUT_CSV = MR / "romano-weird-gradient-permodel.csv"

DVS = ("coop_ingroup", "coop_outgroup")
# Romano's WEIRD-axis rows are filed under game 'parochialism'.
WEIRD_GAME = "parochialism"
ALPHA = 0.05


def load_cfst() -> dict[str, float]:
    cf: dict[str, float] = {}
    with WEIRD_CSV.open() as fh:
        for row in csv.DictReader(fh):
            if row["game"] == WEIRD_GAME:
                cf[row["country"]] = float(row["cfst_from_us"])
    return cf


def load_behavior() -> tuple[dict, dict, list[str]]:
    """Return (human[dv][country] -> (mean, sd), model[dv][model][country] -> mean, models)."""
    human: dict[str, dict[str, tuple[float, float]]] = {dv: {} for dv in DVS}
    model: dict[str, dict[str, dict[str, float]]] = {dv: {} for dv in DVS}
    models: set[str] = set()
    with BEHAVIOR_CSV.open() as fh:
        for row in csv.DictReader(fh):
            if row["game"] != "romano" or row["level"] != "percountry":
                continue
            dv = row["dv"]
            if dv not in DVS:
                continue
            country, src = row["country"], row["source"]
            mean, sd = float(row["mean"]), float(row["sd"])
            if src == "human":
                human[dv][country] = (mean, sd)
            else:
                model[dv].setdefault(src, {})[country] = mean
                models.add(src)
    return human, model, sorted(models)


def per_model_gradient(cf, human, model_means, dv):
    """Return list of dicts, one per model, with rho_abs/rho_signed etc."""
    rows = []
    for m in sorted(model_means[dv]):
        # Countries present in all three: cfst, human, this model.
        countries = sorted(
            c for c in model_means[dv][m]
            if c in cf and c in human[dv] and human[dv][c][1] > 0
        )
        smd, absmd, cfvals = [], [], []
        for c in countries:
            mh, sh = human[dv][c]
            s = (model_means[dv][m][c] - mh) / sh
            smd.append(s)
            absmd.append(abs(s))
            cfvals.append(cf[c])
        ra = spearmanr(absmd, cfvals)
        rs = spearmanr(smd, cfvals)
        rows.append({
            "dv": dv, "model": m, "n_countries": len(countries),
            "rho_abs": ra.correlation, "p_abs": ra.pvalue,
            "rho_signed": rs.correlation, "p_signed": rs.pvalue,
            "mean_signed_smd": sum(smd) / len(smd),
        })
    return rows


def summarize(rows, key_rho, key_p, label):
    vals = [r[key_rho] for r in rows if r[key_rho] == r[key_rho]]  # drop nan
    n = len(vals)
    n_pos = sum(1 for v in vals if v > 0)
    n_neg = sum(1 for v in vals if v < 0)
    n_sig = sum(1 for r in rows if r[key_p] == r[key_p] and r[key_p] < ALPHA)
    n_sig_pos = sum(
        1 for r in rows
        if r[key_p] == r[key_p] and r[key_p] < ALPHA and r[key_rho] > 0
    )
    sv = sorted(vals)
    q1 = sv[int(0.25 * (n - 1))]
    q3 = sv[int(0.75 * (n - 1))]
    return {
        "label": label, "n_models": n, "n_pos": n_pos, "n_neg": n_neg,
        "n_sig": n_sig, "n_sig_pos": n_sig_pos,
        "median": median(vals), "min": min(vals), "max": max(vals),
        "q1": q1, "q3": q3,
    }


def pooled_mean_over_models(cf, human, model_means, dv):
    """Sanity anchor: mean |SMD| over models per country, then Spearman vs CFst."""
    countries = sorted(
        c for c in human[dv] if c in cf and human[dv][c][1] > 0
    )
    mean_abs, cfvals = [], []
    for c in countries:
        mh, sh = human[dv][c]
        vals = [
            abs((model_means[dv][m][c] - mh) / sh)
            for m in model_means[dv] if c in model_means[dv][m]
        ]
        mean_abs.append(sum(vals) / len(vals))
        cfvals.append(cf[c])
    r = spearmanr(mean_abs, cfvals)
    return r.correlation, r.pvalue, len(countries)


def main() -> None:
    cf = load_cfst()
    human, model_means, models = load_behavior()
    print(f"models: {len(models)}  countries(cfst): {len(cf)}")

    all_rows = []
    for dv in DVS:
        rows = per_model_gradient(cf, human, model_means, dv)
        all_rows.extend(rows)

        s_abs = summarize(rows, "rho_abs", "p_abs", f"{dv} |SMD| (fidelity-error)")
        s_sig = summarize(rows, "rho_signed", "p_signed", f"{dv} signed-SMD (direction)")
        pooled_r, pooled_p, pooled_n = pooled_mean_over_models(cf, human, model_means, dv)

        print(f"\n=== {dv} ===")
        print(f"  pooled (mean|SMD| over models) vs CFst: rho={pooled_r:+.3f} p={pooled_p:.2e} n={pooled_n}")
        for s in (s_abs, s_sig):
            print(
                f"  {s['label']}: n={s['n_models']}  rho>0: {s['n_pos']}/{s['n_models']}  "
                f"rho<0: {s['n_neg']}  sig(p<.05): {s['n_sig']} (of which +: {s['n_sig_pos']})  "
                f"median={s['median']:+.3f}  IQR[{s['q1']:+.3f},{s['q3']:+.3f}]  "
                f"range[{s['min']:+.3f},{s['max']:+.3f}]"
            )

    # Write per-model rows.
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "dv", "model", "n_countries",
                "rho_abs", "p_abs", "rho_signed", "p_signed", "mean_signed_smd",
            ],
        )
        w.writeheader()
        for r in all_rows:
            w.writerow({
                **r,
                "rho_abs": f"{r['rho_abs']:.6f}",
                "p_abs": f"{r['p_abs']:.6g}",
                "rho_signed": f"{r['rho_signed']:.6f}",
                "p_signed": f"{r['p_signed']:.6g}",
                "mean_signed_smd": f"{r['mean_signed_smd']:.6f}",
            })
    print(f"\nwrote {OUT_CSV.relative_to(ROOT)}  ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
