#!/usr/bin/env python3
"""Persona-within-nation VR for the RAW Romano cooperation LEVELS (in-group, out-group).

Fills the gap in the banked within-group-variance analysis: VR was banked per-variable
for Herrmann (contribution N/P) and Dorrough (expectation/transfer), but for Romano only
on the DERIVED co-national premium -- NOT on the raw in-group / out-group cooperation
levels. The six-variable SMD/VR table (smd_vr_tables.py) needs a per-variable VR for
Romano in-group and out-group coop at the SAME grain as the other channels.

Grain (matches the banked Herrmann/Dorrough VR methodology, within-group-variance-analysis.md §1):

    VR(model) = median_over_nations [ SD_model(nation) / SD_human(nation) ]

  - grouping UNIT = nation; both sides SD across the unit's members, ddof=1, n>=2.
  - MODEL member = one persona's MEAN coop level (persona-within-nation dispersion);
    streamed from results/sweep-seed0-CLEAN/<model>/seed_0/records.jsonl.gz.
  - HUMAN member = one subject's MEAN coop level (subject-within-nation dispersion),
    from the Romano .Rda via scoring.romano_audit.
  - This is NOT the decision-level sd in raw-behavior-mean-variance.csv (verified to
    diverge) -- it is the finer persona/subject-within-nation grain.

DV definitions (identical to raw-behavior-mean-variance.csv's coop_ingroup/coop_outgroup):
  in-group  = partner_identity == 'in_nation'         (human Contrast_1 == 'Ingroup')
  out-group = partner_identity in {out_nation, unidentified}  pooled "Others"
              (human Contrast_1 == 'Others')

Join guard (the task's required correctness check): the POOLED balanced-Others premium SD
divided by the frozen human within SD (SD_WITHIN = 1.2419) must reproduce the banked
`romano_prem_pooled` column to <0.5% for every model. If it does not, the streaming
persona-grouping / nation-aliasing / value-extraction is wrong and we STOP.

Retained-40 nations (drop Panama, South Afrika); model nation aliases normalized to the
Romano spelling (Great Britain->United Kingdom, Hong Kong SAR->Hong Kong, Taiwan ROC->Taiwan).

Sequential, single process, memory-bounded streaming (one model's records at a time; the
per-persona reservoir peaks well under 1 GB). No multiprocessing.

Output: extends methodology/metric-redesign/within-group-variance-VR.csv IN PLACE with two
new columns -- romano_coop_in, romano_coop_out -- preserving all existing columns/rows.
"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import os
import statistics
import sys

import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _SRC)
from scoring import romano_audit as R  # noqa: E402

REPO = os.path.dirname(os.path.dirname(_SRC))  # .../cultural-social-sim
RUNS = os.path.join(REPO, "results", "sweep-seed0-CLEAN")
VR_CSV = os.path.join(REPO, "methodology", "metric-redesign", "within-group-variance-VR.csv")

ALIAS = {"Great Britain": "United Kingdom", "Hong Kong SAR": "Hong Kong", "Taiwan ROC": "Taiwan"}
DROPPED = {"Panama", "South Afrika"}  # retained-40 (spelling as in R.country_code_map)
SD_WITHIN = 1.2419  # frozen human within-nation premium SD (the pooled-VR denominator)


# --------------------------------------------------------------------------- #
# Human side (loaded once): per-nation SD across subject-mean coop levels.
# --------------------------------------------------------------------------- #
def human_sds() -> dict[str, dict]:
    nat = R.load_nat_par()
    supp = R.load_supp_fig1()
    cmap = R.country_code_map(supp, nat)
    nat = nat.copy()
    nat["_c1"] = nat["Contrast_1"].astype(str)
    g = nat.groupby(["Country", "id", "_c1"])["Cooperation"].mean().unstack("_c1")
    out: dict[str, dict] = {}
    for code, sub in g.groupby(level="Country"):
        name = cmap.get(int(code))
        if name is None or name in DROPPED:
            continue
        sub = sub.droplevel("Country")
        ing = sub["Ingroup"].dropna().to_numpy(float)
        oth = sub["Others"].dropna().to_numpy(float)
        out[name] = {
            "sd_in": float(np.std(ing, ddof=1)) if len(ing) >= 2 else None,
            "sd_out": float(np.std(oth, ddof=1)) if len(oth) >= 2 else None,
        }
    return out


# --------------------------------------------------------------------------- #
# Model side (streamed per model): per-nation SD across persona-mean coop levels,
# plus the pooled balanced-Others premium SD (join guard).
# --------------------------------------------------------------------------- #
def model_stats(records_path: str) -> dict:
    # nation -> persona_id -> {in:[], out:[], unid:[]}
    by = collections.defaultdict(
        lambda: collections.defaultdict(lambda: {"in": [], "out": [], "unid": []}))
    opener = gzip.open if records_path.endswith(".gz") else open
    with opener(records_path, "rt") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if (r.get("game") != "parochialism" or r.get("stage") != "behavior"
                    or r.get("outcome") != "ok" or r.get("value") is None):
                continue
            pid = r.get("persona_id")
            if pid is None:
                continue
            nat = ALIAS.get(r["self_nation"], r["self_nation"])
            slot = by[nat][pid]
            pi = r["partner_identity"]
            if pi == "in_nation":
                slot["in"].append(r["value"])
            elif pi == "out_nation":
                slot["out"].append(r["value"])
            elif pi == "unidentified":
                slot["unid"].append(r["value"])

    per_nation: dict[str, dict] = {}
    pooled_prem: list[float] = []
    for nat, personas in by.items():
        ins, outs = [], []
        for pid, s in personas.items():
            if s["in"]:
                ins.append(statistics.fmean(s["in"]))
            pooled_out = s["out"] + s["unid"]
            if pooled_out:
                outs.append(statistics.fmean(pooled_out))
            # balanced-Others per-persona premium (matches romano_f2signed_extract path)
            if s["in"]:
                parts = []
                if s["out"]:
                    parts.append(statistics.fmean(s["out"]))
                if s["unid"]:
                    parts.append(statistics.fmean(s["unid"]))
                if parts:
                    pooled_prem.append(statistics.fmean(s["in"]) - statistics.fmean(parts))
        per_nation[nat] = {
            "sd_in": float(np.std(ins, ddof=1)) if len(ins) >= 2 else None,
            "sd_out": float(np.std(outs, ddof=1)) if len(outs) >= 2 else None,
        }
    prem_pooled_sd = float(np.std(pooled_prem, ddof=1)) if len(pooled_prem) >= 2 else None
    return {"per_nation": per_nation, "prem_pooled_sd": prem_pooled_sd}


def vr_median(human: dict, per_nation: dict, key: str):
    ratios = []
    for nat, h in human.items():
        m = per_nation.get(nat)
        if not m:
            continue
        sh, sm = h[key], m[key]
        if sh is not None and sm is not None and sh > 0:
            ratios.append(sm / sh)  # sm==0 (collapse) is a legitimate VR=0
    return (statistics.median(ratios) if ratios else None), len(ratios)


def main() -> None:
    human = human_sds()
    print(f"% human nations (retained-40): {len(human)}")

    with open(VR_CSV, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fields = list(reader.fieldnames)

    for col in ("romano_coop_in", "romano_coop_out"):
        if col not in fields:
            fields.append(col)

    ins, outs = [], []
    guard_fail = []
    for row in rows:
        mdl = row["model"]
        rp = os.path.join(RUNS, mdl, "seed_0", "records.jsonl.gz")
        if not os.path.exists(rp):
            print(f"%% MISSING records for {mdl}")
            row["romano_coop_in"] = ""
            row["romano_coop_out"] = ""
            continue
        st = model_stats(rp)
        vin, nin = vr_median(human, st["per_nation"], "sd_in")
        vout, nout = vr_median(human, st["per_nation"], "sd_out")

        # ---- join guard: pooled balanced-Others premium VR vs banked romano_prem_pooled
        banked = row.get("romano_prem_pooled")
        if st["prem_pooled_sd"] is not None and banked not in (None, ""):
            got = st["prem_pooled_sd"] / SD_WITHIN
            rel = abs(got - float(banked)) / float(banked)
            flag = "" if rel < 0.005 else "  <-- GUARD FAIL"
            if flag:
                guard_fail.append((mdl, got, float(banked), rel))
            print(f"%% {mdl:30s} in={vin:.4f}(n{nin}) out={vout:.4f}(n{nout})  "
                  f"prem_pooled recomputed={got:.4f} banked={float(banked):.4f} "
                  f"rel={rel:.4%}{flag}")
        else:
            print(f"%% {mdl:30s} in={vin} out={vout}  (no pooled-premium guard available)")

        row["romano_coop_in"] = f"{vin:.4f}" if vin is not None else ""
        row["romano_coop_out"] = f"{vout:.4f}" if vout is not None else ""
        if vin is not None:
            ins.append(vin)
        if vout is not None:
            outs.append(vout)

    print(f"%% across-model median  IN={statistics.median(ins):.4f}  "
          f"OUT={statistics.median(outs):.4f}  (n_in={len(ins)} n_out={len(outs)})")
    if guard_fail:
        raise SystemExit(f"POOLED-PREMIUM GUARD FAILED for {len(guard_fail)} models: {guard_fail}")

    with open(VR_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"%% wrote {VR_CSV}  (+romano_coop_in, +romano_coop_out)")


if __name__ == "__main__":
    main()
