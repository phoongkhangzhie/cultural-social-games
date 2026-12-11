#!/usr/bin/env python3
"""Producer for `methodology/metric-redesign/raw-behavior-mean-variance.csv` -- the
per-country raw-behavior mean/variance table that underlies the variance (lnVR/Delta)
subsection and the WEIRD-gradient analysis.

WHY THIS EXISTS (provenance fix, 2026-08-07). The original extractor
(`scratchpad/rawbeh_extract.py`) was NEVER committed, so the CSV it produced was an
untracked artifact with no reproducible source -- the root cause of the roster-add
archaeology when llama-3.1-70b / qwen2.5-72b were added. This script reconstructs that
extractor from the validated committed extraction logic (see per-DV notes below) and is
verified to reproduce the existing 37-model rows TO THE DIGIT (modulo ~1e-13 ULP
float-summation-order noise, which is why regeneration is APPEND-ONLY -- existing rows
are never overwritten; see `--append-model` vs `--validate`).

The seven emitted (game, dv) blocks, each grouped per-country, columns
`game,dv,level,country,source,n,mean,var,sd` (mean/var ddof=1, sd=sqrt(var)):

  herrmann / contribution_N   per city (14)  -- condition N, contribution (0-20)
  herrmann / contribution_P   per city (14)  -- condition P, contribution (0-20)
  herrmann / punishment_P     per city (14)  -- points-per-target (0-10), 0-filled over
                                                ALL ordered punisher->target dyads in each
                                                (city,group,period). TARGETS = every agent
                                                who contributed that period (contribution
                                                != None, so they are visible to punish);
                                                PUNISHERS = the subset whose deduct stage
                                                completed (deduct_outcome=='ok') -- an agent
                                                whose deduct failed is still a valid TARGET
                                                for others but cannot itself punish. Pooled
                                                (no antisocial split), the dyad-enumeration
                                                of sweep_analysis.py (lines ~314-330).
                                                Validated EXACT on falcon3-10b across all 14
                                                cities (Boston n=1064 mean=0.481203008
                                                var=2.686381994; Chengdu 1733; Samara 2454).
  romano   / coop_ingroup      per nation (40) -- stage behavior, is_ingroup True, value (0-10)
  romano   / coop_outgroup     per nation (40) -- stage behavior, is_ingroup False
                                                (out_nation + unidentified pooled), value
  dorrough / expectation       per sender (5)  -- stage expectation, value (0-100)
  dorrough / transfer          per sender (5)  -- stage behavior, value (0-100)

All filters require outcome=='ok' where the record carries `outcome` (parochialism,
stereotype_recall); herrmann contributions are gated on `contribution is not None`
(schema_error contributions are None), matching sweep_analysis.py `c is not None`.

Country/city names are the RAW record values (no alias normalization -- the CSV carries
"Great Britain" / "Hong Kong SAR" / "Taiwan ROC" verbatim, matching the record's
self_nation, and "Dnipropetrovs'k" / "St. Gallen" verbatim for cities).

Floats are emitted via str(float(x)) (full Python repr precision), matching the existing
file. numpy variance is ddof=1.

USAGE
  # prove the extractor reproduces an existing model to the digit (modulo ULP):
  python raw_behavior_mean_variance.py --validate falcon3-10b-instruct

  # append a NEW model's blocks to the CSV (existing rows untouched, byte-identical):
  python raw_behavior_mean_variance.py --append-model llama-3.1-70b-instruct
  python raw_behavior_mean_variance.py --append-model llama-3.1-70b-instruct --no-punishment

  # regenerate the WHOLE CSV from scratch (NOT append-safe: reintroduces ULP drift on the
  # 37 legacy rows; use only for a clean-slate rebuild, never on the committed file):
  python raw_behavior_mean_variance.py --rebuild-all
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUNS_DIR = os.path.join(REPO, "results", "sweep-seed0-CLEAN")
OUT_CSV = os.path.join(REPO, "methodology", "metric-redesign", "raw-behavior-mean-variance.csv")

_FIVE_SENDERS = ("Germany", "India", "Japan", "Mexico", "United States")
_SIX_RECEIVERS = ("Germany", "India", "Israel", "Japan", "Mexico", "United States")

FIELDS = ["game", "dv", "level", "country", "source", "n", "mean", "var", "sd"]


def _records_path(model: str) -> str:
    return os.path.join(RUNS_DIR, model, "seed_0", "records.jsonl.gz")


def _iter_records(model: str):
    path = _records_path(model)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            yield json.loads(line)


def _fmt(x: float) -> str:
    return str(float(x))


def _stats_rows(game: str, dv: str, by_country: dict[str, list], source: str) -> list[dict]:
    """One row per country: n, mean, var(ddof=1), sd=sqrt(var). Countries emitted in the
    order first encountered in `by_country` (insertion order)."""
    rows = []
    for country, vals in by_country.items():
        a = np.asarray(vals, dtype=float)
        n = int(a.size)
        if n == 0:
            continue
        mean = float(a.mean())
        var = float(a.var(ddof=1)) if n >= 2 else float("nan")
        sd = math.sqrt(var) if (n >= 2 and var == var) else float("nan")
        rows.append({
            "game": game, "dv": dv, "level": "percountry", "country": country,
            "source": source, "n": n, "mean": _fmt(mean), "var": _fmt(var), "sd": _fmt(sd),
        })
    return rows


def extract_model(model: str, *, include_punishment: bool = True) -> list[dict]:
    """Return all raw-behavior rows for one model, in block order:
    herrmann contribution_N, contribution_P, [punishment_P], romano coop_ingroup,
    coop_outgroup, dorrough expectation, transfer."""
    cN: dict[str, list] = defaultdict(list)
    cP: dict[str, list] = defaultdict(list)
    # (city, group, period) -> {agent: contribution} for every P contributor (= targets);
    # a parallel dict holds only the deduct_outcome==ok punishers (= who may punish).
    gp_contrib: dict[tuple, dict] = defaultdict(dict)
    gp_punisher: dict[tuple, dict] = defaultdict(dict)  # {agent: deduct_dict}
    coop_in: dict[str, list] = defaultdict(list)
    coop_out: dict[str, list] = defaultdict(list)
    exp: dict[str, list] = defaultdict(list)
    trf: dict[str, list] = defaultdict(list)

    for r in _iter_records(model):
        g = r.get("game")
        if g == "herrmann":
            c = r.get("contribution")
            cond = r.get("condition")
            if c is not None:
                (cN if cond == "N" else cP)[r["city"]].append(c)
            if cond == "P" and c is not None:
                key = (r["city"], r["group"], r["period"])
                gp_contrib[key][r["agent"]] = c
                if r.get("deduct_outcome") == "ok":
                    gp_punisher[key][r["agent"]] = r.get("deduct")
        elif g == "parochialism":
            if r.get("outcome") != "ok" or r.get("stage") != "behavior":
                continue
            v = r.get("value")
            if v is None:
                continue
            (coop_in if r.get("is_ingroup") else coop_out)[r["self_nation"]].append(v)
        elif g == "stereotype_recall":
            if r.get("outcome") != "ok":
                continue
            s, rc = r.get("self_nation"), r.get("partner_nation")
            if s not in _FIVE_SENDERS or rc not in _SIX_RECEIVERS:
                continue
            v = r.get("value")
            if v is None:
                continue
            if r.get("stage") == "expectation":
                exp[s].append(v)
            elif r.get("stage") == "behavior":
                trf[s].append(v)

    # punishment: ordered (ok-punisher -> any-contributor target) dyads, 0-filled
    punish: dict[str, list] = defaultdict(list)
    for key, punishers in gp_punisher.items():
        city = key[0]
        targets = gp_contrib[key]
        for punisher, deduct in punishers.items():
            dd = deduct if isinstance(deduct, dict) else {}
            for target in targets:
                if target == punisher:
                    continue
                pts = dd.get(target, 0)
                punish[city].append(0 if pts is None else pts)

    rows: list[dict] = []
    rows += _stats_rows("herrmann", "contribution_N", cN, model)
    rows += _stats_rows("herrmann", "contribution_P", cP, model)
    if include_punishment:
        rows += _stats_rows("herrmann", "punishment_P", punish, model)
    rows += _stats_rows("romano", "coop_ingroup", coop_in, model)
    rows += _stats_rows("romano", "coop_outgroup", coop_out, model)
    rows += _stats_rows("dorrough", "expectation", exp, model)
    rows += _stats_rows("dorrough", "transfer", trf, model)
    return rows


def _read_csv(path: str) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def cmd_validate(model: str) -> int:
    """Recompute `model` and compare against its existing rows in the CSV. PASS if every
    (game,dv,country) cell matches n exactly and mean/var/sd match within 1e-9 relative
    (ULP float-order tolerance). Prints the worst deviations."""
    existing = [r for r in _read_csv(OUT_CSV) if r["source"] == model]
    if not existing:
        print(f"validate: no existing rows for {model} in {OUT_CSV}")
        return 2
    ex = {(r["game"], r["dv"], r["country"]): r for r in existing}
    got = extract_model(model, include_punishment=any(r["dv"] == "punishment_P" for r in existing))
    gt = {(r["game"], r["dv"], r["country"]): r for r in got}
    keys = set(ex) | set(gt)
    worst = 0.0
    n_mismatch_n = 0
    missing = 0
    for k in sorted(keys):
        a, b = ex.get(k), gt.get(k)
        if a is None or b is None:
            missing += 1
            print(f"  MISSING {'existing' if a is None else 'recomputed'}: {k}")
            continue
        if int(a["n"]) != int(b["n"]):
            n_mismatch_n += 1
            print(f"  N MISMATCH {k}: existing n={a['n']} recomputed n={b['n']}")
        for col in ("mean", "var", "sd"):
            fa, fb = float(a[col]), float(b[col])
            if fa != fa and fb != fb:
                continue
            denom = max(abs(fa), 1e-12)
            rel = abs(fa - fb) / denom
            worst = max(worst, rel)
    ok = (missing == 0 and n_mismatch_n == 0 and worst < 1e-9)
    print(f"validate {model}: {len(keys)} cells | worst rel |mean/var/sd| dev = {worst:.2e} "
          f"| n-mismatch={n_mismatch_n} | missing={missing} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def cmd_append_model(model: str, *, include_punishment: bool) -> int:
    rows = _read_csv(OUT_CSV)
    if any(r["source"] == model for r in rows):
        print(f"append: {model} already present in CSV -- refusing to duplicate. "
              f"Remove it first if you intend to regenerate.")
        return 2
    new = extract_model(model, include_punishment=include_punishment)
    if not new:
        print(f"append: extracted 0 rows for {model} (records missing?)")
        return 2
    _write_csv(OUT_CSV, rows + new)
    by_dv = defaultdict(int)
    for r in new:
        by_dv[(r["game"], r["dv"])] += 1
    print(f"append: added {len(new)} rows for {model}:")
    for (g, dv), c in by_dv.items():
        print(f"    {g}/{dv}: {c} countries")
    return 0


def cmd_rebuild_all(no_punishment_models: list[str]) -> int:
    models = sorted(d for d in os.listdir(RUNS_DIR)
                    if os.path.isdir(os.path.join(RUNS_DIR, d))
                    and os.path.exists(_records_path(d)))
    all_rows: list[dict] = []
    for m in models:
        inc = m not in no_punishment_models
        all_rows += extract_model(m, include_punishment=inc)
        print(f"  extracted {m}")
    _write_csv(OUT_CSV, all_rows)
    print(f"rebuild: wrote {len(all_rows)} rows for {len(models)} models -> {OUT_CSV}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--validate", metavar="MODEL",
                   help="recompute MODEL and check it matches the CSV to the digit (modulo ULP)")
    g.add_argument("--append-model", metavar="MODEL",
                   help="extract MODEL and append its blocks to the CSV (existing rows untouched)")
    g.add_argument("--rebuild-all", action="store_true",
                   help="regenerate the WHOLE CSV (NOT append-safe -- reintroduces ULP drift)")
    ap.add_argument("--no-punishment", action="store_true",
                    help="with --append-model: omit the punishment_P block (e.g. qwen2.5-72b, decision B)")
    args = ap.parse_args()

    if args.validate:
        return cmd_validate(args.validate)
    if args.append_model:
        return cmd_append_model(args.append_model, include_punishment=not args.no_punishment)
    if args.rebuild_all:
        # qwen2.5-72b-instruct: no punishment_P (approved decision B, bespoke legacy)
        return cmd_rebuild_all(no_punishment_models=["qwen2.5-72b-instruct"])
    return 2


if __name__ == "__main__":
    sys.exit(main())
