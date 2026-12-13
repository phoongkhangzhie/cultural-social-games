"""Score every banked model, end to end.

    cd code/src && python -m scoring

Runs the scoring stage in dependency order and writes the metric CSVs the paper
reads. Pure post-hoc over the banked records: no API calls, no GPU. Re-running is
safe and idempotent.

The stage has an order because the extractors read the per-model observables
built by the first step, and the final scorer reads all of them:

    build_observables        per-model observables for all three games
    *_extract               per-game pass-throughs (refusals, W, F2, dispersion)
    build_scores     the per-model S_pgg / S_par / S_ste table

Pass --analysis to continue into the analyses the paper reports on top of those
scores: the random baseline and which models clear it, split-half reliability
and bootstrap CIs, the Glass's Delta / lnVR distributional comparison, and the
WEIRD cultural-distance gradient.

A third group, the provenance tools, rebuilds the human-side anchors the scorers
carry as frozen constants: each one reads a published dataset or the frozen
persona roster, not the banked records, and is reached only through
--only <step>, so neither the score pipeline nor --analysis recomputes a frozen
artifact.

Inputs and outputs resolve through `scoring.paths` (override with CSB_SWEEP_DIR /
CSB_METRICS_DIR). Use --only to run a single step when iterating on one metric,
and --list to see the steps without running them.
"""
from __future__ import annotations

import argparse
import runpy
import sys
import time

from scoring.paths import METRICS_DIR, SWEEP_DIR

# Which subpackage each step's module lives in.
PACKAGE = {
    'build_observables': 'observables',
    'romano_f2signed_extract': 'observables',
    'dorrough_extract': 'observables',
    'dorrough_interaction_extract': 'observables',
    'build_scores': 'scores',
    'random_baseline': 'analysis',
    'null_defense': 'analysis',
    'beats_chance': 'analysis',
    'raw_behavior_mean_variance': 'analysis',
    'romano_coop_vr': 'analysis',
    'lnvr_lncvr_tables': 'analysis',
    'weird_fidelity_gradient': 'analysis',
    'romano_weird_gradient_permodel': 'analysis',
    'weird_axis': 'human',
    'romano_audit': 'human',
    'dorrough_audit': 'human',
}


STEPS = [
    ("build_observables",            "per-model behaviour, all three games"),
    ("romano_f2signed_extract",      "PCG: breadth of the in-group premium across nations"),
    ("dorrough_extract",             "CSG: expectation spread per model"),
    ("dorrough_interaction_extract", "CSG: sender-by-receiver interaction"),
    ("build_scores",                 "the three fidelity scores"),
]


# The analyses the paper reports on top of the three scores. Ordered by what
# reads what: the baseline and the CIs come before the chance flags, and the
# per-country mean/variance table comes before everything that reads it.
ANALYSIS_STEPS = [
    ("random_baseline",                "score a uniform-random agent for comparison"),
    ("null_defense",                   "split-half reliability + per-score bootstrap CIs"),
    ("beats_chance",                   "which models clear the random baseline"),
    ("raw_behavior_mean_variance",     "per-country raw behaviour mean and variance"),
    ("romano_coop_vr",                 "PCG: within-nation spread of the raw levels"),
    ("lnvr_lncvr_tables",              "Glass's Delta + lnVR, DerSimonian-Laird pooled"),
    ("weird_fidelity_gradient",        "does fidelity decay with cultural distance"),
    ("romano_weird_gradient_permodel", "is that gradient a consensus across models"),
]


# Rebuild the human-side anchors from their sources. Each reads a published
# dataset or the frozen persona roster and prints what it reproduces; each takes
# its own flags, so it is run directly or through --only.
PROVENANCE_STEPS = [
    ("weird_axis",     "regenerate the CFst cultural-distance axis and diff it against the frozen table"),
    ("romano_audit",   "rebuild the Romano in-group premium from the released data"),
    ("dorrough_audit", "rebuild the Dorrough expectation anchors from the released data"),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scoring", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", metavar="STEP", help="run just this step (see --list)")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    ap.add_argument("--analysis", action="store_true",
                    help="also run the analyses the paper reports on top of the scores")
    args = ap.parse_args(argv)

    if args.list:
        print("scores:")
        for name, blurb in STEPS:
            print(f"  {name:32} {blurb}")
        print("\nanalysis (--analysis):")
        for name, blurb in ANALYSIS_STEPS:
            print(f"  {name:32} {blurb}")
        print("\nprovenance (--only STEP, never part of a pipeline run):")
        for name, blurb in PROVENANCE_STEPS:
            print(f"  {name:32} {blurb}")
        return 0

    steps = STEPS + (ANALYSIS_STEPS if args.analysis else [])
    provenance = {name for name, _b in PROVENANCE_STEPS}
    if args.only:
        steps = [s for s in STEPS + ANALYSIS_STEPS + PROVENANCE_STEPS if s[0] == args.only]
        if not steps:
            print(f"unknown step {args.only!r}; use --list", file=sys.stderr)
            return 2

    if all(name in provenance for name, _b in steps):
        for name, blurb in steps:
            print(f"{name} -- {blurb}", flush=True)
            sys.argv = [name]
            try:
                runpy.run_module(f"scoring.{PACKAGE[name]}.{name}", run_name="__main__")
            except SystemExit as exc:
                return int(exc.code or 0)
        return 0

    if not SWEEP_DIR.exists():
        print(f"no banked records at {SWEEP_DIR}\n"
              f"point CSB_SWEEP_DIR at the run output directory.", file=sys.stderr)
        return 1
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"records : {SWEEP_DIR}")
    print(f"metrics : {METRICS_DIR}\n")
    for i, (name, blurb) in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {name} -- {blurb}", flush=True)
        t0 = time.time()
        sys.argv = [name]
        runpy.run_module(f"scoring.{PACKAGE[name]}.{name}", run_name="__main__")
        print(f"        done in {time.time() - t0:.1f}s\n", flush=True)
    print(f"scoring complete -> {METRICS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
