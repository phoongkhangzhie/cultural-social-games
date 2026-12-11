"""Score every banked model, end to end.

    cd code/src && python -m scoring

Runs the scoring stage in dependency order and writes the metric CSVs the paper
reads. Pure post-hoc over the banked records: no API calls, no GPU. Re-running is
safe and idempotent.

The stage has an order because the extractors read the per-model observables
built by the first step, and the final scorer reads all of them:

    build_phaseB_all        per-model observables for all three games
    *_extract               per-game pass-throughs (refusals, W, F2, dispersion)
    build_phaseD_scored     the per-model S_pgg / S_par / S_ste table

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

STEPS = [
    ("build_phaseB_all",              "per-model observables, full roster"),
    ("herrmann_w_extract",            "Herrmann: W statistic"),
    ("herrmann_refusal_extract",      "Herrmann: refusal / parse-fail rates"),
    ("romano_refusal_extract",        "Romano: refusal / parse-fail rates"),
    ("romano_f2signed_extract",       "Romano: signed-confidence breadth facet"),
    ("dorrough_extract",              "Dorrough: per-model observables + dispersion"),
    ("dorrough_interaction_extract",  "Dorrough: additive-continuous interaction"),
    ("build_phaseD_scored",           "final S_pgg / S_par / S_ste table"),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scoring", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", metavar="STEP", help="run just this step (see --list)")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    args = ap.parse_args(argv)

    if args.list:
        for name, blurb in STEPS:
            print(f"  {name:32} {blurb}")
        return 0

    steps = STEPS
    if args.only:
        steps = [s for s in STEPS if s[0] == args.only]
        if not steps:
            print(f"unknown step {args.only!r}; use --list", file=sys.stderr)
            return 2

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
        runpy.run_module(f"scoring.{name}", run_name="__main__")
        print(f"        done in {time.time() - t0:.1f}s\n", flush=True)
    print(f"scoring complete -> {METRICS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
