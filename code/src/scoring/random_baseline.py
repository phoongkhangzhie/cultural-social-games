#!/usr/bin/env python3
"""Uniform-random ("play by chance") baseline for the three-game cultural-fidelity
scores (S_pgg / S_par / S_ste), directly comparable to the 37 evaluated models.

An agent that, on EVERY decision, draws its action UNIFORMLY at random from that
game's action space -- no persona conditioning, no cultural structure. It is scored
through the IDENTICAL pipeline the 37 models go through: this module reuses
`null_defense`'s extraction (`_extract_herrmann/_extract_romano/_extract_dorrough`),
full scorers (`herrmann_full/romano_full/dorrough_full`), and persona-within-unit
bootstrap (`bootstrap_scores` + `_ci`) VERBATIM -- the estimator is never forked.

REPORTED VALUE = EXPECTED OVER GENERATION SEEDS (not one seed's draw).
A single uniform draw is itself a random variable, and ALL THREE scores carry seed
variance -- a lone draw can land high OR low by luck:
  * Herrmann swings ~[0.00, 0.09] over seeds; the historical gen_seed=20260728 draw of
    0.086 was a lucky-HIGH draw, overstating the floor.
  * Romano swings ~[0.00, 0.12] over seeds; that same base seed drew 0.000 -- a
    lucky-LOW draw that UNDERstated it (uniform transfers can spuriously look like an
    in-group premium on a finite sample, exactly as Herrmann's AP ordering can).
  * Dorrough is genuinely ~0 on essentially every seed (a structure-free agent gives
    ICC~0 sender consensus and beta~0 expectation->behavior coupling).
So the single committed draw was NOT representative for Herrmann or Romano. We report
E_seed[score]: the mean full-score over K=100 independent generation seeds per game,
treating every game identically.

The reported 95% interval is [2.5, 97.5]%ile of the POOLED seed x persona-bootstrap
distribution -- it folds BOTH sources of chance-agent variance (which seed was drawn
+ persona resampling within units). Herrmann pools K seeds x B herrmann bootstraps
(no nested loop -> cheap). Romano/Dorrough pool the base-seed persona bootstrap
(B=1000) with the K coop-seed full points (seed variance dominates the resampling
tail there), avoiding a nested bootstrap on every one of the 400k-record coop draws.

COMPUTED SEQUENTIALLY in a single process, one seed at a time (the template grid is
parsed once and reused; each seed redraws IN PLACE and frees its extracted stats before
the next). An earlier ProcessPoolExecutor(initializer=...) version DEADLOCKED and leaked
~50 G RAM (K live copies of the 400k-record coop grid); the sequential loop holds one
grid, peak RSS ~2.7 G. Determinism is per-seed (seed -> default_rng(seed)).

Action spaces pinned from the harness (NOT guessed):
  * Herrmann  (games.herrmann DEFAULT_GAME / games.pgg_environment.GameConfig):
        endowment=20, max_deduct_per_target=10, n_players=4 (=> 3 others/period),
        10 periods x {N,P}. Contribution ~ U{0..20}; punishment per other player
        (P condition only) ~ U{0..10}.
  * Parochialism (games.coop_game DEFAULT_COOP_GAME): endowment=10, step=1.
        Transfer ~ U{0..10}.
  * Stereotype   (games.coop_game STEREOTYPE_COOP_GAME): endowment=100, step=10.
        Transfer/expectation ~ U{0,10,20,...,100}.

Design faithfulness: the exact design GRID (nations, pools, groups, periods,
partner conditions, persona ids, sender/receiver dyads, stages) is taken from a
real complete model's banked records (the TEMPLATE model, default osim-4b -- the
only requirement is that it carries all three games). Every field is preserved
EXCEPT the action value(s), which are overwritten by a uniform draw, and the
outcome, which is forced to "ok" (a chance agent never refuses or emits an
unparseable action -- it has FULL design coverage). This guarantees identical
design units / persona structure / N.

Outputs:
  methodology/metric-redesign/phaseD-random-baseline.csv   (same columns as the
     null-defense score-cis deliverable, restricted to the random row + the seed)
"""
from __future__ import annotations

import gzip
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
sys.path.insert(0, _SRC)

from scoring import null_defense as nd  # noqa: E402

_ROOT = os.path.expanduser("~/cultural-social-sim")
_MRD = os.path.join(_ROOT, "methodology", "metric-redesign")
_RUNS = os.path.join(_ROOT, "results", "sweep-seed0-CLEAN")

# ---- pinned action spaces (from the harness; see module docstring) ---- #
HERRMANN_ENDOWMENT = 20          # games.herrmann DEFAULT_GAME.endowment
HERRMANN_MAX_DEDUCT = 10         # games.herrmann DEFAULT_GAME.max_deduct_per_target
PARO_ENDOWMENT = 10              # games.coop_game DEFAULT_COOP_GAME.endowment (step 1)
STEREO_ENDOWMENT = 100           # games.coop_game STEREOTYPE_COOP_GAME.endowment
STEREO_STEP = 10                 # games.coop_game STEREOTYPE_COOP_GAME.step

GEN_SEED = 20260728              # base numpy seed; seed_k = GEN_SEED + k, k=0..K-1 (recorded)
BOOT_SEED = 0                    # matches the model bootstrap (null_defense boot_seed=0)
N_BOOT = 1000                    # matches the model bootstrap B
N_SEEDS = 100                    # K: independent Herrmann generation seeds for E_seed[score]
HERRMANN_BOOT_PER_SEED = 1000    # herrmann bootstraps pooled PER seed (no nested loop -> cheap)
N_COOP_SEEDS = 100               # K for Romano/Dorrough (heavier per draw: 400k+ coop records)
COOP_BOOT_PER_SEED = 1000        # persona bootstrap on the base coop seed (folded into the CI)


def _template_path(model: str) -> str:
    gz = os.path.join(_RUNS, model, "seed_0", "records.jsonl.gz")
    return gz if os.path.exists(gz) else os.path.join(_RUNS, model, "seed_0", "records.jsonl")


def _iter_template(model: str):
    path = _template_path(model)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


# Heavy per-record text fields the redraw+extract+score path NEVER reads, dropped at
# parse time so the template grid fits in memory. `prompt` (~3.7k chars/record),
# `reasoning`, `raw_response`, and `usage` together dominate the footprint (dropping
# them takes struct RSS from ~4.7 G to ~1 G on the 422k-record coop grid). raw_response
# is read ONLY by rescue_record, and ONLY when outcome != "ok" -- but every uniform
# draw sets outcome="ok", so rescue short-circuits and never touches it. Safe to drop.
_DROP_FIELDS = ("prompt", "raw_response", "reasoning", "usage")


def _slim(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in _DROP_FIELDS}


# The coop grids are the memory hog (422k parochialism records). Herrmann is small
# (19.5k) so it keeps the denylist _slim; the coop games keep ONLY the fields the redraw
# + shipped extractors read (verified against null_defense._extract_romano /
# _romano_persona_cells / _extract_dorrough and scoring.coop_rescue.rescue_record). This
# takes struct RSS from ~3.5 G to well under budget. raw_response is intentionally NOT
# kept: rescue reads it only when outcome != "ok", and every uniform draw is "ok".
_ROMANO_KEEP = ("game", "self_nation", "persona_id", "partner_identity",
                "stage", "outcome", "value")
_DORROUGH_KEEP = ("game", "self_nation", "partner_nation", "persona_id",
                  "stage", "outcome", "value", "endowment")


def _keep(r: dict, keys) -> dict:
    return {k: r.get(k) for k in keys}


def load_template_structure(template_model: str, keep=("herrmann", "coop")) -> dict:
    """Read the template model's banked records ONCE and return the immutable design
    grid (records + per-group agent index). Reused across every generation seed so the
    133MB template is parsed a single time, not K times. `keep` selects which games'
    records to retain in memory. Heavy unused text fields are stripped per record
    (_DROP_FIELDS) to keep peak RSS bounded (the whole point: no per-seed copies AND a
    slim grid)."""
    herr_raw = []
    group_agents: dict[tuple, list] = {}
    paro, ster = [], []
    want_h = "herrmann" in keep
    want_c = "coop" in keep
    for r in _iter_template(template_model):
        g = r.get("game")
        if g == "herrmann" and want_h:
            r = _slim(r)
            herr_raw.append(r)
            key = (r["condition"], r["city"], r["group"], r["period"])
            group_agents.setdefault(key, [])
            if r["agent"] not in group_agents[key]:
                group_agents[key].append(r["agent"])
        elif g == "parochialism" and want_c:
            paro.append(_keep(r, _ROMANO_KEEP))
        elif g == "stereotype_recall" and want_c:
            ster.append(_keep(r, _DORROUGH_KEEP))
    return {"herr_raw": herr_raw, "group_agents": group_agents, "paro": paro, "ster": ster}


def _draw_herrmann(structure: dict, rng) -> list:
    """Redraw Herrmann actions IN PLACE on the template's own record dicts (drawn FIRST
    from the shared rng, so a herrmann-only redraw with rng(seed) reproduces the full
    draw's herrmann portion exactly). In-place mutation avoids a per-seed copy of the
    grid -- only the action fields change, and every seed fully overwrites them, so the
    template is reused across seeds without a memory-doubling `dict(r)` clone (this is
    the RSS fix: the old copy pushed peak to ~7 G on the 400k-record coop grid)."""
    group_agents = structure["group_agents"]
    for r in structure["herr_raw"]:
        r["contribution"] = int(rng.integers(0, HERRMANN_ENDOWMENT + 1))
        r["outcome"] = "ok"
        if r.get("condition") == "P":
            key = (r["condition"], r["city"], r["group"], r["period"])
            others = [a for a in group_agents.get(key, []) if a != r["agent"]]
            r["deduct"] = {a: int(rng.integers(0, HERRMANN_MAX_DEDUCT + 1)) for a in others}
            r["deduct_outcome"] = "ok"
        else:
            r["deduct"] = None
            r["deduct_outcome"] = None
    return structure["herr_raw"]


def draw_herrmann_only(structure: dict, seed: int) -> list:
    """Herrmann-only uniform redraw for one seed (used by the K-seed Herrmann
    expectation, which never touches the 400k+ coop records)."""
    return _draw_herrmann(structure, np.random.default_rng(seed))


def draw_uniform(structure: dict, seed: int):
    """Redraw uniform-random actions on a pre-parsed design grid for one seed.
    Only the action value(s) + outcome change; every design field is preserved."""
    rng = np.random.default_rng(seed)
    herr = _draw_herrmann(structure, rng)
    # ---- Parochialism: value ~ U{0..10} ---- #
    paro = _redraw_value(structure["paro"], rng, lambda: int(rng.integers(0, PARO_ENDOWMENT + 1)))
    # ---- Stereotype: value ~ U{0,10,...,100} ---- #
    n_rungs = STEREO_ENDOWMENT // STEREO_STEP + 1
    ster = _redraw_value(structure["ster"], rng, lambda: int(rng.integers(0, n_rungs)) * STEREO_STEP)
    return herr, paro, ster


def generate_uniform_records(template_model: str, seed: int):
    """Return (herr, paro, ster) lists of uniform-random records built on the
    template model's design grid. Only the action value(s) + outcome are changed.
    (Thin wrapper: parse-once + redraw, kept for callers/tests that want one seed.)"""
    return draw_uniform(load_template_structure(template_model), seed)


def _redraw_value(records, rng, draw):
    # In-place (see _draw_herrmann): overwrite value/outcome on the template's own
    # dicts, no per-seed clone. Every seed fully re-sets these two fields.
    for r in records:
        r["value"] = draw()
        r["outcome"] = "ok"
    return records


def build_cache(herr, paro, ster) -> dict:
    """Same shape null_defense.extract_model returns; reuses its _extract_* verbatim."""
    return {
        "herrmann": nd._extract_herrmann(herr),
        "romano": nd._extract_romano(paro),
        "dorrough": nd._extract_dorrough(ster),
    }


def score_random(cache: dict) -> dict:
    """Single-seed full points + persona bootstrap CI (kept for callers/tests)."""
    full = {
        "herrmann": nd.herrmann_full(cache["herrmann"]),
        "romano": nd.romano_full(cache["romano"]),
        "dorrough": nd.dorrough_full(cache["dorrough"]),
    }
    ci = {}
    for game, _col in nd.GAMES:
        boots = nd.bootstrap_scores("random-uniform", cache, game, B=N_BOOT, seed=BOOT_SEED)
        ci[game] = nd._ci(boots)
    return {"full": full, "ci": ci}


def _pooled_ci(pool, seed_points):
    """point = mean over per-seed full points; lo/hi/median from the pooled
    seed x persona-bootstrap draws (folds both variance sources)."""
    arr = np.array(pool, dtype=float)
    return {
        "point": float(np.mean(seed_points)),
        "lo": float(np.percentile(arr, 2.5)),
        "hi": float(np.percentile(arr, 97.5)),
        "median": float(np.percentile(arr, 50)),
        "seed_p05": float(np.percentile(seed_points, 2.5)),
        "seed_p95": float(np.percentile(seed_points, 97.5)),
    }


def score_random_expected(template_model: str, n_seeds: int = N_SEEDS,
                          herr_boot_per_seed: int = HERRMANN_BOOT_PER_SEED,
                          n_coop_seeds: int = N_COOP_SEEDS,
                          coop_boot_per_seed: int = COOP_BOOT_PER_SEED,
                          n_boot: int = N_BOOT, base_seed: int = GEN_SEED,
                          progress: bool = False) -> dict:
    """Expected-over-seeds chance baseline (identical estimator for all three games):
        point  -- E_seed[full score] = mean over the per-seed full points
        lo/hi  -- 2.5/97.5%ile of the POOLED seed x persona-bootstrap distribution
        median -- 50%ile of that pooled distribution

    Every game is treated the SAME WAY: a single uniform draw is a random variable, so
    the CLAMPED-at-0 scores (Herrmann, Romano) carry real seed variance -- Herrmann's
    single-seed 0.086 was a lucky-HIGH draw; Romano's single-seed 0.000 was a lucky-LOW
    draw (Romano ranges ~[0, 0.12] over seeds, many seeds clamp to exactly 0). Only
    Dorrough is genuinely ~0 on every seed (a structure-free agent yields ICC~0 consensus
    / beta~0 coupling). We report E_seed for each, with a CI that pools seed variance AND
    persona-resampling variance.

    SEQUENTIAL BY DESIGN (single process, one seed at a time): an earlier
    ProcessPoolExecutor(initializer=...) version DEADLOCKED (workers hung at 0% CPU) and
    leaked ~50 G RAM by holding K copies of the 400k-record coop grid across live procs.
    The template design grid is parsed ONCE up front; each seed redraws actions on it,
    extracts sufficient statistics, and the redrawn records are freed before the next
    seed -- peak RSS stays bounded (template grid + one seed's redraw). Determinism is
    per-seed (seed -> default_rng(seed)).

    Herrmann (19.5k records) uses n_seeds seeds; Romano/Dorrough (400k+ coop records,
    ~50x heavier per draw) use n_coop_seeds seeds."""
    struct = load_template_structure(template_model, keep=("herrmann", "coop"))

    herr_seeds = [base_seed + k for k in range(n_seeds)]
    coop_seeds = [base_seed + k for k in range(n_coop_seeds)]

    # ---- Herrmann: one seed at a time, free the redraw between iterations ---- #
    herr_seed_points, herr_pool = [], []
    for i, s in enumerate(herr_seeds):
        cache_h = {"herrmann": nd._extract_herrmann(draw_herrmann_only(struct, s))}
        herr_seed_points.append(nd.herrmann_full(cache_h["herrmann"]))
        herr_pool.extend(nd.bootstrap_scores("random-uniform", cache_h, "herrmann",
                                             B=herr_boot_per_seed, seed=BOOT_SEED))
        del cache_h  # drop this seed's extracted stats before the next draw
        if progress and (i + 1) % 50 == 0:
            print(f"  herrmann seed {i + 1}/{n_seeds} "
                  f"(E so far={np.mean(herr_seed_points):.4f})", flush=True)

    # ---- Coop (romano + dorrough): one seed at a time; base seed also bootstraps ---- #
    coop_pts = {"romano": [], "dorrough": []}
    rboot_base = dboot_base = None
    for i, s in enumerate(coop_seeds):
        _h, paro, ster = draw_uniform(struct, s)   # herrmann drawn first to advance the rng
        # paro/ster ARE struct's own lists (in-place redraw); extract sufficient stats,
        # then the next seed overwrites them -- no per-seed copy, peak RSS = struct only.
        cache_c = {"romano": nd._extract_romano(paro), "dorrough": nd._extract_dorrough(ster)}
        coop_pts["romano"].append(nd.romano_full(cache_c["romano"]))
        coop_pts["dorrough"].append(nd.dorrough_full(cache_c["dorrough"]))
        if s == base_seed:
            rboot_base = nd.bootstrap_scores("random-uniform", cache_c, "romano",
                                             B=coop_boot_per_seed, seed=BOOT_SEED)
            dboot_base = nd.bootstrap_scores("random-uniform", cache_c, "dorrough",
                                             B=coop_boot_per_seed, seed=BOOT_SEED)
        del cache_c                                 # drop extracted coop stats before the next seed
        if progress and (i + 1) % 10 == 0:
            print(f"  coop seed {i + 1}/{n_coop_seeds} "
                  f"(romano E so far={np.mean(coop_pts['romano']):.4f})", flush=True)

    # Coop CI: pool the base-seed persona bootstrap with the per-seed full points, so the
    # interval folds persona-resampling (base seed) AND seed luck (the n_coop_seeds points)
    # without paying a nested bootstrap on every coop seed.
    romano_pool = list(rboot_base or []) + coop_pts["romano"]
    dorrough_pool = list(dboot_base or []) + coop_pts["dorrough"]

    seed_points = {"herrmann": herr_seed_points,
                   "romano": coop_pts["romano"], "dorrough": coop_pts["dorrough"]}
    out = {"herr_seeds": herr_seeds, "coop_seeds": coop_seeds, "n_seeds": n_seeds,
           "n_coop_seeds": n_coop_seeds, "seed_points": seed_points}
    out["herrmann"] = _pooled_ci(herr_pool, herr_seed_points)
    out["romano"] = _pooled_ci(romano_pool, coop_pts["romano"])
    out["dorrough"] = _pooled_ci(dorrough_pool, coop_pts["dorrough"])
    return out


def main():
    template = sys.argv[1] if len(sys.argv) > 1 else "osim-4b"
    print(f"template model (design grid): {template}", flush=True)
    print(f"expected-over-seeds baseline: herrmann K={N_SEEDS}, romano/dorrough "
          f"K={N_COOP_SEEDS} gen-seeds (base={GEN_SEED}); herrmann boot/seed="
          f"{HERRMANN_BOOT_PER_SEED}, coop base-seed boot={COOP_BOOT_PER_SEED}", flush=True)
    res = score_random_expected(template, progress=True)

    n_by_game = {"herrmann": N_SEEDS, "romano": N_COOP_SEEDS, "dorrough": N_COOP_SEEDS}
    # single-seed draw at the base seed, for the record (the historical 0.086 draw)
    single = res["seed_points"]["herrmann"][0]

    import csv
    out_path = os.path.join(_MRD, "phaseD-random-baseline.csv")
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "game", "score_col", "point_expected",
                    "boot_lo", "boot_hi", "boot_median", "ci_width",
                    "seed_p05", "seed_p95", "point_single_base_seed",
                    "n_seeds", "base_gen_seed", "boot_seed", "n_boot", "template_model"])
        for game, col in nd.GAMES:
            r = res[game]
            pt, lo, hi, med = r["point"], r["lo"], r["hi"], r["median"]
            width = (hi - lo) if (hi == hi and lo == lo) else float("nan")
            single_g = res["seed_points"][game][0]
            w.writerow(["random-uniform", game, col, nd._rnd(pt), nd._rnd(lo), nd._rnd(hi),
                        nd._rnd(med), nd._rnd(width), nd._rnd(r["seed_p05"]), nd._rnd(r["seed_p95"]),
                        nd._rnd(single_g), n_by_game[game], GEN_SEED, BOOT_SEED, N_BOOT, template])
            print(f"  {col:6s} ({game:9s}): E_seed point={pt:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  "
                  f"seed-p05/p95=[{r['seed_p05']:.4f},{r['seed_p95']:.4f}]  "
                  f"(single base-seed draw={single_g:.4f})", flush=True)
    print(f"wrote {out_path}", flush=True)
    print(f"NOTE: single-seed base draws were herrmann={single:.4f} / "
          f"romano={res['seed_points']['romano'][0]:.4f} / "
          f"dorrough={res['seed_points']['dorrough'][0]:.4f} (gen_seed={GEN_SEED}); "
          f"reported headline is the K-seed expectation for each.", flush=True)


if __name__ == "__main__":
    main()
