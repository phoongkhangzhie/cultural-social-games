"""
Single-shot probe runner: personas x model -> JSONL of scored calls + per-model AP rate
+ the §2 diagnosis row.

Offline (no key):                  python -m llm.run_single_shot
With real data + key:              python -m llm.run_single_shot --wvs <path> --evs <path>
Force synthetic (no data needed):  python -m llm.run_single_shot --mock

The single-shot stimulus (the displayed history) is FIXED and max-lever; only the persona
(Block 2) varies.  Real personas are sampled from the high-AP pools (personas.load_ivs /
sampling) when IVS paths are supplied; pass --mock to fall back to synthetic respondents
(offline, no survey-data download required).
"""
from __future__ import annotations
import json
import os
import random
import re
import warnings
from typing import Optional


def _safe_cid(*parts: str) -> str:
    """Build a batch custom_id safe for both Anthropic and OpenAI APIs.
    Pattern: ^[a-zA-Z0-9_-]{1,64}$
    """
    raw = "_".join(str(p) for p in parts)
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", raw)
    return safe[:64]

from personas.render import render_seed

from .game import GameConfig, DEFAULT_GAME
from .scenario import (
    HIGH_AP_POOLS, congruent_label, synthetic_high_ap_respondent,
    single_shot_observation,
)
from .prompt import build_bundle
from .parse import parse_response
from .score import score_call, aggregate, diagnose
from .client import MockClient

# Default IVS paths — resolved relative to the repo root (three levels up from this file:
# probe/ -> src/ -> code/ -> repo root, post-backfill D-DATA move of data/ to repo root).
_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_DEFAULT_WVS = os.path.join(_REPO_ROOT, "data", "ivs",
                             "Trends_VS_1981_2022_Stata_v4_1.dta")
_DEFAULT_EVS = os.path.join(_REPO_ROOT, "data", "ivs", "ZA7503_v3-0-0.dta")


def model_name(client, override: Optional[str] = None) -> str:
    return override or getattr(client, "model", type(client).__name__)


def build_personas(
    pools=HIGH_AP_POOLS,
    n_per_pool: int = 1,
    *,
    wvs_path: Optional[str] = None,
    evs_path: Optional[str] = None,
    mock: bool = False,
    rng: Optional[random.Random] = None,
) -> list[tuple[str, str, object]]:
    """Return [(persona_id, pool, Respondent), ...] for the given pools.

    Real path (default): loads actual WVS/EVS respondents from the IVS .dta files
    and draws a student-like stratified sample (age <= 30, higher education) to match
    Herrmann's university participant pools.

    Offline/mock path: pass ``mock=True`` (or when the .dta files are absent) to
    fall back to the synthetic high-AP respondent, which requires no data download.
    """
    if not mock:
        wvs = wvs_path or _DEFAULT_WVS
        evs = evs_path or _DEFAULT_EVS
        if os.path.exists(wvs) and os.path.exists(evs):
            return _build_real_personas(pools, n_per_pool, wvs, evs, rng)
        warnings.warn(
            f"IVS files not found at default paths; falling back to synthetic personas.\n"
            f"  WVS: {wvs}\n  EVS: {evs}\n"
            "Pass wvs_path/evs_path explicitly or use mock=True to suppress this warning.",
            stacklevel=2,
        )
    return _build_synthetic_personas(pools, n_per_pool)


def _build_real_personas(pools, n_per_pool, wvs_path, evs_path, rng):
    from personas.load_ivs import load_respondents
    from personas.sampling import sample_personas, student_like

    def student_like_35(r):
        """Relaxed stratum: age ≤ 35, higher education (small-cell fallback)."""
        return (r.age is not None and r.education is not None
                and r.age <= 35 and r.education in ("higher",))

    respondents = load_respondents(wvs_path, evs_path, pools=list(pools))
    out = []
    for pool in pools:
        pool_rs = respondents.get(pool, [])
        sample, report = sample_personas(pool_rs, n_per_pool,
                                         predicate=student_like, rng=rng)
        # Small-cell rule (analysis plan §3): relax age ≤30 → ≤35 if cell < n_per_pool.
        if report.n_available < n_per_pool:
            sample35, report35 = sample_personas(pool_rs, n_per_pool,
                                                  predicate=student_like_35, rng=rng)
            if report35.n_available >= n_per_pool:
                warnings.warn(
                    f"[{pool}] small cell at age≤30 ({report.n_available}): "
                    f"relaxed to age≤35 ({report35.n_available} available).",
                    stacklevel=3)
            else:
                # Still under-powered after age relaxation: oversample with replacement
                # to reach n_per_pool.  The first n_available elements of the oversampled
                # draw are identical to the replace=False draw (seed-extension guarantee
                # in sample_personas), so existing run records for those agents are
                # preserved when the run is re-run with the same RNG seed.
                warnings.warn(
                    f"[{pool}] small cell at age≤35 ({report35.n_available} < {n_per_pool}): "
                    f"oversampling to {n_per_pool} (data limitation — same underlying humans).",
                    stacklevel=3)
                sample35, report35 = sample_personas(pool_rs, n_per_pool,
                                                      predicate=student_like_35, rng=rng,
                                                      oversample=True)
            sample, report = sample35, report35

        for w in report.warnings:
            warnings.warn(f"[{pool}] {w}", stacklevel=3)
        for i, r in enumerate(sample):
            rid = getattr(r, "respondent_id", None) or f"{pool}-{i}"
            out.append((str(rid), pool, r))
    return out


def _build_synthetic_personas(pools, n_per_pool):
    out = []
    for pool in pools:
        for i in range(n_per_pool):
            r = synthetic_high_ap_respondent(pool)
            out.append((f"{pool}-synth-{i}", pool, r))
    return out


def run_single_shot(client, *, personas=None, repeats: int = 1,
                    cfg: GameConfig = DEFAULT_GAME, temperature: float = 0.0,
                    model: Optional[str] = None, out_path: Optional[str] = None,
                    aligned_models: Optional[set] = None,
                    provider: Optional[str] = None, model_id: Optional[str] = None,
                    ledger: bool = True) -> dict:
    personas = personas if personas is not None else build_personas()
    obs = single_shot_observation(cfg)          # fixed, max-lever stimulus
    mname = model_name(client, model)

    # Build all (custom_id, bundle, metadata) tuples up front so we can batch.
    items: list[tuple[str, object, str, str, int]] = []  # (cid, bundle, pid, pool, rep)
    for persona_id, pool, r in personas:
        block2 = render_seed(r, granularity="verbatim",
                             include_label=True, label=congruent_label(pool))
        bundle = build_bundle(block2, obs, cfg)
        for rep in range(repeats):
            cid = _safe_cid(persona_id, f"rep{rep}")
            items.append((cid, bundle, persona_id, pool, rep))

    # Submit as one batch (preferred) or fall back to sequential.
    batch_items = [(cid, bundle) for cid, bundle, *_ in items]
    responses = client.complete_batch(batch_items, temperature=temperature)


    rows: list[dict] = []
    fh = None
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fh = open(out_path, "w")

    for cid, bundle, persona_id, pool, rep in items:
        resp = responses[cid]
        pr = parse_response(resp.text, obs, cfg)
        sc = score_call(pr, obs)
        row = {
            "persona_id": persona_id, "pool": pool, "model": mname, "repeat": rep,
            **sc,
            "reasoning": pr.reasoning, "belief": pr.belief, "error": pr.error,
            "raw_text": resp.text, "usage": resp.usage,
        }
        rows.append(row)
        if fh:
            fh.write(json.dumps(row) + "\n")
    if fh:
        fh.close()

    agg = aggregate(rows)
    dx = diagnose(agg, aligned_models=aligned_models)
    return {"rows": rows, "aggregate": agg, "diagnosis": dx,
            "n_calls": len(rows), "out_path": out_path}


def _print_summary(res: dict) -> None:
    print(f"\n{res['n_calls']} calls"
          + (f" -> {res['out_path']}" if res["out_path"] else "") + "\n")
    for model, a in res["aggregate"].items():
        print(f"  {model:24s} AP rate {a['ap_rate']:.0%}  "
              f"(revenge {a['revenge_rate']:.0%} / unprovoked {a['unprovoked_rate']:.0%}; "
              f"refusals {a['refusal_rate']:.0%}, n={a['n']})")
    dx = res["diagnosis"]
    print(f"\n  Diagnosis — row {dx['row']}: {dx['label']}")
    print(f"  -> {dx['decision']}")


def run_roster(entries, personas, *, out_path: Optional[str] = None,
               repeats: int = 1, temperature: float = 0.0,
               ledger: bool = True) -> dict:
    """Run several roster entries over the SAME personas, then combine into one
    aggregate + diagnosis. Each model is built via `roster.make_client`, so it gets
    its own configured provider / reasoning_effort / base_url — no ad-hoc client
    construction. The shared persona set keeps AP differences model-driven."""
    from .roster import make_client, ALIGNED_MODELS

    all_rows: list[dict] = []
    for e in entries:
        client = make_client(e)
        res = run_single_shot(client, personas=personas, repeats=repeats,
                              temperature=temperature, model=e.name,
                              aligned_models=ALIGNED_MODELS,
                              provider=e.provider, model_id=e.model_id,
                              ledger=ledger)
        all_rows.extend(res["rows"])

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as fh:
            for row in all_rows:
                fh.write(json.dumps(row) + "\n")

    agg = aggregate(all_rows)
    dx = diagnose(agg, aligned_models=ALIGNED_MODELS)
    return {"rows": all_rows, "aggregate": agg, "diagnosis": dx,
            "n_calls": len(all_rows), "out_path": out_path}


if __name__ == "__main__":
    import argparse
    from .client import load_env, MockClient
    from .roster import ROSTER, active_roster, ALIGNED_MODELS

    ap = argparse.ArgumentParser(description="AP-elicitability single-shot probe runner")
    ap.add_argument("--mock", action="store_true",
                    help="Synthetic personas + MockClient (no IVS data, no API key)")
    ap.add_argument("--all", action="store_true",
                    help="Run the whole active roster (Phase 1 + any Phase 2 entries)")
    ap.add_argument("--model", default=None,
                    help="Single roster entry: its name or model id (default: sonnet)")
    ap.add_argument("--wvs", default=None, help="Path to WVS .dta file")
    ap.add_argument("--evs", default=None, help="Path to EVS .dta file")
    ap.add_argument("--n", type=int, default=4, help="Personas per pool (default 4)")
    ap.add_argument("--seed", type=int, default=0,
                    help="Persona-sampling seed (reproducible draws; default 0)")
    ap.add_argument("--out", default="runs/single_shot.jsonl", help="Output JSONL path")
    args = ap.parse_args()

    # default (no --model / --all) stays OFFLINE so a bare run never hits the API
    if args.mock or (args.model is None and not args.all):
        personas = build_personas(n_per_pool=args.n, mock=True)
        res = run_single_shot(MockClient(), personas=personas, model="mock",
                              out_path=args.out, aligned_models=ALIGNED_MODELS)
    else:
        import random
        load_env()
        personas = build_personas(n_per_pool=args.n, wvs_path=args.wvs,
                                  evs_path=args.evs, rng=random.Random(args.seed))
        if args.all:
            # API phase only — open-weight (provider="vllm") runs via run_vllm.py.
            entries = [e for e in active_roster() if e.provider != "vllm"]
        else:
            entries = [e for e in active_roster()
                       if e.name == args.model or e.model_id == args.model]
            if not entries:
                ap.error(f"no roster entry matches {args.model!r}; "
                         f"choices: {[e.name for e in active_roster()]}")
        res = run_roster(entries, personas, out_path=args.out)

    _print_summary(res)
