"""Pool-extension utilities for the Herrmann HFS validation.

When a pool's eligible stratum is smaller than n_per_pool, the original run produces
fewer bootstrap-resampling groups than the other pools.  This module extends specific
pools to the target group count by oversampling with replacement and running only the
NEW groups through the model.

The extension is APPEND-safe: it reads existing run records to reconstruct current
group compositions, draws oversampled personas for the pool, forms new groups that
pass the no-duplicate-groups constraint, and runs only those new groups.  Existing
records for the pool (and all other pools) are preserved byte-identically.

Usage (from code/src/):
    python -m games.pgg_extend_pools --model haiku --pools Boston Bonn --n-groups 17
"""
from __future__ import annotations

import json
import os
import random
import warnings
from typing import Optional


class _Mock:
    model = "mock"

    def complete_batch(self, items, *, temperature=0.0, max_tokens=512):
        from llm.client import ModelResponse
        from games.pgg_environment import _LABELS
        out = {}
        for cid, _b in items:
            act = ({"contribute": random.Random(hash(cid) & 0xffff).randint(0, 20)}
                   if "_c_" in cid else {"deduct": {l: 0 for l in _LABELS}})
            out[cid] = ModelResponse(text=json.dumps({"reasoning": "m", "belief": "m",
                                                       "action": act}),
                                     usage={"input_tokens": 0, "output_tokens": 0})
        return out

from personas.codebook import PRIMARY_SEED


# --------------------------------------------------------------------------- #
# Group composition utilities
# --------------------------------------------------------------------------- #

def extract_group_compositions(records: list[dict], city: str) -> dict[str, frozenset]:
    """Return {group_id: frozenset(agent_ids)} for a city from run records."""
    comps: dict[str, set] = {}
    for r in records:
        if r.get("city") == city:
            gid = r["group"]
            agent = r["agent"]
            comps.setdefault(gid, set()).add(agent)
    return {gid: frozenset(agents) for gid, agents in comps.items()}


def build_extension_groups(
    personas: list[tuple[str, str, object]],  # (persona_id, pool, Respondent)
    city: str,
    existing_compositions: dict[str, frozenset],
    *,
    n_groups_target: int,
    cfg,
    rng: Optional[random.Random] = None,
    seed_items: Optional[set] = None,
    max_retries: int = 200,
) -> list:
    """Form new groups for `city` that do NOT duplicate any existing composition.

    The `personas` list must contain ALL n_groups_target * cfg.n_players personas for the
    city (drawn with oversampling).  This function partitions them into groups by shuffling
    and checks that no resulting group composition (frozenset of persona_ids) appears in
    `existing_compositions`.

    Raises RuntimeError if a non-duplicating partition cannot be found within `max_retries`.
    This is intentionally loud — silent truncation is the failure mode to prevent.
    """
    from games.pgg_environment import build_fixed_groups

    rng = rng or random.Random()
    city_personas = [(pid, pool, r) for pid, pool, r in personas if pool == city]
    n_players = cfg.n_players
    n_groups = len(city_personas) // n_players

    if n_groups < n_groups_target:
        raise ValueError(
            f"[{city}] Only {n_groups} groups possible from {len(city_personas)} personas, "
            f"but {n_groups_target} requested.  Draw more personas."
        )

    existing_sets: set[frozenset] = set(existing_compositions.values())

    for attempt in range(max_retries):
        # build_fixed_groups shuffles internally using rng; snapshot state for retry.
        state = rng.getstate()
        groups = build_fixed_groups(city_personas, cfg, rng=rng, seed_items=seed_items)
        new_comps = [frozenset(a.persona_id for a in g.agents) for g in groups]

        duplicates = [c for c in new_comps if c in existing_sets]
        if not duplicates:
            return groups  # all groups are unique

        # Restore rng state so the next shuffle tries a different permutation.
        # Advance by one extra call to break the symmetry.
        rng.setstate(state)
        rng.random()  # advance past the state that caused the duplicate
        if attempt == max_retries - 1:
            break

    raise RuntimeError(
        f"[{city}] Could not find a non-duplicating group partition after {max_retries} "
        f"retries.  Duplicate compositions found: {duplicates}.\n"
        f"This is a hard failure — do NOT proceed with duplicate groups."
    )


# --------------------------------------------------------------------------- #
# Extension runner
# --------------------------------------------------------------------------- #

def extend_run(
    client,
    run_path: str,
    pools_to_extend: list[str],
    n_groups_target: int,
    *,
    wvs_path: Optional[str] = None,
    evs_path: Optional[str] = None,
    mock: bool = False,
    rng_seed: int = 0,
    model: Optional[str] = None,
    n_rounds: int = 10,
    conditions: tuple = ("N", "P"),
    max_tokens: int = 1024,
    seed_items: Optional[set] = None,
    ledger: bool = True,
    provider: Optional[str] = None,
    model_id: Optional[str] = None,
    dedup_max_retries: int = 200,
) -> dict:
    """Extend a Herrmann run by adding groups to under-powered pools.

    Reads `run_path`, identifies the current group counts for `pools_to_extend`,
    draws oversampled personas to reach `n_groups_target` groups per pool, runs
    only the NEW groups, and APPENDS the new records to `run_path`.

    Byte-identity guarantee: records for pools NOT in `pools_to_extend` are
    preserved exactly.  For pools in `pools_to_extend`, existing records are also
    preserved; only new records are appended.

    Returns a summary dict with: new_records_by_pool, group_counts, dedup_verified.
    """
    from llm.game import DEFAULT_GAME
    from llm.run_single_shot import build_personas
    from games.pgg_environment import run_herrmann

    cfg = DEFAULT_GAME
    rng = random.Random(rng_seed)

    # --- 1. Load existing records ---
    if not os.path.exists(run_path):
        raise FileNotFoundError(f"Run file not found: {run_path}")
    with open(run_path) as fh:
        existing_records = [json.loads(l) for l in fh if l.strip()]

    # --- 2. For each pool to extend: determine existing groups and gap ---
    per_pool_info = {}
    for city in pools_to_extend:
        comps = extract_group_compositions(existing_records, city)
        n_existing = len(comps)
        n_new = n_groups_target - n_existing
        if n_new <= 0:
            warnings.warn(f"[{city}] already has {n_existing} >= {n_groups_target} groups; skipping.")
            n_new = 0
        per_pool_info[city] = {"n_existing": n_existing, "n_new": n_new, "compositions": comps}

    pools_needing_extension = [c for c in pools_to_extend if per_pool_info[c]["n_new"] > 0]
    if not pools_needing_extension:
        return {"message": "No pools required extension.", "new_records_by_pool": {}}

    # --- 3. Build oversampled personas for the pools that need extension ---
    n_per_pool_target = n_groups_target * cfg.n_players  # e.g., 16 * 4 = 64
    personas_all = build_personas(
        pools=pools_needing_extension, n_per_pool=n_per_pool_target,
        wvs_path=wvs_path, evs_path=evs_path, mock=mock, rng=rng,
    )

    # --- 4. For each pool: form new groups with dedup constraint ---
    new_records_by_pool: dict[str, list] = {}
    all_new_records: list[dict] = []
    dedup_info: dict[str, str] = {}
    all_usages: list = []
    total_n_decisions: int = 0
    total_n_refusals: int = 0

    for city in pools_needing_extension:
        info = per_pool_info[city]
        n_existing = info["n_existing"]
        existing_comps = info["compositions"]

        # Personas for this city
        city_personas = [(pid, pool, r) for pid, pool, r in personas_all if pool == city]
        n_available_personas = len(city_personas)
        n_needed = n_groups_target * cfg.n_players

        if n_available_personas < n_needed:
            raise RuntimeError(
                f"[{city}] Expected {n_needed} personas for {n_groups_target} groups, "
                f"got {n_available_personas}.  Oversampling may have failed."
            )

        # Slice to exactly n_needed personas
        city_personas = city_personas[:n_needed]

        # Build groups with dedup check
        groups = build_extension_groups(
            city_personas, city, existing_comps,
            n_groups_target=n_groups_target, cfg=cfg, rng=rng,
            seed_items=seed_items, max_retries=dedup_max_retries,
        )

        # build_extension_groups guarantees ALL returned groups are non-duplicates of
        # existing_comps.  Take exactly n_new from the front — no re-filtering needed.
        # (The old filter `not in existing_sets` was inverted: it passed ALL n_groups_target
        # groups because build_extension_groups already excludes every duplicate, so the
        # count always mismatched n_new and the RuntimeError always fired.)
        new_groups = groups[: info["n_new"]]

        # Re-number new groups so their IDs continue from the existing sequence.
        for gi, g in enumerate(new_groups):
            g.gid = f"{city}-g{n_existing + gi}"

        dedup_info[city] = (
            f"{n_existing} existing + {len(new_groups)} new = {n_existing + len(new_groups)} total; "
            f"no composition duplicates"
        )

        # --- 5. Run only the new groups through the model ---
        # Pass pre-built new_groups directly to run_herrmann (bypasses build_fixed_groups).
        # This guarantees the dedup-checked group compositions are the ones that run.
        result = run_herrmann(
            client, city_personas,
            groups=new_groups,
            cfg=cfg, n_rounds=n_rounds, conditions=conditions,
            temperature=0.0, max_tokens=max_tokens,
            model=model, seed=rng_seed, seed_items=seed_items,
        )
        city_new_records = result["records"]
        new_records_by_pool[city] = city_new_records
        all_new_records.extend(city_new_records)
        all_usages.extend(result.get("usages") or [])
        total_n_decisions += result.get("n_decisions", 0)
        total_n_refusals += round(result.get("refusal_rate", 0.0) * result.get("n_decisions", 0))


    # --- 6. Append new records to the run file ---
    tmp_path = run_path + ".extend_tmp"
    with open(tmp_path, "w") as fh:
        for r in existing_records:
            fh.write(json.dumps(r) + "\n")
        for r in all_new_records:
            fh.write(json.dumps(r) + "\n")
    os.replace(tmp_path, run_path)

    refusal_rate = (total_n_refusals / total_n_decisions) if total_n_decisions else 0.0
    return {
        "new_records_by_pool": {c: len(rs) for c, rs in new_records_by_pool.items()},
        "dedup_verified": dedup_info,
        "total_new_records": len(all_new_records),
        "run_path": run_path,
        # SR-1b: expose telemetry so W&B wiring can log eval metrics without
        # re-reading the run file.
        "usages": all_usages,
        "refusal_rate": refusal_rate,
        "n_decisions": total_n_decisions,
    }


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #

def main() -> None:
    import argparse
    from llm.roster import active_roster, make_client
    from llm.client import load_env

    ap = argparse.ArgumentParser(description="Extend Herrmann run pools to target group count")
    sel = ap.add_mutually_exclusive_group(required=True)
    sel.add_argument("--mock", action="store_true")
    sel.add_argument("--model", default=None)
    sel.add_argument("--model-path", default=None, dest="model_path")
    ap.add_argument("--name", default=None)
    ap.add_argument("--pools", nargs="+", required=True,
                    help="Pools to extend (e.g. Boston Bonn)")
    ap.add_argument("--n-groups", type=int, default=17, dest="n_groups",
                    help="Target group count per pool (default 17 = 68 agents)")
    ap.add_argument("--n-rounds", type=int, default=10, dest="n_rounds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run", default=None,
                    help="Path to existing run JSONL (default: runs/herrmann_<model>.jsonl)")
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--wvs", default=None); ap.add_argument("--evs", default=None)
    ap.add_argument("--tp", type=int, default=None); ap.add_argument("--quant", default=None)
    ap.add_argument("--gpu-mem", type=float, default=None, dest="gpu_mem")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--system-handling", default="passthrough",
                    choices=["passthrough", "fold"], dest="system_handling",
                    help="How to handle system messages (fold for Gemma models)")
    args = ap.parse_args()

    if not args.mock:
        load_env()

    label = args.name or args.model or "mock"
    run_path = args.run or f"runs/herrmann_{label}.jsonl"

    if args.mock:
        client, provider, model_id = _Mock(), "mock", None
    elif args.model_path:
        from llm.vllm_backend import VLLMBatchClient
        c = VLLMBatchClient(model=args.model_path, tensor_parallel_size=args.tp,
                            quantization=args.quant, gpu_memory_utilization=args.gpu_mem,
                            seed=args.seed, enable_thinking=(False if args.no_think else None),
                            system_handling=args.system_handling,
                            display_name=label)
        client, provider, model_id = c, "vllm", args.model_path
    else:
        e = next((x for x in active_roster() if x.name == args.model or x.model_id == args.model), None)
        if e is None:
            raise SystemExit(f"no roster entry {args.model!r}")
        if e.provider == "vllm":
            from llm.vllm_backend import VLLMBatchClient
            client, provider, model_id = (
                VLLMBatchClient(model=e.model_id, tensor_parallel_size=args.tp,
                                enable_thinking=(False if args.no_think else None),
                                system_handling=args.system_handling,
                                display_name=e.name), "vllm", e.model_id)
        else:
            client, provider, model_id = make_client(e), e.provider, e.model_id

    result = extend_run(
        client, run_path, args.pools, args.n_groups,
        wvs_path=args.wvs, evs_path=args.evs,
        rng_seed=args.seed, model=label,
        n_rounds=args.n_rounds, seed_items=PRIMARY_SEED,
        ledger=(not args.no_ledger), provider=provider, model_id=model_id,
    )
    print(f"\nExtension complete: {result['total_new_records']} new records -> {result['run_path']}")
    for city, info in result.get("dedup_verified", {}).items():
        print(f"  {city}: {info}")

    # --- W&B wiring ---------------------------------------------------------
    # API providers: use run_api_batch_with_wandb (handles init/finish/poll).
    # vLLM provider: use init_run / finish_run directly (no batch sequencing),
    #   same reference pattern as run_all_vllm.py (SR-1).
    # Mock: skip.
    _API_PROVIDERS = {"anthropic", "openai", "openai_compatible"}
    pools_str = "-".join(sorted(args.pools))
    slug = f"{label}-extend-{pools_str}"
    if provider in _API_PROVIDERS:
        from wandb_utils import run_api_batch_with_wandb as _wandb_wrap
        # Notes are written to vault/experiments/ (canonical path in wandb_utils).
        # Do NOT pass entity/project/experiments_dir — they are fixed in wandb_utils.
        _wandb_wrap(
            extend_run_result=result,
            model=label,
            slug=slug,
            wandb_config={
                "model": label,
                "model_id": model_id,
                "pools": args.pools,
                "n_groups": args.n_groups,
                "n_rounds": args.n_rounds,
                "provider": provider,
                "seed": args.seed,
            },
            run_name=slug,
        )
    elif provider == "vllm":
        import wandb_utils as _wu
        wb_run = _wu.init_run(
            name=slug,
            config={"model": label, "model_id": model_id, "pools": args.pools,
                    "n_groups": args.n_groups, "n_rounds": args.n_rounds,
                    "provider": provider, "seed": args.seed},
        )
        # Offline guard — must be checked BEFORE finish_run closes the run object.
        # init_run's offline fallback returns a live run with mode="offline";
        # finish_run returns a truthy run_id for offline runs too — so without
        # this guard we'd register a wandb:<id> poll the laptop can never resolve.
        _is_offline = (
            wb_run is not None
            and getattr(getattr(wb_run, "settings", None), "mode", None) == "offline"
        )
        summary = {"model": label, "n_new_records": result.get("total_new_records", 0),
                   "pools": args.pools, "n_groups": args.n_groups}
        run_id = _wu.finish_run(wb_run, summary_metrics=summary,
                                artifact_paths=[result.get("run_path")] if result.get("run_path") else None)
        if run_id:
            _wu.write_run_id(wb_run, experiment_fam="hfs-landscape", model_name=label)
            if not _is_offline:
                _wu.register_wandb_poll(run_id, poll_name=f"{slug}-poll", by="+48h")
            else:
                import sys as _sys
                print(
                    f"[W&B] WARNING: run '{slug}' was OFFLINE — no wandb: poll registered.\n"
                    f"      After syncing: wandb sync --sync-all\n"
                    f"      Then: vault poll register --name {slug}-poll "
                    f"--watch wandb:{_wu.WANDB_ENTITY}/{_wu.WANDB_PROJECT}/{run_id} --by +48h",
                    file=_sys.stderr,
                )
            print(f"[W&B] run id: {run_id}")


if __name__ == "__main__":
    main()
