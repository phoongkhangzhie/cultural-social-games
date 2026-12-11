#!/usr/bin/env python3
"""
Merge job (2026-07-18, game-split scope addition): reassembles the combined
`records.jsonl` + `run_manifest.json` a model's directory needs for
`sanity_check.py`/scoring, from the per-game outputs written by 3 CONCURRENT
single-game `run_full.py --games <one game>` jobs (herrmann-job,
parochialism-job, stereotype_recall-job -- one GPU allocation each, its own
DP fan-out, its own PORT).

Rationale: running the 3 games as separate concurrent SLURM jobs (rather than
sequentially in one job) lets each game's own DP-fan-out finish that game as
fast as its own GPU allocation allows -- the whole model's wall clock is then
the SLOWEST of the 3 games, not their sum, freeing the model's disk footprint
sooner (Khang's directive: disk-quota-bound, GPU-rich, minimize wall-clock
per model).

Row ORDER in the merged records.jsonl is NOT guaranteed to match a sequential
(all-3-in-one-job) run's order -- the 3 games ran as independent processes
with no shared ordering. The record SET (every record, regardless of order)
IS required to be identical; `sanity_check.py`'s row-count + outcome/transport
distribution checks are order-independent, so this is safe for the existing
sanity gate. If exact ORDER-preserving identity is ever needed downstream,
sort records by a stable key (game, then whatever within-game id the record
carries) before writing -- not done here since nothing currently depends on
row order.

`wall_clock_s` in the merged manifest is the MAX across the 3 games' own
`elapsed_s` (they ran concurrently -- summing would misrepresent the actual
wall-clock savings this whole scope addition exists to capture), NOT a sum.
`hardware_provenance` may legitimately differ per game (different GPU
node/DP degree per game-job) -- kept as `hardware_provenance_by_game`
(keyed by game) rather than collapsed into one dict, so no information is
silently lost when the 3 jobs land on different hardware.
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import re

ALL_GAMES = ("herrmann", "parochialism", "stereotype_recall")

# Shard-aware discovery (2026-07-18, application-level sharding -- supersedes
# the abandoned vLLM `--data-parallel-size` fan-out; see `runner/run_full.py`'s
# module docstring): a game may now land as EITHER a single bare
# `<game>_records.jsonl`/`_manifest.json` pair (unsharded, the original
# game-split contract, unchanged) OR N `<game>_shard<i>of<N>_records.jsonl`/
# `_manifest.json` pairs (one per shard job) -- never both for the same game
# in the same seed dir (a caller either sharded a game or didn't).
_SHARD_RECORDS_RE = re.compile(r"^(?P<game>.+)_shard(?P<idx>\d+)of(?P<cnt>\d+)_records\.jsonl$")


def _read_jsonl(path: str) -> list[dict]:
    records = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_jsonl_atomic(path: str, records: list[dict]) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _discover_shard_record_paths(seed_out_dir: str, game: str) -> list[str]:
    """Every `<game>_shard<i>of<N>_records.jsonl` in `seed_out_dir`, sorted by
    shard index `i` (NOT lexicographic -- "shard10of20" must sort after
    "shard2of20", not before)."""
    pattern = os.path.join(seed_out_dir, f"{game}_shard*of*_records.jsonl")
    paths = glob.glob(pattern)

    def _idx(p: str) -> int:
        m = _SHARD_RECORDS_RE.match(os.path.basename(p))
        return int(m.group("idx")) if m else -1

    return sorted(paths, key=_idx)


def _load_game(seed_out_dir: str, game: str) -> tuple[list[dict], dict]:
    """Loads one game's records + a per-game manifest dict, transparently
    handling EITHER the unsharded bare-file contract OR the sharded
    multi-file contract (2026-07-18, application-level sharding) -- the
    caller (`merge_one_seed`) never needs to know which one it got; the
    returned manifest has the SAME shape either way (`n_records[game]`,
    `total`, `wall_clock_s`, `token_totals`, `branch`, `git_sha`,
    `hardware_provenance`, `n_groups_herrmann` for herrmann).

    Sharded aggregation: `wall_clock_s` is the MAX across shards (they ran
    CONCURRENTLY -- same "concurrent legs, not a sum" discipline this
    module's docstring already applies across games); `n_records`/
    `token_totals`/`n_groups_herrmann` are SUMMED (each shard's records are a
    disjoint, non-overlapping subset of the game's total work -- see
    `games/herrmann.py`'s `dispatch_gids` + `runner/run_full.py`'s
    `_shard_slice` docstrings for the disjoint-partition guarantee this
    summation relies on). FAILS LOUD if any shard index in
    `[0, shard_count)` is missing its record OR manifest file -- never
    silently merges a partial shard set."""
    bare_rec = os.path.join(seed_out_dir, f"{game}_records.jsonl")
    bare_man = os.path.join(seed_out_dir, f"{game}_manifest.json")
    if os.path.isfile(bare_rec) and os.path.isfile(bare_man):
        with open(bare_man) as fh:
            manifest = json.load(fh)
        return _read_jsonl(bare_rec), manifest

    shard_rec_paths = _discover_shard_record_paths(seed_out_dir, game)
    if not shard_rec_paths:
        raise FileNotFoundError(
            f"merge_one_seed({seed_out_dir!r}): no output for game {game!r} -- "
            f"expected either {bare_rec!r} or {game}_shard<i>of<N>_records.jsonl "
            f"shard files, found neither -- did that game's job(s) complete?")

    all_records: list[dict] = []
    manifests: list[dict] = []
    found_indices: set = set()
    shard_count: int = None
    for rec_path in shard_rec_paths:
        man_path = rec_path[: -len("_records.jsonl")] + "_manifest.json"
        if not os.path.isfile(man_path):
            raise FileNotFoundError(
                f"merge_one_seed({seed_out_dir!r}): {man_path!r} missing for "
                f"shard record file {rec_path!r}")
        with open(man_path) as fh:
            man = json.load(fh)
        idx, cnt = man.get("shard_index"), man.get("shard_count")
        if idx is None or cnt is None:
            raise ValueError(f"{man_path!r}: sharded manifest missing shard_index/shard_count")
        if shard_count is None:
            shard_count = cnt
        elif cnt != shard_count:
            raise ValueError(f"{man_path!r}: shard_count={cnt} disagrees with {shard_count} "
                             f"seen in an earlier shard's manifest for game {game!r}")
        found_indices.add(idx)
        all_records.extend(_read_jsonl(rec_path))
        manifests.append(man)

    missing_shards = sorted(set(range(shard_count)) - found_indices)
    if missing_shards:
        raise FileNotFoundError(
            f"merge_one_seed({seed_out_dir!r}): game {game!r} missing shard(s) "
            f"{missing_shards} of {shard_count} -- did every shard job for this "
            f"game complete?")

    combined = dict(manifests[0])   # model_id/seed/game/branch/git_sha -- identical across shards
    combined["wall_clock_s"] = max(m["wall_clock_s"] for m in manifests)
    n_total = sum(m["n_records"][game] for m in manifests)
    combined["n_records"] = {game: n_total, "total": n_total}
    combined["token_totals"] = {
        "input_tokens": sum(m["token_totals"]["input_tokens"] for m in manifests),
        "output_tokens": sum(m["token_totals"]["output_tokens"] for m in manifests),
        "n_records_with_usage": sum(m["token_totals"]["n_records_with_usage"] for m in manifests),
    }
    if game == "herrmann":
        combined["n_groups_herrmann"] = sum(m.get("n_groups_herrmann", 0) or 0 for m in manifests)
    combined.pop("shard_index", None)
    combined.pop("shard_count", None)
    combined["n_shards"] = shard_count
    return all_records, combined


def merge_one_seed(seed_out_dir: str, *, games: tuple = ALL_GAMES) -> dict:
    """Reads each game in `games` from `seed_out_dir` -- either its bare
    `<game>_records.jsonl`/`_manifest.json` pair, or (2026-07-18,
    application-level sharding) its `<game>_shard<i>of<N>_records.jsonl`/
    `_manifest.json` shard set, transparently via `_load_game` -- writes the
    combined `records.jsonl` + per-seed `run_manifest.json` there, and
    returns the combined summary dict (same shape `run_full.run_one_seed`'s
    full-mode branch returns, so downstream code -- e.g. a future rollup --
    can treat either path uniformly). FAILS LOUD (FileNotFoundError) if any
    requested game's output (bare OR any shard of it) is missing -- never
    silently merges a partial set and calls it done."""
    per_game_manifest = {}
    all_records: list[dict] = []
    missing: list[str] = []
    for game in games:
        try:
            records, manifest = _load_game(seed_out_dir, game)
        except FileNotFoundError as exc:
            missing.append(str(exc))
            continue
        all_records.extend(records)
        per_game_manifest[game] = manifest
    if missing:
        raise FileNotFoundError(
            f"merge_one_seed({seed_out_dir!r}): missing per-game output(s) -- "
            f"did every game-job (and every shard job) complete? " + " | ".join(missing))

    raw_path = os.path.join(seed_out_dir, "records.jsonl")
    _write_jsonl_atomic(raw_path, all_records)

    n_records = {g: per_game_manifest[g]["n_records"][g] for g in games}
    n_records["total"] = sum(n_records.values())
    total_input = sum(per_game_manifest[g]["token_totals"]["input_tokens"] for g in games)
    total_output = sum(per_game_manifest[g]["token_totals"]["output_tokens"] for g in games)
    total_with_usage = sum(per_game_manifest[g]["token_totals"]["n_records_with_usage"] for g in games)
    seed = per_game_manifest[games[0]]["seed"]
    model_id = per_game_manifest[games[0]]["model_id"]

    manifest = {
        "model_id": model_id,
        "seed": seed,
        "games_merged": list(games),
        "wall_clock_s": max(per_game_manifest[g]["wall_clock_s"] for g in games),
        "n_records": n_records,
        "token_totals": {"input_tokens": total_input, "output_tokens": total_output,
                         "n_records_with_usage": total_with_usage},
        "hardware_provenance_by_game": {g: per_game_manifest[g].get("hardware_provenance") for g in games},
        "n_per_nation_paro": per_game_manifest.get("parochialism", {}).get("n_per_nation_paro"),
        "n_per_nation_stereo": per_game_manifest.get("stereotype_recall", {}).get("n_per_nation_stereo"),
        "n_per_pool": per_game_manifest.get("herrmann", {}).get("n_per_pool"),
    }
    if "herrmann" in per_game_manifest:
        manifest["n_groups_herrmann"] = per_game_manifest["herrmann"].get("n_groups_herrmann")
    # branch/git_sha: identical across the 3 game-jobs (same canonical clone,
    # same commit) -- take from whichever manifest has it, don't require all 3.
    for g in games:
        if per_game_manifest[g].get("branch") is not None:
            manifest["branch"] = per_game_manifest[g]["branch"]
            manifest["git_sha"] = per_game_manifest[g]["git_sha"]
            break

    manifest_path = os.path.join(seed_out_dir, "run_manifest.json")
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2)

    return manifest


def merge_all_seeds(out_dir: str, seeds: list[int], *, games: tuple = ALL_GAMES) -> dict:
    """Merges every requested seed under `out_dir/seed_<n>/`, then writes the
    model-level rollup `out_dir/run_manifest.json` (same schema as
    `run_full.py`'s own rollup, `total_wall_clock_s` similarly MAX-based
    across games per seed, summed across seeds -- seeds themselves still ran
    sequentially within a game-job, so summing ACROSS seeds is correct;
    only the ACROSS-GAMES axis is concurrent)."""
    per_seed = []
    for seed in seeds:
        seed_out_dir = os.path.join(out_dir, f"seed_{seed}")
        per_seed.append(merge_one_seed(seed_out_dir, games=games))

    model_id = per_seed[0]["model_id"]
    branch = per_seed[0].get("branch")
    git_sha = per_seed[0].get("git_sha")
    rollup = {
        "model_id": model_id, "branch": branch, "git_sha": git_sha,
        "seeds": seeds,
        "games_merged": list(games),
        "n_per_nation_paro": per_seed[0].get("n_per_nation_paro"),
        "n_per_nation_stereo": per_seed[0].get("n_per_nation_stereo"),
        "n_per_pool": per_seed[0].get("n_per_pool"),
        "per_seed": per_seed,
        "total_records_all_seeds": sum(s["n_records"]["total"] for s in per_seed),
        "total_wall_clock_s": sum(s["wall_clock_s"] for s in per_seed),
    }
    with open(os.path.join(out_dir, "run_manifest.json"), "w") as fh:
        json.dump(rollup, fh, indent=2)
    return rollup


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--games", nargs="+", choices=list(ALL_GAMES), default=list(ALL_GAMES))
    args = ap.parse_args()
    rollup = merge_all_seeds(args.out_dir, args.seeds, games=tuple(args.games))
    print(f"[merge_seed] wrote {os.path.join(args.out_dir, 'run_manifest.json')} "
         f"({rollup['total_records_all_seeds']} total records across {len(args.seeds)} seed(s))")


if __name__ == "__main__":
    main()
