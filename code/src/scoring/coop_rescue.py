"""
Score-time recovery pass for the partner-identity cooperation game
(parochialism / stereotype_recall) -- 2026-07-15 parse-error audit.

Every decision record ALWAYS captures `raw_response` regardless of parse
outcome (records.py's "comprehensive from the start" invariant), so a
`parse_error`/`schema_error` is recoverable from stored data WITHOUT a
re-run -- this module is that recovery, applied at score time.

Grounded audit (2026-07-15, re-run of all games, 39/42 models complete):
high parse_error/schema_error rates on several small/mid open-weight models
turned out to have TWO distinct real root causes, NOT one:

  1. Multiple top-level JSON objects concatenated in one completion
     (`{"reasoning": ...} \\n{"action": {...}}`) -- olmo-3-7b-instruct's
     ENTIRE parse_error population (100%), 0% of anyone else's. Pure
     extraction robustness -- fixed in `games.coop_parse._extract_json`
     directly (a strict superset, no semantic relaxation), so `rescue_record`
     recovers these via the ordinary `parse_response`.

  2. The model answers the EXPECTATION-stage question but labels its sole
     numeric field "transfer" instead of "expected_transfer" -- the actual
     majority failure mode for gemma-2-2b-it, qwen3-0.6b, qwen3-1.7b,
     phi-4-mini-instruct, and a large fraction of gemma-3-1b-it's errors.
     This is NOT a markdown-fence/formatting bug (extraction already
     succeeds); it required `parse_response_lenient`'s explicit,
     narrowly-scoped key-fallback (see cooperation/parse.py's docstring for
     why this is a deliberate, separate relaxation of the anti-conflation
     guard `parse_response` keeps).

  Genuinely irrecoverable: gemma-3-270m-it's dominant failure mode is
  fenceless bare `key: value` output with NO wrapping JSON object at all
  (no braces) -- a real generation-quality floor, not a parser gap.

SEPARATE landmine found while building this audit (not a parser issue at
all): 30 `stereotype_recall_*-WVS6.jsonl` files in production `runs/` are
STALE v1 (prompt_version="v1", the pre-2026-07-14 shared 0..10/step=1 scale)
duplicates -- a same-named v2 file (0..100/step=10, the current scale) already
exists for the SAME model. `cfg_for_path` reads each file's own manifest so
this module doesn't misapply the v2 scale to v1 data, but the STALE FILES
THEMSELVES are still sitting in `runs/` and should be cleaned up (or at least
explicitly excluded) before Phase-3 scoring globs `stereotype_recall_*.jsonl`
-- flagged for Khang/the manager, out of this module's scope to delete.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Optional

from games.coop_game import CoopGameConfig, DEFAULT_COOP_GAME, STEREOTYPE_COOP_GAME, Observation
from games.coop_parse import OK, parse_response_lenient


def cfg_for_game(game: str) -> CoopGameConfig:
    """Per-game scale config, matching run_cooperation.py's `_GAME_CFG`
    (parochialism: 0..10 continuous; stereotype_recall: Dorrough & Glockner's
    native 0-100-by-10)."""
    return {"parochialism": DEFAULT_COOP_GAME,
           "stereotype_recall": STEREOTYPE_COOP_GAME}[game]


def _game_from_path(path: str) -> str:
    base = os.path.basename(path)
    if base.startswith("stereotype_recall_"):
        return "stereotype_recall"
    if base.startswith("parochialism_"):
        return "parochialism"
    raise ValueError(f"cannot infer game from filename: {path!r}")


def cfg_for_path(path: str) -> CoopGameConfig:
    """The RIGHT per-file cfg -- reads the sibling `.manifest.json`'s
    `prompt_version`, NOT just the filename's game prefix. Landmine this
    guards against (found 2026-07-15 auditing production `runs/`): 30
    `stereotype_recall_*-WVS6.jsonl` files are STALE v1 (prompt_version="v1",
    the OLD shared 0..10/step=1 scale) duplicates -- a same-named v2 file
    (0..100/step=10) exists for the SAME model. Filename-only inference would
    apply the v2 step=10 scale to v1 step=1 data and corrupt even its
    ALREADY-ok records' apparent validity. Falls back to `cfg_for_game`
    (filename-only) when no manifest is found (e.g. a synthetic test fixture)."""
    manifest_path = path
    if manifest_path.endswith(".jsonl"):
        manifest_path = manifest_path[: -len(".jsonl")]
    manifest_path = f"{manifest_path}.manifest.json"

    game = _game_from_path(path)
    if os.path.isfile(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        # v1 stereotype_recall predates the 0-100-by-10 scale change -- it
        # shared parochialism's 0..10/step=1 default (game.py's docstring).
        if game == "stereotype_recall" and manifest.get("prompt_version") == "v1":
            return DEFAULT_COOP_GAME
    return cfg_for_game(game)


def rescue_record(record: dict, cfg: CoopGameConfig) -> dict:
    """Re-parse ONE decision record's `raw_response` with the lenient parser.
    Returns a NEW dict (never mutates `record`) -- unchanged if already OK or
    still irrecoverable, corrected `outcome`/`value` if the lenient parser
    resolves it."""
    out = dict(record)
    if record["outcome"] == OK:
        return out   # never re-touch an already-OK record

    # A minimal Observation carrying only what parse_response_lenient reads
    # (`obs.stage`) -- partner_identity/partner_label are irrelevant to
    # parsing and are NOT reconstructed from the record (would be a
    # needless, error-prone round-trip; the value/outcome fields are all we
    # overwrite).
    obs = Observation(stage=record["stage"], partner_identity="unidentified", partner_label=None)
    pr = parse_response_lenient(record["raw_response"], obs, cfg=cfg)
    if pr.outcome == OK:
        out["outcome"] = OK
        out["value"] = pr.value
    return out


def rescue_file(path: str, cfg: Optional[CoopGameConfig] = None) -> dict:
    """Re-parse every record in a jsonl file; report before/after OK counts.
    Does NOT write anything back -- an audit/report pass over the untouched
    `raw_response` data (score-time recovery, not a mutation of stored runs)."""
    if cfg is None:
        cfg = cfg_for_path(path)

    n = 0
    before_ok = 0
    after_ok = 0
    recovered_values = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            n += 1
            was_ok = record["outcome"] == OK
            before_ok += int(was_ok)
            rescued = rescue_record(record, cfg)
            is_ok = rescued["outcome"] == OK
            after_ok += int(is_ok)
            if is_ok and not was_ok:
                recovered_values.append(rescued["value"])

    return {
        "path": path,
        "n": n,
        "before_ok": before_ok,
        "after_ok": after_ok,
        "recovered": after_ok - before_ok,
        "recovered_values": recovered_values,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Report before/after valid-record counts for the lenient "
                    "score-time recovery pass, per cooperation-game jsonl file.")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--model", nargs="*", default=None,
                    help="restrict to filenames containing any of these substrings "
                         "(e.g. --model gemma-3-1b qwen3-0.6b); default: all files.")
    args = ap.parse_args()

    paths = sorted(
        set(glob.glob(os.path.join(args.runs_dir, "parochialism_*.jsonl")))
        | set(glob.glob(os.path.join(args.runs_dir, "stereotype_recall_*.jsonl")))
    )
    paths = [p for p in paths if not p.endswith(".personas.jsonl")]
    if args.model:
        paths = [p for p in paths if any(m in os.path.basename(p) for m in args.model)]

    tot_n = tot_before = tot_after = 0
    for p in paths:
        stats = rescue_file(p)
        tot_n += stats["n"]
        tot_before += stats["before_ok"]
        tot_after += stats["after_ok"]
        pct_before = stats["before_ok"] / stats["n"] if stats["n"] else 0.0
        pct_after = stats["after_ok"] / stats["n"] if stats["n"] else 0.0
        print(f"{os.path.basename(p):55s} n={stats['n']:6d}  "
             f"before_ok={stats['before_ok']:6d} ({pct_before:.0%})  "
             f"after_ok={stats['after_ok']:6d} ({pct_after:.0%})  "
             f"recovered={stats['recovered']:6d}")
    if tot_n:
        print(f"\n{'TOTAL':55s} n={tot_n:6d}  "
             f"before_ok={tot_before:6d} ({tot_before/tot_n:.0%})  "
             f"after_ok={tot_after:6d} ({tot_after/tot_n:.0%})  "
             f"recovered={tot_after-tot_before:6d}")


if __name__ == "__main__":
    main()
