"""
Post-hoc re-parse recovery tool (2026-07-17, corrected-3-game-sweep
parse-failure scan + parser hardening).

Re-derives decisions from stored `raw_c`/`raw_d` (Herrmann) or
`raw_response` (parochialism/stereotype_recall) using the HARDENED live
parser (`llm.parse.parse_response` / `games.coop_parse.parse_response`),
WITHOUT mutating any stored run file -- an audit/report pass only, exactly
like `scoring.coop_rescue`'s existing score-time recovery, which this module
reuses for the two single-shot coop games rather than reimplementing it
(charter §6).

Every decision record ALWAYS captures its raw text regardless of parse
outcome (`games/records.py`'s "comprehensive from the start" invariant), so a
`parse_error`/`schema_error` row is recoverable from stored data without a
re-run -- IF the game has no downstream state that already consumed the
missing decision. That "IF" is exactly where Herrmann differs from the two
single-shot games, and is the reason this tool exists (rather than just
running `scoring.coop_rescue` three times):

  CLEANLY-RECOVERABLE
    parochialism / stereotype_recall: ALWAYS -- each decision is a one-shot,
    independent call (no other agent or later period observes it), so
    re-parsing `raw_response` with the hardened parser fully repairs the
    record set; nothing needs a re-run.

    Herrmann: ALSO qualifies once the STILL-FAILING rate (after the hardened
    parser) is at/near zero -- i.e. no group had an unrecovered contribute/
    deduct call feed a fallback value forward.

  TRAJECTORY-CORRUPTED (Herrmann only)
    Herrmann is a repeated, multi-period game: `games/herrmann.py`'s `plan()`
    feeds each period's `contribution_vector`/income feedback FORWARD to
    every LATER period in the SAME group (`_extract_c`'s continuation value,
    `last_contrib`/`last_income` in the plan() generator). A parse failure at
    period k means the OTHER group members at period k+1..n_rounds already
    saw a *fallback* (0-continuation) contribution/income screen that never
    happened for real -- this is true REGARDLESS of whether the hardened
    parser can later recover period k's OWN `contribution` value for
    scoring: recovering that one record's value does not undo what every
    other group member's turn already rendered off the 0-continuation
    fallback (2026-07-17 correction -- the prior version of this module only
    flagged a group when the hardened re-parse ALSO still failed, which
    UNDERCOUNTED contamination: any runtime parse failure -- recovered or
    not -- already poisoned the trajectory the moment it happened). So: ANY
    group with at least one RUNTIME parse failure (contribute or deduct
    stage; a genuine transport error is excluded, see `_COMPLETED_TRANSPORT`
    above) is flagged CONTAMINATED and needs a re-run with the fixed live
    parser -- `corrupted_groups`/`still_fail` are kept as a separate,
    narrower diagnostic (still-unrecoverable-after-hardened-reparse), not the
    basis for `needs_rerun` any more.

COMBINED-FORMAT DISCOVERY (2026-07-17, post-D-070 correction): the CURRENT
`runner.run` sweep entrypoint (the disk-full-incident write-then-
rename fix) writes ONE `records.jsonl`/`records.jsonl.gz` per seed dir with
every game's rows merged (a `"game"` key on each row), not the separate
`{game}_checkpoint.jsonl` files this module's discovery was originally built
against. Verified live against the real `csb_sweep_out`: most models --
including osim-4b-mid, the flagship case D-069's parser fix itself was built
from -- have ONLY this combined layout, so the prior discovery silently
found ZERO rows for them (green-and-empty). `discover_combined_files` +
`build_recovery_table`'s seed-dir dedup now cover this; see
`test_reparse_recovery.py::TestBuildRecoveryTableCombinedFormat` and the
corrected recovery table run in DEVLOG.md.

Usage:
    python -m runner.reparse --runs-dir /path/to/csb_sweep_out
    python -m runner.reparse --runs-dir . --model osim-4b-mid qwen3.5-2b
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Iterable, Optional

from games.coop_parse import OK as COOP_OK
from scoring.coop_rescue import cfg_for_game, cfg_for_path, rescue_file, rescue_record
from llm.game import DEFAULT_GAME, GameConfig, MemberView, Observation
from llm.parse import OK as HERRMANN_OK
from llm.parse import parse_response as herrmann_parse_response

# The current `runner.run` sweep entrypoint (2026-07-17 disk-full-
# incident fix) writes ONE combined artifact per seed dir with every game's
# records merged (a `"game"` key on each row) instead of the older separate
# `{game}_checkpoint.jsonl` files -- see reparse_recovery's module docstring
# update below for why this matters.
_COMBINED_FILENAMES = ("records.jsonl.gz", "records.jsonl")


def _iter_json_lines(path: str) -> Iterable[dict]:
    """Yield each non-blank line of `path` as a parsed dict -- transparent
    gzip support (`.gz` suffix), otherwise plain text."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

# A record counts as an original PARSE FAILURE only when the transport
# actually completed (`stop`/`length`) -- a dead-transport retry-exhausted
# call is a different failure class entirely (games/engine.py's
# transport-vs-refusal distinction, see games/tests/test_hardening.py) and is
# excluded here; this tool is about SHAPE recovery, not transport recovery.
_COMPLETED_TRANSPORT = ("stop", "length")


def _is_numeric(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


@dataclass
class GameRecovery:
    model: str
    game: str
    n: int = 0
    fail: int = 0                       # original (pre-repair) failure count
    still_fail: int = 0                 # still failing after the hardened parser
    corrupted_groups: int = 0           # herrmann only -- still-fail-after-reparse (narrower diagnostic)
    contaminated_groups: int = 0        # herrmann only -- ANY runtime fail (0-continuation contamination)
    total_groups: int = 0               # herrmann only

    @property
    def fail_rate(self) -> float:
        return self.fail / self.n if self.n else 0.0

    @property
    def recovered_post_hoc(self) -> int:
        return self.fail - self.still_fail

    @property
    def recovered_post_hoc_rate(self) -> float:
        return self.recovered_post_hoc / self.fail if self.fail else 0.0

    @property
    def still_fail_rate(self) -> float:
        return self.still_fail / self.n if self.n else 0.0

    @property
    def needs_rerun(self) -> bool:
        """Herrmann: any CONTAMINATED group (>=1 runtime parse failure, contribute
        or deduct stage) means a re-run, full stop -- recovering one record's own
        value via the hardened parser never undoes the 0-continuation fallback
        every groupmate's later turn already rendered off of. Whether the
        hardened parser can also recover that record's own value
        (`corrupted_groups`/`still_fail`) is a separate, narrower diagnostic --
        it does NOT gate `needs_rerun`. The other two games (single-shot, no
        downstream trajectory) never need one."""
        if self.game != "herrmann":
            return False
        return self.contaminated_groups > 0


# --------------------------------------------------------------------------- #
# Herrmann -- multi-turn, trajectory-corruption-aware recovery
# --------------------------------------------------------------------------- #
def _herrmann_contribute_obs() -> Observation:
    return Observation(stage="contribute", round_number=0, total_rounds=None,
                       my_id="", my_contribution=None, others=[])


def _herrmann_deduct_obs(n_others: int) -> Observation:
    others = [MemberView(f"Player {chr(ord('A') + i)}", 0) for i in range(n_others)]
    return Observation(stage="deduct", round_number=0, total_rounds=None,
                       my_id="Player Z", my_contribution=None, others=others)


class _HerrmannAccumulator:
    """Incremental re-parse + trajectory-corruption classification, one row
    at a time -- factored out of `_reparse_herrmann_rows` so a SINGLE
    decompression pass over a combined `records.jsonl(.gz)` sweep artifact
    can feed this (and the coop accumulators) simultaneously, instead of
    re-reading the file once per game. A multi-GB combined file re-read 3x
    (once per game, the original streaming-but-not-single-pass design) was
    the bottleneck in a real run against `csb_sweep_out` (6.3GB total across
    combined files) -- this cuts it to one pass per file, at the cost of
    holding 3 small accumulators (not full row lists) in memory at once."""

    def __init__(self, cfg: GameConfig = DEFAULT_GAME):
        self.cfg = cfg
        self.rec = GameRecovery(model="unknown", game="herrmann")
        self._corrupted: set[str] = set()
        self._contaminated: set[str] = set()
        self._groups: set[str] = set()

    def add(self, row: dict) -> None:
        self.rec.n += 1
        if self.rec.n == 1 and row.get("model"):
            # The record's own `model` field is the ground truth (herrmann_
            # record's required kwarg) -- more robust than guessing from
            # the path, which varies between the cluster's `<model>/seed_N/`
            # layout and the local `herrmann_<model>.jsonl` flat layout.
            self.rec.model = row["model"]
        gid = row.get("group", "")
        self._groups.add(gid)

        # --- contribute stage ---
        was_fail_c = (row.get("transport_status_c") in _COMPLETED_TRANSPORT
                      and not _is_numeric(row.get("contribution")))
        if was_fail_c:
            self.rec.fail += 1
            self._contaminated.add(gid)  # runtime fail alone contaminates the trajectory
            pr = herrmann_parse_response(row["raw_c"], _herrmann_contribute_obs(), self.cfg)
            if pr.outcome != HERRMANN_OK:
                self.rec.still_fail += 1
                self._corrupted.add(gid)

        # --- deduct stage (P condition only; raw_d is None in N) ---
        if row.get("raw_d") is not None:
            was_fail_d = (row.get("transport_status_d") in _COMPLETED_TRANSPORT
                          and row.get("deduct") is None)
            if was_fail_d:
                self.rec.fail += 1
                self._contaminated.add(gid)  # runtime fail alone contaminates the trajectory
                # `others` count doesn't matter for a fully-generic re-parse
                # pass here (label resolution only affects WHICH deduct
                # amounts are kept, not whether the shape parses at all) --
                # 3 others matches Herrmann's fixed 4-person groups.
                pr = herrmann_parse_response(row["raw_d"], _herrmann_deduct_obs(3), self.cfg)
                if pr.outcome != HERRMANN_OK:
                    self.rec.still_fail += 1
                    self._corrupted.add(gid)

    def finalize(self) -> GameRecovery:
        self.rec.total_groups = len(self._groups)
        self.rec.corrupted_groups = len(self._corrupted)
        self.rec.contaminated_groups = len(self._contaminated)
        return self.rec


def _reparse_herrmann_rows(rows: Iterable[dict], cfg: GameConfig = DEFAULT_GAME) -> GameRecovery:
    """Core re-parse + trajectory-corruption classification over an in-memory
    stream of Herrmann row dicts -- factored out of `reparse_herrmann_file` so
    the SAME classification logic runs whether the rows come from a
    standalone `herrmann_checkpoint.jsonl` or a pre-filtered slice of the
    combined `records.jsonl(.gz)` sweep artifact (see `reparse_herrmann_file`
    and `build_recovery_table`). Does NOT write anything back."""
    acc = _HerrmannAccumulator(cfg)
    for row in rows:
        acc.add(row)
    return acc.finalize()


def reparse_herrmann_file(path: str, cfg: GameConfig = DEFAULT_GAME) -> GameRecovery:
    """Re-parse every Herrmann record's `raw_c` (and `raw_d`, P condition) with
    the hardened parser; classify per-group trajectory corruption. Does NOT
    write anything back. `path` may be a standalone `herrmann_checkpoint.jsonl`
    (all rows implicitly Herrmann, no `game` key) OR gzip-compressed."""
    return _reparse_herrmann_rows(_iter_json_lines(path), cfg)


# --------------------------------------------------------------------------- #
# Parochialism / stereotype_recall -- single-shot, always cleanly recoverable
# --------------------------------------------------------------------------- #
def reparse_coop_file(path: str, game: str) -> GameRecovery:
    """Thin wrapper over `scoring.coop_rescue.rescue_file` (reused, not
    duplicated) -- single-shot games have no downstream trajectory to
    corrupt, so `needs_rerun` is always False regardless of fail rate."""
    model = _model_from_coop_filename(path, game)
    stats = rescue_file(path, cfg=cfg_for_path(path))
    rec = GameRecovery(model=model, game=game)
    rec.n = stats["n"]
    rec.fail = stats["n"] - stats["before_ok"]
    rec.still_fail = stats["n"] - stats["after_ok"]
    return rec


class _CoopAccumulator:
    """Incremental counterpart to `reparse_coop_rows` -- one record at a
    time, so a single decompression pass over a combined `records.jsonl(.gz)`
    file can feed this alongside `_HerrmannAccumulator` (see its docstring)."""

    def __init__(self, game: str, model: str):
        self.game = game
        self.cfg = cfg_for_game(game)
        self.rec = GameRecovery(model=model, game=game)

    def add(self, record: dict) -> None:
        self.rec.n += 1
        was_ok = record["outcome"] == COOP_OK
        rescued = rescue_record(record, self.cfg)
        is_ok = rescued["outcome"] == COOP_OK
        if not was_ok:
            self.rec.fail += 1
            if not is_ok:
                self.rec.still_fail += 1

    def finalize(self) -> GameRecovery:
        return self.rec


def reparse_coop_rows(rows: Iterable[dict], game: str, model: str) -> GameRecovery:
    """Same recovery classification as `reparse_coop_file`, over an in-memory
    stream of ALREADY-filtered rows for one game (used for rows pulled out of
    the combined `records.jsonl(.gz)` sweep artifact, which has no per-file
    `.manifest.json` sibling for `cfg_for_path` to read -- falls back to the
    filename-only `cfg_for_game`, i.e. the current v2 scale; the combined
    format postdates the v1/v2 stereotype_recall scale migration this
    sweep's own `records.jsonl` rows are all v2). Reuses `rescue_record`
    (the same per-record primitive `rescue_file` calls), not a reimplementation."""
    acc = _CoopAccumulator(game, model)
    for record in rows:
        acc.add(record)
    return acc.finalize()


def _model_from_coop_filename(path: str, game: str) -> str:
    """Two real layouts in the wild (2026-07-17 correction): the flat
    production `runs/` layout encodes the model IN the filename
    (`{game}_<model>.jsonl`); the per-model/seed_N sweep layout this task's
    real checkpoints live in (`csb_sweep_out/<model>/seed_N/{game}_checkpoint.jsonl`,
    mirroring herrmann's own `herrmann_checkpoint.jsonl`) does NOT -- every
    model's checkpoint is literally named `{game}_checkpoint.jsonl`, so the
    model must be read off the PATH (the grandparent directory) instead."""
    base = os.path.basename(path)
    prefix = f"{game}_"
    if base.startswith(prefix):
        stem = base[len(prefix):].rsplit(".jsonl", 1)[0]
        if stem != "checkpoint":
            return stem
    # nested layout: .../<model>/seed_N/{game}_checkpoint.jsonl
    seed_dir = os.path.dirname(path)
    model_dir = os.path.dirname(seed_dir)
    return os.path.basename(model_dir)


# --------------------------------------------------------------------------- #
# Discovery + reporting
# --------------------------------------------------------------------------- #
def discover_herrmann_files(runs_dir: str, models: Optional[list[str]] = None) -> list[str]:
    paths = sorted(glob.glob(os.path.join(runs_dir, "*", "*", "herrmann_checkpoint.jsonl")))
    paths += sorted(glob.glob(os.path.join(runs_dir, "herrmann_*.jsonl")))
    if models:
        paths = [p for p in paths if any(m in p for m in models)]
    return paths


def discover_coop_files(runs_dir: str, game: str, models: Optional[list[str]] = None) -> list[str]:
    """Both real layouts (see `_model_from_coop_filename`): flat production
    `{game}_<model>.jsonl`, AND the nested per-model/seed_N sweep layout
    (`<model>/seed_N/{game}_checkpoint.jsonl`) -- mirroring
    `discover_herrmann_files`'s own two-glob pattern. Missing the nested glob
    (2026-07-17 correction) silently discovered ZERO parochialism/
    stereotype_recall files against the real `csb_sweep_out` checkpoints,
    which use only the nested layout -- a green-and-empty result, exactly
    the failure mode the charter's "surface, never silently drop" guards
    against."""
    paths = sorted(glob.glob(os.path.join(runs_dir, f"{game}_*.jsonl")))
    paths += sorted(glob.glob(os.path.join(runs_dir, "*", "*", f"{game}_checkpoint.jsonl")))
    paths = [p for p in paths if not p.endswith(".personas.jsonl")
             and not p.endswith(".manifest.json")]
    if models:
        # match against the FULL path, not just the basename -- the nested
        # layout's model name lives in a parent directory, not the filename.
        paths = [p for p in paths if any(m in p for m in models)]
    return paths


def discover_combined_files(runs_dir: str, models: Optional[list[str]] = None) -> list[str]:
    """The CURRENT `runner.run` sweep entrypoint (2026-07-17
    disk-full-incident fix, write-then-rename) writes ONE combined artifact
    per seed dir -- `<model>/seed_N/records.jsonl` or its gzip-compressed
    form `records.jsonl.gz` -- with every game's rows merged (a `"game"` key
    on each row) instead of separate `{game}_checkpoint.jsonl` files. Against
    the REAL current `csb_sweep_out`, most models (including osim-4b-mid --
    the flagship case D-069's parser fix was built against) have ONLY this
    layout; the older per-game discovery globs silently found ZERO rows for
    them -- a green-and-empty result, exactly what the charter's "surface,
    never silently drop" guards against. This is that fix's discovery half."""
    paths = sorted(glob.glob(os.path.join(runs_dir, "*", "*", "records.jsonl.gz")))
    paths += sorted(glob.glob(os.path.join(runs_dir, "*", "*", "records.jsonl")))
    if models:
        paths = [p for p in paths if any(m in p for m in models)]
    return paths


def build_recovery_table(runs_dir: str, models: Optional[list[str]] = None) -> list[GameRecovery]:
    combined_paths = discover_combined_files(runs_dir, models)
    # A seed dir can carry BOTH the old per-game `{game}_checkpoint.jsonl`
    # files (written incrementally during the run) AND the new combined
    # `records.jsonl(.gz)` (the finalized write-then-rename artifact) --
    # same underlying records (verified against the real csb_sweep_out:
    # byte-identical row counts for qwen3.5-4b's herrmann_checkpoint.jsonl
    # vs. its records.jsonl herrmann slice). Prefer the combined file and
    # skip the per-game files in any seed dir it covers, to avoid silently
    # double-counting that model's failure stats.
    covered_seed_dirs = {os.path.dirname(p) for p in combined_paths}

    out: list[GameRecovery] = []
    for path in discover_herrmann_files(runs_dir, models):
        if os.path.dirname(path) in covered_seed_dirs:
            continue
        out.append(reparse_herrmann_file(path))
    for game in ("parochialism", "stereotype_recall"):
        for path in discover_coop_files(runs_dir, game, models):
            if os.path.dirname(path) in covered_seed_dirs:
                continue
            out.append(reparse_coop_file(path, game))

    for path in combined_paths:
        # Single decompression pass, dispatched row-by-row into per-game
        # accumulators (never a full row list): a real run against
        # `csb_sweep_out` (6.3GB across combined files) either OOM-killed
        # (materializing `rows_by_game` lists) or took an excessive amount of
        # wall-clock re-reading the same multi-GB file 3x (once per game).
        # One pass, O(1) memory beyond the 3 small running accumulators,
        # fixes both. The model name comes from the seed dir's grandparent
        # directory (the nested layout's ground truth -- mirrors
        # `_model_from_coop_filename`), not a row peek.
        model_from_dir = os.path.basename(os.path.dirname(os.path.dirname(path)))
        herrmann_acc = _HerrmannAccumulator()
        coop_accs = {g: _CoopAccumulator(g, model_from_dir)
                    for g in ("parochialism", "stereotype_recall")}

        for row in _iter_json_lines(path):
            g = row.get("game")
            if g == "herrmann":
                herrmann_acc.add(row)
            elif g in coop_accs:
                coop_accs[g].add(row)

        herrmann_rec = herrmann_acc.finalize()
        if herrmann_rec.n > 0:
            out.append(herrmann_rec)
        for acc in coop_accs.values():
            rec = acc.finalize()
            if rec.n > 0:
                out.append(rec)
    return out


def print_recovery_table(rows: list[GameRecovery]) -> None:
    header = (f"{'model':30s} {'game':18s} {'n':>7s} {'fail_rate':>10s} "
              f"{'recovered':>10s} {'still_fail':>11s} {'contam_grp':>11s} "
              f"{'needs_rerun':>12s}")
    print(header)
    print("-" * len(header))
    for r in sorted(rows, key=lambda r: (r.game, -r.fail_rate)):
        # `contam_grp` (contaminated_groups/total_groups) is what drives
        # `needs_rerun` for herrmann -- ANY runtime parse failure, not just
        # the narrower still-unrecoverable-after-hardened-reparse count
        # (`corrupted_groups`, kept as a diagnostic but not shown here to
        # avoid the two easily-conflated group counts side by side).
        groups_str = f"{r.contaminated_groups}/{r.total_groups}" if r.game == "herrmann" else "-"
        print(f"{r.model:30s} {r.game:18s} {r.n:7d} {r.fail_rate:10.1%} "
              f"{r.recovered_post_hoc_rate:10.1%} {r.still_fail_rate:11.1%} "
              f"{groups_str:>11s} {str(r.needs_rerun):>12s}")


# --------------------------------------------------------------------------- #
# WRITE-BACK -- offline, in-place recovery over an already-banked combined
# records.jsonl(.gz) sweep artifact (2026-07-18, no-re-run schema_error
# reparse task). Rewrites `outcome`/decision fields IN PLACE for previously-
# failed rows ONLY -- an already-OK row is re-emitted byte-identical (never
# re-touched, mirroring `rescue_record`'s own invariant); row COUNT and row
# ORDER are always preserved. A `.orig.gz` backup of the file's current
# on-disk bytes is written before any rewrite, unless one already exists
# (idempotent: re-running this tool a second time must never overwrite the
# TRUE original with an already-rewritten copy).
# --------------------------------------------------------------------------- #
def _rewrite_herrmann_row(row: dict, cfg: GameConfig = DEFAULT_GAME) -> dict:
    """Re-parse `raw_c` (contribute stage) and, if present, `raw_d` (deduct
    stage) with the hardened live parser; return a NEW dict with corrected
    `outcome`/`contribution` and/or `deduct_outcome`/`deduct` fields if now
    recoverable. Never touches a row whose stage already succeeded. NOTE:
    this recovers the RECORD's own value -- it does NOT undo the separate
    Herrmann trajectory-contamination concern (`GameRecovery.needs_rerun`,
    see the module docstring): any group with >=1 runtime parse failure at
    generation time still needs a re-run regardless of whether this pass can
    also recover that one record's own value."""
    out = dict(row)
    was_fail_c = (row.get("transport_status_c") in _COMPLETED_TRANSPORT
                  and not _is_numeric(row.get("contribution")))
    if was_fail_c:
        pr = herrmann_parse_response(row["raw_c"], _herrmann_contribute_obs(), cfg)
        if pr.outcome == HERRMANN_OK:
            out["outcome"] = HERRMANN_OK
            out["contribution"] = pr.action["contribute"]

    if row.get("raw_d") is not None:
        was_fail_d = (row.get("transport_status_d") in _COMPLETED_TRANSPORT
                      and row.get("deduct") is None)
        if was_fail_d:
            # 3 others matches Herrmann's fixed 4-person groups (mirrors
            # `_HerrmannAccumulator.add`'s own re-parse call).
            pr = herrmann_parse_response(row["raw_d"], _herrmann_deduct_obs(3), cfg)
            if pr.outcome == HERRMANN_OK:
                out["deduct_outcome"] = HERRMANN_OK
                out["deduct"] = pr.action["deduct"]
    return out


def _rewrite_coop_row(row: dict) -> dict:
    """Re-parse a parochialism/stereotype_recall row's `raw_response` with
    the lenient score-time recovery parser -- a thin dispatch onto
    `scoring.coop_rescue.rescue_record` (reused, not reimplemented)."""
    return rescue_record(row, cfg_for_game(row["game"]))


def _rewrite_row(row: dict, herrmann_cfg: GameConfig = DEFAULT_GAME) -> dict:
    game = row.get("game")
    if game == "herrmann":
        return _rewrite_herrmann_row(row, herrmann_cfg)
    if game in ("parochialism", "stereotype_recall"):
        return _rewrite_coop_row(row)
    return row   # unrecognised game key -- left byte-identical, never dropped


def rewrite_combined_file(path: str, *, backup_suffix: str = ".orig.gz",
                           dry_run: bool = False) -> dict:
    """In-place, idempotent re-parse + rewrite of one combined
    `records.jsonl(.gz)` sweep file. Returns stats (never raises on an
    individual row -- a row whose `game` key isn't recognised is passed
    through unchanged and counted in `unknown_game`, never silently
    dropped). `dry_run=True` computes stats without touching disk at all
    (used by the CLI's default preview + by tests)."""
    rows = list(_iter_json_lines(path))
    n = len(rows)
    before_ok = sum(1 for r in rows if r.get("outcome") == COOP_OK or r.get("outcome") == HERRMANN_OK)
    unknown_game = 0
    new_rows = []
    recovered = 0
    for row in rows:
        game = row.get("game")
        if game not in ("herrmann", "parochialism", "stereotype_recall"):
            unknown_game += 1
            new_rows.append(row)
            continue
        was_ok = (row.get("outcome") == HERRMANN_OK if game == "herrmann"
                  else row.get("outcome") == COOP_OK)
        new_row = _rewrite_row(row)
        is_ok = (new_row.get("outcome") == HERRMANN_OK if game == "herrmann"
                 else new_row.get("outcome") == COOP_OK)
        if is_ok and not was_ok:
            recovered += 1
        new_rows.append(new_row)

    stats = {
        "path": path, "n": n, "before_ok": before_ok,
        "after_ok": before_ok + recovered, "recovered": recovered,
        "unknown_game": unknown_game,
    }
    if dry_run:
        return stats

    # Byte-identical copy of whatever's currently on disk (gz stays gz,
    # plain stays plain) -- NOT re-run through gzip.open, which would
    # double-compress an already-.gz source into a confusing nested gzip
    # stream. `backup_suffix` is just a name marker ("this is the original"),
    # not a promise the backup itself is gzip-encoded independent of the
    # source's own encoding.
    backup_path = path + backup_suffix
    if not os.path.exists(backup_path):
        shutil.copy2(path, backup_path)

    # Atomic write: build the new content in a temp file next to `path`,
    # then os.replace onto it -- never leaves a half-written file in place
    # of a good one if the process dies mid-write.
    tmp_path = path + ".tmp-rewrite"
    opener = gzip.open if path.endswith(".gz") else open
    with opener(tmp_path, "wt") as f:
        for row in new_rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp_path, path)
    return stats


def _rewrite_one_file_worker(args: tuple) -> dict:
    """Top-level, picklable worker for `ProcessPoolExecutor` -- a bound
    method/closure can't be pickled across process boundaries."""
    path, backup_suffix, dry_run = args
    return rewrite_combined_file(path, backup_suffix=backup_suffix, dry_run=dry_run)


def rewrite_files_multithreaded(paths: list[str], *, backup_suffix: str = ".orig.gz",
                                 dry_run: bool = False,
                                 max_workers: Optional[int] = None) -> list[dict]:
    """Rewrite several combined sweep files IN PARALLEL -- one OS process per
    file (CPU-bound re-parsing over a multi-GB file benefits from real
    parallelism across cores; a thread pool would not, given the GIL and the
    pure-Python parse work). `max_workers=None` lets the pool default to
    `os.cpu_count()`. Each file is fully independent (its own model/seed_dir),
    so ordering across files doesn't matter -- results are returned in
    completion order, not input order."""
    if not paths:
        return []
    stats: list[dict] = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_rewrite_one_file_worker, (p, backup_suffix, dry_run)): p
                   for p in paths}
        for fut in as_completed(futures):
            stats.append(fut.result())
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default=".")
    ap.add_argument("--model", nargs="*", default=None,
                    help="restrict to filenames/dirnames containing any of these substrings")
    ap.add_argument("--write", action="store_true",
                    help="rewrite previously-failed records IN PLACE (default: report only, "
                         "no disk writes). A .orig.gz backup is written first.")
    ap.add_argument("--backup-suffix", default=".orig.gz")
    ap.add_argument("--workers", type=int, default=None,
                    help="process-pool size for --write (default: os.cpu_count())")
    args = ap.parse_args()

    if args.write:
        paths = discover_combined_files(args.runs_dir, args.model)
        if not paths:
            print("no combined records.jsonl(.gz) files matched -- nothing to write.")
            return
        results = rewrite_files_multithreaded(paths, backup_suffix=args.backup_suffix,
                                              max_workers=args.workers)
        for r in sorted(results, key=lambda r: r["path"]):
            pct_before = r["before_ok"] / r["n"] if r["n"] else 0.0
            pct_after = r["after_ok"] / r["n"] if r["n"] else 0.0
            flag = f"  UNKNOWN_GAME={r['unknown_game']}" if r["unknown_game"] else ""
            print(f"{r['path']:80s} n={r['n']:7d}  before_ok={pct_before:.1%}  "
                 f"after_ok={pct_after:.1%}  recovered={r['recovered']:6d}{flag}")
        return

    rows = build_recovery_table(args.runs_dir, args.model)
    print_recovery_table(rows)


if __name__ == "__main__":
    main()
