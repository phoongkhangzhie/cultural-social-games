"""
Freeze the fixed persona list for the rich-persona headline re-run
(persona-redesign task, 2026-07-20 -- see
methodology/persona-redesign/persona-formula-final.md and
persona-implementation-spec.md).

Composes:
  * `personas.codebook` rosters (POOL_SOURCES / PAROCHIALISM_SOURCES /
    DORROUGH6_SOURCES) + `runner.design`'s canonical per-unit N tables
    (HERRMANN_N_PER_POOL_REAL, romano_full_n(), dorrough_full_n()) -- the SAME
    counts the current sweep uses, per the task's instruction to "reuse the
    existing per-nation/pool counts".
  * `personas.render.render_seed` -- the rich, deterministic persona text.
    persona also carries its (z0, z1) axis scores.
  * `personas.render.render_seed` -- the rich, deterministic persona text.

Overlap-with-thin-sweep recovery
---------------------------------
The thin sweep's `*_seed_manifest.jsonl` files do NOT carry a `respondent_key`
(the loader never threaded a real IVS row id through -- see
`games.seed_manifest`'s own docstring: "recording None here ... is the
point"). So we cannot join on an id. Instead we FINGERPRINT each manifest
entry on its (demographics, old-13-item value_items) -- a combination that is
a de-facto-unique identifier within a (nation, wave) cell of a few thousand
respondents, since IVS answers are real, stable, per-respondent facts, not
randomly regenerable. A freshly-loaded respondent whose OLD-formula fingerprint
matches a thin-sweep entry's fingerprint is, with very high confidence, the
SAME real person the thin sweep drew -- we then read off their FULL rich
formula from the fresh load (which has the new demographics + IW items the
thin sweep never recorded).

If a manifest is missing/unreadable for a unit, this recovery degrades to
"fresh deterministic sampling" for that unit and SAYS SO in the summary (never
silently faked overlap) -- per the task's explicit instruction.
"""
from __future__ import annotations

import glob
import json
import os
import random
from dataclasses import dataclass, asdict
from typing import Optional

from personas.codebook import (
    POOL_SOURCES, PAROCHIALISM_SOURCES, DORROUGH6_SOURCES,
    simulated_pools, parochialism_nations, dorrough6_nations, IW_UNIVERSAL_CORE,
    ITEMS, IW_ITEMS,
)
from personas.load_ivs import load_respondents, load_nation_respondents
from personas.respondent import Respondent
from personas.render import render_seed
from personas.sampling import student_like, national

from runner.design import HERRMANN_N_PER_POOL_REAL, romano_full_n, dorrough_full_n

# code/src/runner/freeze_personas.py -> repo root is 3 levels up (mirrors
# probe/run_single_shot.py's own `_REPO_ROOT` pattern).
_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _resolve_repo_relative(path: str) -> str:
    """CWD-relative-footgun fix (2026-07-20, Mason's flag): `--sweep-dir`'s
    default (`"results/sweep-seed0-CLEAN"`) and any relative value a caller
    passes is resolved against the REPO ROOT, never the process's current
    working directory -- running this script from a subdirectory (or from a
    worktree whose cwd differs from `code/`) used to silently glob an empty/
    wrong directory (`_find_thin_sweep_manifests`'s glob simply finds
    nothing), giving 0% thin-sweep overlap with NO error at all. An absolute
    path is returned unchanged (an explicit absolute path is always honored
    verbatim, never redirected)."""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(_REPO_ROOT, path))

# The old (pre-redesign) 13-item value battery + 4 demographics recorded in the
# thin sweep's seed manifests -- the fingerprint fields. NOT the new IW/richer
# fields (the manifest predates them).
_OLD_VALUE_KEYS = (
    "generalized_trust", "trust_family", "trust_neighborhood", "trust_known",
    "trust_strangers", "trust_other_religion", "trust_other_nationality",
    "conf_police", "conf_courts", "just_taxes", "just_benefits", "just_fare", "just_bribe",
)
_OLD_DEMO_KEYS = ("age", "sex", "education", "town_size")

# Eligibility threshold for the rich formula. Operator-locked (2026-07-20):
# COMPLETE-CASE -- a respondent must carry ALL 12 of the IW_UNIVERSAL_CORE
# indicators (the 11 IW_ITEMS + generalized_trust/A165). Symmetric with the
# renderer: render.py emits 12 value clauses, so eligibility now requires all
# 12 to be present -- no persona is drawn that would render a value block
# missing one of its own rendered items (tightened 2026-07-20 from 11, which
# had excluded generalized_trust from the completeness check). Age+education
# (needed by the Herrmann student_like stratum) are always required in addition.
#
MIN_IW_ITEMS_PRESENT = 12


def _fingerprint(demographics: dict, value_items: dict) -> tuple:
    demo = tuple(demographics.get(k) for k in _OLD_DEMO_KEYS)
    vals = tuple(sorted((k, v) for k, v in value_items.items() if k in _OLD_VALUE_KEYS))
    return (demo, vals)


def _respondent_fingerprint(r: Respondent) -> tuple:
    demo = {"age": r.age, "sex": r.sex, "education": r.education, "town_size": r.town_size}
    return _fingerprint(demo, r.values)


def load_thin_sweep_fingerprints(manifest_paths: list[str]) -> set[tuple]:
    """Union of fingerprints across every manifest file given (there may be
    several: one per model/seed in `results/sweep-seed0-CLEAN/*`) -- ANY thin
    sweep having drawn a respondent counts as overlap, since the frozen list
    is a single fixed roster shared by every future run, not per-model."""
    fps: set[tuple] = set()
    for path in manifest_paths:
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                fps.add(_fingerprint(row.get("demographics", {}), row.get("value_items", {})))
    return fps


def eligible_for_rich_formula(r: Respondent, *, predicate) -> bool:
    """Complete-case eligibility: satisfies the game's own stratum predicate
    (student_like for Herrmann, national for Romano/Dorrough) AND carries at
    least MIN_IW_ITEMS_PRESENT (all 12) of the IW_UNIVERSAL_CORE indicators --
    the 11 IW_ITEMS PLUS generalized_trust/A165 (see module docstring for the
    threshold's provenance and pool-loss cost -- an operator-locked choice,
    not a spec-mandated number).

    Reads every universal-core key from the single `r.values` dict, which holds
    ITEMS and IW_ITEMS together, so generalized_trust is counted correctly -- the
    unreachable."""
    if not predicate(r):
        return False
    n_present = sum(1 for k in IW_UNIVERSAL_CORE if r.values.get(k) is not None)
    return n_present >= MIN_IW_ITEMS_PRESENT


@dataclass
class FreezeReport:
    unit: str
    n_target: int
    n_eligible: int
    n_from_thin_overlap: int
    n_fresh_new: int
    n_oversampled: int
    fell_back_to_fresh: bool     # True if no thin-sweep fingerprints were available at all


def freeze_unit(unit: str, pool: list[Respondent], target_n: int,
                thin_fingerprints: set[tuple], rng: random.Random, *, predicate
                ) -> tuple[list[tuple[Respondent, bool]], FreezeReport]:
    """Draw `target_n` respondents for one nation/pool `unit`, preferring
    thin-sweep overlap first, then fresh eligible respondents, then
    oversampling with replacement (mirrors `sampling.sample_personas`'s
    small-cell discipline). Returns [(Respondent, was_in_thin_sweep), ...].
    """
    eligible = [r for r in pool if eligible_for_rich_formula(r, predicate=predicate)]
    fell_back = len(thin_fingerprints) == 0

    overlap = [r for r in eligible if _respondent_fingerprint(r) in thin_fingerprints]
    fresh_only = [r for r in eligible if _respondent_fingerprint(r) not in thin_fingerprints]
    rng.shuffle(overlap)
    rng.shuffle(fresh_only)

    drawn: list[tuple[Respondent, bool]] = []
    for r in overlap:
        if len(drawn) >= target_n:
            break
        drawn.append((r, True))
    for r in fresh_only:
        if len(drawn) >= target_n:
            break
        drawn.append((r, False))

    n_oversampled = 0
    if len(drawn) < target_n:
        # Small-cell fallback (same discipline as sampling.sample_personas's
        # oversample=True path): draw with replacement from the full eligible
        # set to reach target_n. Deterministic given `rng`.
        shortfall = target_n - len(drawn)
        if eligible:
            for _ in range(shortfall):
                r = rng.choice(eligible)
                drawn.append((r, _respondent_fingerprint(r) in thin_fingerprints))
            n_oversampled = shortfall

    report = FreezeReport(
        unit=unit, n_target=target_n, n_eligible=len(eligible),
        n_from_thin_overlap=sum(1 for _, ov in drawn if ov),
        n_fresh_new=sum(1 for _, ov in drawn[:len(drawn) - n_oversampled] if not ov),
        n_oversampled=n_oversampled, fell_back_to_fresh=fell_back,
    )
    return drawn, report


@dataclass
class FrozenPersona:
    persona_id: str
    game: str
    nation: str
    wave: Optional[str]
    respondent_id: Optional[str]
    was_in_thin_sweep: bool
    demographics: dict
    marital_status: Optional[str]
    employment: Optional[str]
    religious_denomination: Optional[str]
    value_items: dict
    iw_value_items: dict
    persona_text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _find_thin_sweep_manifests(game_key: str, sweep_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(sweep_dir, "*", "seed_0", f"{game_key}_seed_manifest.jsonl")))


def build_frozen_list_for_game(
    game: str, *, wvs_path: str, evs_path: str, seed: int = 0,
    sweep_dir: str = "results/sweep-seed0-CLEAN",
    include_label: bool = True,
) -> tuple[list[FrozenPersona], list[FreezeReport]]:
    """`game` in {"herrmann", "parochialism", "stereotype_recall"}. Returns
    (frozen_personas, per_unit_reports)."""
    rng = random.Random(seed)

    if game == "herrmann":
        units = simulated_pools()
        n_by_unit = HERRMANN_N_PER_POOL_REAL
        sources = {u: POOL_SOURCES[u] for u in units}
        resp_by_unit = load_respondents(wvs_path, evs_path, pools=units)
        predicate = student_like

        def student_like_35(r):
            return r.age is not None and r.education is not None and r.age <= 35 and r.education == "higher"

        manifest_key = "herrmann"
    elif game == "parochialism":
        units = parochialism_nations()
        n_by_unit = romano_full_n(nations=units)
        sources = {u: PAROCHIALISM_SOURCES[u] for u in units}
        resp_by_unit = load_nation_respondents(wvs_path, evs_path, sources)
        predicate = national
        manifest_key = "parochialism"
    elif game == "stereotype_recall":
        units = dorrough6_nations()
        n_by_unit = dorrough_full_n(self_nations=units)
        sources = {u: DORROUGH6_SOURCES[u] for u in units}
        resp_by_unit = load_nation_respondents(wvs_path, evs_path, sources)
        predicate = national
        manifest_key = "stereotype_recall"
    else:
        raise ValueError(f"unknown game {game!r}")

    manifests = _find_thin_sweep_manifests(manifest_key, sweep_dir)
    thin_fps = load_thin_sweep_fingerprints(manifests)

    all_drawn: dict[str, list[tuple[Respondent, bool]]] = {}
    reports: list[FreezeReport] = []
    for unit in units:
        target_n = n_by_unit[unit]
        pool = resp_by_unit.get(unit, [])
        drawn, report = freeze_unit(unit, pool, target_n, thin_fps, rng, predicate=predicate)
        if report.n_eligible < target_n and game == "herrmann":
            # Herrmann small-cell relaxation (Boston/Bonn), mirroring
            # llm.run_single_shot.build_personas's age<=35 fallback -- tried
            # BEFORE the oversample-with-replacement path.
            drawn, report = freeze_unit(unit, pool, target_n, thin_fps, rng,
                                       predicate=student_like_35)
        all_drawn[unit] = drawn
        reports.append(report)

    frozen: list[FrozenPersona] = []
    for unit in units:
        for i, (r, was_overlap) in enumerate(all_drawn[unit]):
            pid = f"{manifest_key}_{unit.replace(' ', '_').replace(chr(39), '')}_{i}"
            text = render_seed(r, granularity="verbatim", include_label=include_label, label=None)
            frozen.append(FrozenPersona(
                persona_id=pid, game=game, nation=unit, wave=r.wave,
                respondent_id=r.respondent_id, was_in_thin_sweep=was_overlap,
                demographics={"age": r.age, "sex": r.sex, "education": r.education,
                             "town_size": r.town_size},
                marital_status=r.marital_status, employment=r.employment,
                religious_denomination=r.religious_denomination,
                value_items={k: v for k, v in r.values.items() if k in ITEMS},
                iw_value_items={k: v for k, v in r.values.items() if k in IW_ITEMS},
                persona_text=text,
            ))
    return frozen, reports


def write_frozen_personas(frozen: list[FrozenPersona], path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for p in frozen:
            fh.write(json.dumps(p.to_dict(), default=str, ensure_ascii=False) + "\n")


def build_and_write_all(*, wvs_path: str, evs_path: str, seed: int = 0,
                        sweep_dir: str = "results/sweep-seed0-CLEAN",
                        out_path: str = "data/personas-frozen.jsonl") -> dict:
    """Build + freeze all three games' persona lists into ONE `out_path` JSONL
    (the reproducible headline artifact) and return the per-game summaries.
    This is the single entry point `if __name__ == "__main__"` below drives --
    reproduce the frozen list with `python -m runner.freeze`.

    `sweep_dir` is resolved REPO-ROOT-relative (`_resolve_repo_relative`) if
    not already absolute -- the single choke point every caller (CLI or
    direct import) passes through, so running this from any CWD can no
    longer silently glob an empty directory and report 0% thin-sweep overlap
    with no error (2026-07-20 CWD-relative-footgun fix)."""
    sweep_dir = _resolve_repo_relative(sweep_dir)
    all_frozen: list[FrozenPersona] = []
    summaries: dict = {}
    for game in ("herrmann", "parochialism", "stereotype_recall"):
        frozen, reports = build_frozen_list_for_game(
            game, wvs_path=wvs_path, evs_path=evs_path, seed=seed, sweep_dir=sweep_dir)
        all_frozen.extend(frozen)
        summaries[game] = summarize_reports(reports)
    write_frozen_personas(all_frozen, out_path)
    return summaries


def summarize_reports(reports: list[FreezeReport]) -> dict:
    total_n = sum(r.n_target for r in reports)
    total_overlap = sum(r.n_from_thin_overlap for r in reports)
    fell_back = [r.unit for r in reports if r.fell_back_to_fresh]
    oversampled = [r.unit for r in reports if r.n_oversampled > 0]
    return {
        "n_units": len(reports),
        "total_n": total_n,
        "total_overlap": total_overlap,
        "pct_overlap": round(100 * total_overlap / total_n, 1) if total_n else 0.0,
        "units_fell_back_to_fresh_sampling": fell_back,
        "units_oversampled": oversampled,
    }


if __name__ == "__main__":
    import argparse
    import os as _os

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wvs", default=_os.path.expanduser(
        "~/research_vault/datasets/ivs/Trends_VS_1981_2022_Stata_v4_1.dta"))
    ap.add_argument("--evs", default=_os.path.expanduser(
        "~/research_vault/datasets/ivs/ZA7503_v3-0-0.dta"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep-dir", default="results/sweep-seed0-CLEAN")
    ap.add_argument("--out", default="data/personas-frozen.jsonl")
    args = ap.parse_args()

    summaries = build_and_write_all(wvs_path=args.wvs, evs_path=args.evs, seed=args.seed,
                                    sweep_dir=args.sweep_dir, out_path=args.out)
    print(json.dumps(summaries, indent=2))
