"""
Value-seed provenance manifest: the IVS/WVS seed -> agent link as a joinable
artifact.

One entry per `persona_id`, written alongside a run's records (`games.engine`'s
records / `HerrmannGame.plan()` / `TwoTurnGame.plan()`); every decision record
already carries `persona_id`, so the manifest joins cleanly with no extra key.

The fields:

  * `respondent_key` -- the upstream survey respondent id if the loader
    populates one, otherwise `None`.
  * `value_items` -- the raw IVS numeric codes on each item's native scale
    (`Respondent.values`), i.e. exactly what `personas.render.render_seed`
    reads to build the "you answered N" clauses, NOT a re-derived banded/
    verbal form.
  * `block2_sha256` -- binds the manifest entry (and, via `seed_digest`, every
    decision/herrmann record's `seed_block2_sha256`) to the EXACT rendered
    persona text this run used, independent of the manifest file itself.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Optional


def seed_digest(block2: str) -> str:
    """sha256 hex digest of the rendered persona seed text -- stamped onto
    every decision/herrmann record as `seed_block2_sha256` so a decision binds
    to the EXACT rendered persona, not just the `persona_id` label."""
    return hashlib.sha256(block2.encode("utf-8")).hexdigest()


def build_seed_entry(
    persona_id: str,
    respondent: Optional[Any],     # personas.respondent.Respondent, or None if unreachable
    *,
    block2: str,
    seed_item_set: str,            # e.g. "full" | "primary" | a named variant
    granularity: str,
    include_label: bool,
) -> dict:
    """One manifest row. `respondent=None` (a game that can't reach the raw
    Respondent at build time -- see `TwoTurnGame`'s optional
    `respondents_by_pid`) degrades every Respondent-sourced field to `None`/
    `{}` rather than raising; the row still carries `persona_id` + `block2`
    (+its hash), so it still joins and still proves what prompt was used."""
    values = dict(getattr(respondent, "values", None) or {})
    return {
        "persona_id": persona_id,
        "self_nation": getattr(respondent, "society", None),
        "wave": getattr(respondent, "wave", None),
        "respondent_key": getattr(respondent, "respondent_id", None),
        "seed_item_set": seed_item_set,
        "granularity": granularity,
        "include_label": include_label,
        "value_items": values,          # raw IVS codes, keyed by codebook construct
        "demographics": {
            "age": getattr(respondent, "age", None),
            "sex": getattr(respondent, "sex", None),
            "education": getattr(respondent, "education", None),
            "town_size": getattr(respondent, "town_size", None),
        },
        "block2": block2,
        "block2_sha256": seed_digest(block2),
    }


def write_seed_manifest(entries: list[dict], path: str) -> None:
    """One JSON object per line, insertion order preserved (not sorted)."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for e in entries:
            fh.write(json.dumps(e, default=str, ensure_ascii=False) + "\n")


def read_seed_manifest(path: str) -> list[dict]:
    """Round-trip counterpart to `write_seed_manifest`."""
    entries = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries
