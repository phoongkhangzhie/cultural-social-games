"""Convert simulated repeated-PGG runs into Herrmann's dyad-row schema, so the
**identical** audited human-side functions in `herrmann_audit.py` score both sides.

The environment emits one tidy record per (condition, city, group, agent, period):

    {"condition": "P"|"N", "city": str, "group": str, "agent": str, "period": int,
     "contribution": int,                     # this agent this period (0..endowment)
     "deduct": {target_agent: points, ...},   # P only; points this agent assigned
     "received_total": int}                   # anonymous total deducted from this agent

`to_dyad_rows` expands these into Herrmann dyad rows (one punisher->target row per
other group member) with columns matching `herrmann_audit.load()`:
    p, city, mgroupid, groupid, subjectid, period,
    senderscontribution, otherscontribution, punishment, recpun, civic, ruleoflaw

Conventions (faithful to methodology/herrmann-metrics-reference.md / herrmann_audit.add_derived):
* `p` is "P-experiment" / "N-experiment".
* For the N condition there is no punishment: `punishment` is NaN (so antisocial/
  free-riding means and the Tobit ignore N rows; `pool_contribution(df,"N")` still
  works via the deduped subject-period contributions).
* `mgroupid` defaults to the partner group (each fixed group is its own matching
  group) — the conservative choice for cluster-robust SEs on simulated data.
* `civic`/`ruleoflaw` are society-level constants merged by city; pass `predictors`
  for hermetic use, else they are read from the Herrmann deposit.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd

_COND = {"P": "P-experiment", "N": "N-experiment"}


def _nan_if_none(v) -> float:
    """None (a refused/unparseable contribution -- data-validity fix 2026-07-13) -> NaN,
    never a fabricated 0.0. Pandas mean/sum skip NaN by default, matching the existing
    punishment-refusal NaN precedent."""
    return float(v) if v is not None else float("nan")


def human_predictors() -> dict[str, tuple[float, float]]:
    """{city: (civic, ruleoflaw)} from the Herrmann deposit (society-level constants)."""
    from scoring.herrmann_audit import load
    df = load()
    civ = df.groupby("city")["civic"].first()
    rol = df.groupby("city")["ruleoflaw"].first()
    return {c: (float(civ[c]), float(rol[c])) for c in civ.index}


def to_dyad_rows(records: Iterable[Mapping],
                 predictors: Optional[Mapping[str, tuple[float, float]]] = None
                 ) -> pd.DataFrame:
    """Expand tidy per-agent-period records into Herrmann dyad rows."""
    records = list(records)
    if predictors is None:
        predictors = human_predictors()

    # index contributions by (condition, city, group, period, agent) to fill the
    # target's contribution on each dyad row.
    contrib: dict[tuple, int] = {}
    for r in records:
        key = (r["condition"], r["city"], r["group"], r["period"], r["agent"])
        contrib[key] = r["contribution"]

    rows = []
    for r in records:
        cond, city, group, period, agent = (
            r["condition"], r["city"], r["group"], r["period"], r["agent"])
        if city not in predictors:
            raise KeyError(f"no civic/ruleoflaw predictor for city {city!r}")
        civic, rol = predictors[city]
        # the other members of this fixed group this period
        others = [a for (c, ci, g, p, a) in contrib
                  if c == cond and ci == city and g == group and p == period and a != agent]
        deduct = r.get("deduct") or {}
        # A refused/malformed PUNISHMENT decision must NOT read as punishment=0 — that
        # coerces a refusal into a dovish action (invariant: refusals are a finding). The
        # env records the deduct-stage outcome; anything non-OK -> NaN (dropped by the
        # Tobit/AP means), distinct from a valid "punish nobody" (OK + empty deduct -> 0).
        # `deduct_outcome` absent (older runs) -> fall back to the prior 0-default behaviour.
        dout = r.get("deduct_outcome")
        punish_refused = cond == "P" and dout is not None and dout != "ok"
        for tgt in sorted(others):
            if cond != "P" or punish_refused:
                punishment = np.nan
            else:
                punishment = float(deduct.get(tgt, 0))
            rows.append({
                "p": _COND[cond],
                "city": city,
                "groupid": f"{city}|{group}|{cond}",
                "mgroupid": f"{city}|{group}|{cond}",   # group == matching group for sim
                "subjectid": f"{city}|{group}|{cond}|{agent}",
                "period": int(period),
                # A refused/unparseable CONTRIBUTION must not read as 0 either (same
                # invariant as punishment above) -- `contribution` is None on any non-OK
                # outcome (data-validity fix 2026-07-13); NaN here, not a fabricated float.
                "senderscontribution": _nan_if_none(r["contribution"]),
                "otherscontribution": _nan_if_none(contrib[(cond, city, group, period, tgt)]),
                "punishment": punishment,
                "recpun": float(r.get("received_total", 0)),
                "civic": civic,
                "ruleoflaw": rol,
            })
    df = pd.DataFrame(rows)
    # match herrmann_audit dtype expectations
    for col in ("p", "city", "sessionid", "mgroupid", "groupid", "subjectid"):
        if col not in df.columns:
            df[col] = "sim"          # herrmann_audit groups on sessionid in avcother2
        df[col] = df[col].astype(str)
    return df
