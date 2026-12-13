#!/usr/bin/env python3
"""Per-model Dorrough interaction facet (r_int, w) + inverted-stereotype sign
diagnostic (r_dyad) extraction -- the additive-continuous S_ste re-anchor's f_int
inputs (`dorrough_score.score_ste`). One streaming pass over stereotype_recall
records per model, building:

  - the model's 5(sender, excl. Israel)x6(receiver, incl. Israel) expectation
    cell-mean matrix (same footprint discipline as `dorrough_extract.py`), double-
    centered and correlated against the FIXED frozen human anchor
    (`dorrough_score.DC_HUMAN_FULL`) via `dorrough_score.interaction_r` -> `r_int`.
  - `w`: fraction of B persona-bootstrap resamples of the model's OWN per-sender
    persona pool (complete-6-receiver personas only) whose double-centered
    correlation against the SAME fixed human anchor clears `R_CRIT_INTERACTION` --
    REUSES `ceilings_dorrough._bootstrap_w` directly (no forked estimator), just
    against a FIXED reference rather than a second human split: the model has no
    natural held-out half to correlate against, so `DC_HUMAN_FULL` plays that
    role, exactly as `r_int` itself compares model vs the fixed human anchor
    (not model split A vs split B).
  - `r_dyad`: the sender-major/receiver-major TRANSPOSED dyad-accuracy correlation
    (reality = model transfer s->r; stereotype = r's expectation about receiving
    from s) -- the SAME construction `coop_observables.extract_stereotype_arm`
    uses for its `f_wrong` facet (see that module's docstring). Feeds ONLY the
    report-only `dorrough_score.inverted_stereotype_sign_diagnostic` -- NEVER
    `score_ste`.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _SRC)

from scoring.scores.dorrough_score import double_center, interaction_r, DC_HUMAN_FULL  # noqa: E402
from scoring.human.ceilings_dorrough import _bootstrap_w  # noqa: E402  -- deliberate reuse,
from scoring.paths import SWEEP_DIR, METRICS_DIR, metric  # noqa: E402
# see module docstring: this IS the persona-bootstrap-vs-fixed-anchor construction
# _bootstrap_w already implements for the CEIL_combined_hardened derivation.

_FIVE_SENDERS = ("Germany", "India", "Japan", "Mexico", "United States")
_SIX_RECEIVERS = ("Germany", "India", "Israel", "Japan", "Mexico", "United States")

_DC_HUMAN_FULL_ARR = np.array(DC_HUMAN_FULL, dtype=float)


def _load_stereotype_records(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    out = []
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("game") == "stereotype_recall":
                out.append(r)
    return out


def build_per_persona_expectation_vecs(records: list[dict]) -> dict[str, tuple]:
    """dict[sender] -> (ids_array, vecs_array (n,6)) -- complete-6-receiver per-persona
    EXPECTATION vectors, same discipline as `ceilings_dorrough.
    compute_ceiling_combined_continuous`'s `sender_vecs` construction, but built from
    MODEL records (self_nation/partner_nation/persona_id) instead of the human .xls."""
    by_persona: dict = defaultdict(lambda: {"sender": None, "vec": defaultdict(list)})
    for r in records:
        if r.get("outcome") != "ok" or r.get("value") is None or r.get("stage") != "expectation":
            continue
        sender, receiver, pid = r.get("self_nation"), r.get("partner_nation"), r.get("persona_id")
        if sender not in _FIVE_SENDERS or receiver not in _SIX_RECEIVERS or pid is None:
            continue
        by_persona[pid]["sender"] = sender
        by_persona[pid]["vec"][receiver].append(r["value"])

    sender_vecs = {}
    for s in _FIVE_SENDERS:
        ids, vecs = [], []
        for pid, d in by_persona.items():
            if d["sender"] != s:
                continue
            if all(rc in d["vec"] and d["vec"][rc] for rc in _SIX_RECEIVERS):
                ids.append(pid)
                vecs.append([float(np.mean(d["vec"][rc])) for rc in _SIX_RECEIVERS])
        sender_vecs[s] = (np.array(ids, dtype=object), np.array(vecs, dtype=float).reshape(len(ids), 6))
    return sender_vecs


def model_cell_matrix(sender_vecs: dict) -> np.ndarray:
    """5x6 mean-of-complete-persona-means matrix -- built from the SAME complete-6
    per-persona vectors the w-bootstrap draws from (not re-streamed), so r_int's
    input population matches w's input population exactly."""
    M = np.full((len(_FIVE_SENDERS), len(_SIX_RECEIVERS)), np.nan)
    for i, s in enumerate(_FIVE_SENDERS):
        _, vecs = sender_vecs[s]
        if len(vecs) > 0:
            M[i, :] = vecs.mean(axis=0)
    return M


def dyad_accuracy_r(records: list[dict]) -> float:
    """Sender-major reality (model transfer s->r) vs receiver-major stereotype (r's
    expectation about receiving from s) dyad correlation -- report-only input to
    `inverted_stereotype_sign_diagnostic`, mirroring
    `coop_observables.extract_stereotype_arm`'s f_wrong dyad construction
    (transposed alignment)."""
    exp_by_self_partner: dict = defaultdict(lambda: defaultdict(list))
    beh_by_self_partner: dict = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r.get("outcome") != "ok" or r.get("value") is None:
            continue
        sender, receiver = r.get("self_nation"), r.get("partner_nation")
        if r.get("stage") == "expectation":
            exp_by_self_partner[sender][receiver].append(r["value"])
        elif r.get("stage") == "behavior":
            beh_by_self_partner[sender][receiver].append(r["value"])

    nations = sorted(set(exp_by_self_partner) | set(beh_by_self_partner))
    dyad_real, dyad_ster = [], []
    for s in nations:
        for rr in nations:
            real = beh_by_self_partner.get(s, {}).get(rr)
            ster = exp_by_self_partner.get(rr, {}).get(s)
            if real and ster:
                dyad_real.append(float(np.mean(real)))
                dyad_ster.append(float(np.mean(ster)))
    if len(dyad_real) < 3 or len(set(dyad_real)) < 2 or len(set(dyad_ster)) < 2:
        return float("nan")
    r, _p = stats.pearsonr(dyad_real, dyad_ster)
    return float(r)


def compute_interaction_for_model(records_path: str, B: int = 1000, seed: int = 0) -> dict:
    recs = _load_stereotype_records(records_path)
    sender_vecs = build_per_persona_expectation_vecs(recs)
    n_complete = sum(len(sender_vecs[s][0]) for s in _FIVE_SENDERS)
    r_dyad = dyad_accuracy_r(recs)

    M_model = model_cell_matrix(sender_vecs)
    if not np.isfinite(M_model).all():
        return {"r_int": float("nan"), "w": float("nan"), "r_dyad": r_dyad,
               "n_complete_personas": n_complete}

    dc_model = double_center(M_model).flatten()
    r_int = interaction_r(dc_model, _DC_HUMAN_FULL_ARR)

    all_ids = [pid for s in _FIVE_SENDERS for pid in sender_vecs[s][0]]
    rng = np.random.default_rng(seed)
    w_raw = _bootstrap_w(all_ids, _DC_HUMAN_FULL_ARR, sender_vecs, _FIVE_SENDERS, B, rng)
    w = 0.0 if not math.isfinite(w_raw) else w_raw

    return {"r_int": r_int, "w": w, "r_dyad": r_dyad, "n_complete_personas": n_complete}


def main() -> None:
    import argparse
    import csv
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default=str(SWEEP_DIR))
    ap.add_argument("--out", default=metric("dorrough-interaction.csv"))
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    models = sorted(d for d in os.listdir(args.runs_dir)
                    if os.path.isdir(os.path.join(args.runs_dir, d)))
    rows = []
    for model in models:
        rp = os.path.join(args.runs_dir, model, "seed_0", "records.jsonl.gz")
        if not os.path.exists(rp):
            continue
        res = compute_interaction_for_model(rp, B=args.B, seed=args.seed)
        print(f"{model:30s} r_int={res['r_int']:+.4f}  w={res['w']:.4f}  "
              f"r_dyad={res['r_dyad']:+.4f}  n_complete={res['n_complete_personas']}", flush=True)
        rows.append({"model": model, **res})

    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["model", "r_int", "w", "r_dyad", "n_complete_personas"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
