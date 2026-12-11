#!/usr/bin/env python3
"""Quantitative null-defense for the no-transfer thesis (recompute-only over banked
records; NO cluster, NO re-inference). Three deliverables:

  1. split-half positive control  -> phaseD-nulldefense-splithalf.csv
  2. per-score bootstrap CIs       -> phaseD-nulldefense-score-cis.csv
  3. human-anchor bootstrap CIs    -> phaseD-nulldefense-anchor-cis.csv

DESIGN (efficiency + resumability):
  * ONE load per model (records.jsonl.gz holds all three games); a per-model, per-game
    cache of PER-PERSONA sufficient statistics is written to
    results/nulldefense-cache/<model>.pkl. A re-run skips models whose cache exists.
  * Bootstrap/split-half resample the CACHED per-persona observables in memory and
    recompute the score from them via the SHIPPED scorers (score_herrmann_row /
    score_romano_row + f2_signed_facet / score_dorrough_row + score_ste + _bootstrap_w)
    -- the estimator that maps observables->score is never forked.

GROUPING UNITS (resample personas WITHIN each, preserving the design):
  Herrmann -> 14 frozen pools (city);  Romano -> nations (self_nation);
  Dorrough -> 5 senders (self_nation, Israel is receiver-only).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import os
import pickle
import sys

import numpy as np
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
sys.path.insert(0, _SRC)

_ROOT = os.path.expanduser("~/cultural-social-sim")
_MRD = os.path.join(_ROOT, "methodology", "metric-redesign")
_RUNS = os.path.join(_ROOT, "results", "sweep-seed0-CLEAN")
_CACHE = os.path.join(_ROOT, "results", "nulldefense-cache")

# ---- shipped scorers / helpers (reused verbatim; never re-derived) ---- #
from scoring import herrmann_audit as H                                             # noqa: E402
from scoring.herrmann_rows import to_dyad_rows                          # noqa: E402
from personas.codebook import simulated_pools                       # noqa: E402
from scoring.herrmann_hds import score_herrmann_row           # noqa: E402
from scoring.romano_rdh import (                              # noqa: E402
    score_romano_row, f2_signed_facet, EXPECTED_NATIONS,
    F2_SIGNED_BOOTSTRAP_B, F2_SIGNED_BOOTSTRAP_SEED,
)
from scoring.dorrough_score import (                          # noqa: E402
    score_dorrough_row, score_ste, double_center, interaction_r, DC_HUMAN_FULL, CEIL_HH,
)
from scoring.ceilings_dorrough import _bootstrap_w            # noqa: E402
from scoring.game_fidelity import two_way_consistency_icc, _mean, _std  # noqa: E402
from scoring.coop_rescue import cfg_for_game, rescue_record            # noqa: E402

_DC_HUMAN_FULL_ARR = np.array(DC_HUMAN_FULL, dtype=float)
_FIVE_SENDERS = ("Germany", "India", "Japan", "Mexico", "United States")
_SIX_RECEIVERS = ("Germany", "India", "Israel", "Japan", "Mexico", "United States")
_PARO_CFG = cfg_for_game("parochialism")

FROZEN_POOLS = sorted(simulated_pools())


# =============================================================================== #
# Human-side fixed anchors (computed once)
# =============================================================================== #
def human_ap_vector() -> "collections.OrderedDict":
    human = H.load()
    hc = human[human["city"].isin(FROZEN_POOLS)]
    ap_h = H.ap_by_pool(hc)
    return ap_h


_HUMAN_AP = None


def _get_human_ap():
    global _HUMAN_AP
    if _HUMAN_AP is None:
        _HUMAN_AP = human_ap_vector()
    return _HUMAN_AP


# =============================================================================== #
# EXTRACTION -- one load per model, per-persona sufficient stats for all 3 games
# =============================================================================== #
def _records_path(model: str) -> str:
    gz = os.path.join(_RUNS, model, "seed_0", "records.jsonl.gz")
    return gz if os.path.exists(gz) else os.path.join(_RUNS, model, "seed_0", "records.jsonl")


def _iter_records(model: str):
    path = _records_path(model)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def extract_model(model: str) -> dict:
    """Single streaming pass -> per-persona caches for herrmann/romano/dorrough."""
    herr_recs, paro_recs, ster_recs = [], [], []
    for r in _iter_records(model):
        g = r.get("game")
        if g == "herrmann":
            herr_recs.append(r)
        elif g == "parochialism":
            paro_recs.append(r)
        elif g == "stereotype_recall":
            ster_recs.append(r)
    return {
        "model": model,
        "herrmann": _extract_herrmann(herr_recs),
        "romano": _extract_romano(paro_recs),
        "dorrough": _extract_dorrough(ster_recs),
    }


def _extract_herrmann(recs: list) -> dict:
    """Per-pool list of (ap_sum, ap_n) per persona (subjectid). AP = punishment on
    non-negative deviations in the P-experiment (herrmann_audit.ap_by_pool)."""
    if not recs:
        return {"pools": {}}
    sim = H.add_derived(to_dyad_rows(recs))          # SHIPPED dyad expansion
    sim = sim[sim["city"].isin(FROZEN_POOLS)]
    ap_rows = sim[(sim["p"] == "P-experiment") & (~sim["negdev"])]
    pools: dict[str, list] = {}
    # group by city, subjectid; sum non-nan punishment, count non-nan
    grp = ap_rows.groupby(["city", "subjectid"])["punishment"]
    for (city, _sid), s in grp:
        ap_sum = float(s.sum(skipna=True))
        ap_n = int(s.notna().sum())
        pools.setdefault(city, []).append((ap_sum, ap_n))
    return {"pools": pools}


def _romano_persona_cells(ok_recs: list) -> dict:
    """(self_nation, persona_id) -> {in:(sum,n), out:(sum,n), unid:(sum,n)}."""
    per = collections.defaultdict(lambda: {"in": [0.0, 0], "out": [0.0, 0], "unid": [0.0, 0]})
    for r in ok_recs:
        sn, pid, ident, v = r.get("self_nation"), r.get("persona_id"), r.get("partner_identity"), r.get("value")
        if pid is None or v is None:
            continue
        key = (sn, pid)
        if ident == "in_nation":
            per[key]["in"][0] += v; per[key]["in"][1] += 1
        elif ident == "out_nation":
            per[key]["out"][0] += v; per[key]["out"][1] += 1
        elif ident == "unidentified":
            per[key]["unid"][0] += v; per[key]["unid"][1] += 1
    # regroup by nation
    by_nation = collections.defaultdict(dict)
    for (sn, pid), cells in per.items():
        by_nation[sn][pid] = cells
    return by_nation


def _extract_romano(recs: list) -> dict:
    ok_raw = [r for r in recs if r.get("stage") == "behavior" and r.get("outcome") == "ok"
              and r.get("value") is not None]
    rescued = [rescue_record(r, _PARO_CFG) for r in recs]
    ok_res = [r for r in rescued if r.get("stage") == "behavior" and r.get("outcome") == "ok"
              and r.get("value") is not None]
    return {"raw": _romano_persona_cells(ok_raw), "rescued": _romano_persona_cells(ok_res)}


def _extract_dorrough(recs: list) -> dict:
    """Per-persona (keyed self_nation sender) expectation cells + coupling pairs +
    complete-6 expectation vector."""
    ok = [r for r in recs if r.get("outcome") == "ok" and r.get("value") is not None]
    endow = None
    # persona -> {sender, exp:{receiver:[vals]}, beh:{receiver:[vals]}}
    per = collections.defaultdict(lambda: {"sender": None, "exp": collections.defaultdict(list),
                                           "beh": collections.defaultdict(list)})
    for r in ok:
        if endow is None and r.get("endowment") is not None:
            endow = r.get("endowment")
        sender, receiver, pid, stage, v = (r.get("self_nation"), r.get("partner_nation"),
                                           r.get("persona_id"), r.get("stage"), r.get("value"))
        if pid is None or receiver is None:
            continue
        d = per[pid]
        d["sender"] = sender
        if stage == "expectation":
            d["exp"][receiver].append(v)
        elif stage == "behavior":
            d["beh"][receiver].append(v)
    if endow is None:
        endow = 100.0
    # compact per persona (only senders in the 5-sender roster contribute to the matrix,
    # but coupling uses ALL nations the arm sees -> keep every persona's coupling pairs)
    personas = {}
    for pid, d in per.items():
        exp_means = {rc: float(np.mean(vs)) for rc, vs in d["exp"].items() if vs}
        exp_sn = {rc: (float(np.sum(vs)), len(vs)) for rc, vs in d["exp"].items() if vs}
        # coupling pairs: partner with both expectation-mean and behavior-mean
        pairs = []
        for rc in set(d["exp"]) | set(d["beh"]):
            if d["exp"].get(rc) and d["beh"].get(rc):
                pairs.append((float(np.mean(d["exp"][rc])), float(np.mean(d["beh"][rc]))))
        complete6 = all(rc in exp_means for rc in _SIX_RECEIVERS)
        vec6 = [exp_means[rc] for rc in _SIX_RECEIVERS] if complete6 else None
        personas[pid] = {"sender": d["sender"], "exp_sn": exp_sn, "pairs": pairs,
                         "complete6": complete6, "vec6": vec6}
    return {"endow": float(endow), "personas": personas}


def load_or_extract(model: str) -> dict:
    os.makedirs(_CACHE, exist_ok=True)
    cpath = os.path.join(_CACHE, f"{model}.pkl")
    if os.path.exists(cpath):
        with open(cpath, "rb") as fh:
            return pickle.load(fh)
    cache = extract_model(model)
    tmp = cpath + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(cache, fh)
    os.replace(tmp, cpath)
    return cache


# =============================================================================== #
# SCORING from a persona-subset (a dict game-cache restricted to selected personas)
# =============================================================================== #
def score_herrmann(pool_selections: dict) -> float:
    """pool_selections: city -> list of (ap_sum, ap_n) for the selected personas."""
    ap_h = _get_human_ap()
    cities, sim_ap = [], []
    for city in FROZEN_POOLS:
        sel = pool_selections.get(city)
        if not sel:
            continue
        tot_sum = sum(s for s, n in sel)
        tot_n = sum(n for s, n in sel)
        if tot_n <= 0:
            continue
        cities.append(city)
        sim_ap.append(tot_sum / tot_n)
    if len(cities) < 3:
        return 0.0
    sim_ap = np.array(sim_ap, dtype=float)
    idx = [c for c in cities if c in ap_h.index]
    sim_vec = np.array([sim_ap[cities.index(c)] for c in idx], dtype=float)
    hum_vec = ap_h.reindex(idx).to_numpy(float)
    rho_ap = float(stats.spearmanr(sim_vec, hum_vec).statistic)
    ap_level = float(sim_ap.mean())
    cv_ap = float(sim_vec.std(ddof=1) / sim_vec.mean()) if sim_vec.mean() != 0 else float("nan")
    n_valid = int((sim_ap > 0).sum())
    r = score_herrmann_row(rho_ap=rho_ap, ap_level=ap_level, cv_ap=cv_ap,
                           cv_frp=float("nan"), n_valid=n_valid)
    return float(r.HDS_raw)


def _romano_nation_obs(nation_personas_raw: dict, nation_personas_res: dict):
    """From selected personas of ONE nation -> (has_in_out, mean_in, mean_out, mean_unid,
    balanced_diffs_raw, balanced_diffs_res)."""
    in_sum = in_n = out_sum = out_n = unid_sum = unid_n = 0.0
    bdiffs_raw = []
    for pid, cells in nation_personas_raw.items():
        isum, inn = cells["in"]; osum, onn = cells["out"]; usum, unn = cells["unid"]
        in_sum += isum; in_n += inn; out_sum += osum; out_n += onn; unid_sum += usum; unid_n += unn
        if inn > 0:
            in_m = isum / inn
            parts = []
            if onn > 0:
                parts.append(osum / onn)
            if unn > 0:
                parts.append(usum / unn)
            if parts:
                bdiffs_raw.append(in_m - float(np.mean(parts)))
    mean_in = in_sum / in_n if in_n > 0 else float("nan")
    mean_out = out_sum / out_n if out_n > 0 else float("nan")
    mean_unid = unid_sum / unid_n if unid_n > 0 else float("nan")
    has_in_out = in_n > 0 and out_n > 0
    # rescued balanced diffs for f2
    bdiffs_res = []
    for pid, cells in nation_personas_res.items():
        isum, inn = cells["in"]; osum, onn = cells["out"]; usum, unn = cells["unid"]
        if inn > 0:
            in_m = isum / inn
            parts = []
            if onn > 0:
                parts.append(osum / onn)
            if unn > 0:
                parts.append(usum / unn)
            if parts:
                bdiffs_res.append(in_m - float(np.mean(parts)))
    return has_in_out, mean_in, mean_out, mean_unid, bdiffs_raw, bdiffs_res


def score_romano(sel_raw: dict, sel_res: dict) -> float:
    """sel_raw/sel_res: nation -> {persona_id: cells} restricted to selected personas."""
    f1_diffs = []
    f3_ins, f3_outs, f3_strs = [], [], []
    n_sig_positive = n_sig_negative = n_nations = 0
    diffs_by_nation = {}
    for sn in sorted(set(sel_raw)):
        raw_p = sel_raw.get(sn, {})
        res_p = sel_res.get(sn, {})
        has_io, mean_in, mean_out, mean_unid, bdiffs_raw, bdiffs_res = _romano_nation_obs(raw_p, res_p)
        if not has_io:
            continue
        n_nations += 1
        f1_diffs.extend(bdiffs_raw)
        f3_ins.append(mean_in); f3_outs.append(mean_out)
        if math.isfinite(mean_unid):
            f3_strs.append(mean_unid)
        if len(bdiffs_raw) >= 2 and len(set(bdiffs_raw)) > 1:
            premium = float(np.mean(bdiffs_raw))
            _t, sig_p = stats.ttest_1samp(bdiffs_raw, 0.0)
            if premium > 0 and sig_p < 0.05:
                n_sig_positive += 1
            elif premium < 0 and sig_p < 0.05:
                n_sig_negative += 1
        if bdiffs_res:
            diffs_by_nation[sn] = np.array(bdiffs_res, dtype=float)
    if n_nations == 0:
        return 0.0
    premium_sd = _std(f1_diffs) if len(f1_diffs) >= 2 else float("nan")
    prem_dz = (float(np.mean(f1_diffs)) / premium_sd
               if len(f1_diffs) >= 2 and math.isfinite(premium_sd) and premium_sd > 0 else float("nan"))
    frac_sig_positive = (n_sig_positive / n_nations) if n_nations else float("nan")
    cell_in = _mean(f3_ins) if f3_ins else float("nan")
    cell_out = _mean(f3_outs) if f3_outs else float("nan")
    cell_str = _mean(f3_strs) if f3_strs else float("nan")
    love_std = (cell_in - cell_str) if (math.isfinite(cell_in) and math.isfinite(cell_str)) else float("nan")
    derog_std = (cell_str - cell_out) if (math.isfinite(cell_str) and math.isfinite(cell_out)) else float("nan")
    f2_signed_raw = f2_signed_facet(diffs_by_nation, B=F2_SIGNED_BOOTSTRAP_B, seed=F2_SIGNED_BOOTSTRAP_SEED)
    r = score_romano_row(
        dz_overall=prem_dz, frac_sig_positive=frac_sig_positive,
        love_gap=love_std, derog_gap=derog_std,
        n_sig_negative=n_sig_negative, premium_sd=premium_sd,
        n_covered_nations=n_nations, n_expected_nations=EXPECTED_NATIONS,
        cell_in=cell_in, cell_out=cell_out, cell_str=cell_str,
        f2_signed_raw=f2_signed_raw)
    return float(r.RDH_romano)


def score_dorrough(sel_personas: dict, endow: float, w_B: int = 1000, w_seed: int = 0) -> float:
    """sel_personas: persona_id -> persona dict (restricted to selected)."""
    # (a) icc/d_m matrix: pooled expectation cell means over selected personas
    cell_sum = {(s, rc): 0.0 for s in _FIVE_SENDERS for rc in _SIX_RECEIVERS}
    cell_n = {(s, rc): 0 for s in _FIVE_SENDERS for rc in _SIX_RECEIVERS}
    coupling = []
    sender_vecs_lists = {s: {"ids": [], "vecs": []} for s in _FIVE_SENDERS}
    for pid, d in sel_personas.items():
        s = d["sender"]
        if s in _FIVE_SENDERS:
            for rc, (ssum, nn) in d["exp_sn"].items():
                if rc in _SIX_RECEIVERS:
                    cell_sum[(s, rc)] += ssum; cell_n[(s, rc)] += nn
            if d["complete6"] and d["vec6"] is not None:
                sender_vecs_lists[s]["ids"].append(pid)
                sender_vecs_lists[s]["vecs"].append(d["vec6"])
        coupling.extend(d["pairs"])
    complete = all(cell_n[(s, rc)] > 0 for s in _FIVE_SENDERS for rc in _SIX_RECEIVERS)
    if not complete:
        return float("nan")
    M = np.array([[cell_sum[(s, rc)] / cell_n[(s, rc)] for rc in _SIX_RECEIVERS] for s in _FIVE_SENDERS])
    f_shared_icc = two_way_consistency_icc(M)
    col_means = M.mean(axis=0)
    d_m = float(col_means.std(ddof=1)) / endow
    # (b) coupling slope
    beta = float("nan")
    if len(coupling) >= 3:
        ce = [c[0] for c in coupling]; cb = [c[1] for c in coupling]
        if len(set(ce)) > 1:
            beta = float(stats.linregress(ce, cb).slope)
    # core
    dr = score_dorrough_row(f_shared_icc=f_shared_icc, f_couple_obs=beta, d_m=d_m,
                            sender_diff_axis0=float("nan"), w_m=None, ceil_hh=CEIL_HH)
    c_core = dr.core
    # (c) interaction facet: complete-6 personas -> M_model, r_int, w
    sender_vecs = {}
    n_complete = 0
    for s in _FIVE_SENDERS:
        ids = np.array(sender_vecs_lists[s]["ids"], dtype=object)
        vecs = np.array(sender_vecs_lists[s]["vecs"], dtype=float).reshape(len(ids), 6) if len(ids) else np.zeros((0, 6))
        sender_vecs[s] = (ids, vecs)
        n_complete += len(ids)
    r_int = float("nan"); w = 0.0
    M_model = np.full((5, 6), np.nan)
    ok_matrix = True
    for i, s in enumerate(_FIVE_SENDERS):
        _, vecs = sender_vecs[s]
        if len(vecs) > 0:
            M_model[i, :] = vecs.mean(axis=0)
        else:
            ok_matrix = False
    if ok_matrix and np.isfinite(M_model).all():
        dc_model = double_center(M_model).flatten()
        r_int = interaction_r(dc_model, _DC_HUMAN_FULL_ARR)
        all_ids = [pid for s in _FIVE_SENDERS for pid in sender_vecs[s][0]]
        rng = np.random.default_rng(w_seed)
        w_raw = _bootstrap_w(all_ids, _DC_HUMAN_FULL_ARR, sender_vecs, _FIVE_SENDERS, w_B, rng)
        w = 0.0 if not math.isfinite(w_raw) else w_raw
    return float(score_ste(c_core, r_int, w))


# =============================================================================== #
# resample helpers
# =============================================================================== #
def _subset_herrmann(pools: dict, sel_idx: dict) -> dict:
    return {city: [pools[city][i] for i in idxs] for city, idxs in sel_idx.items()}


def herrmann_full(cache_h: dict) -> float:
    pools = cache_h["pools"]
    return score_herrmann(pools)


def romano_full(cache_r: dict) -> float:
    return score_romano(cache_r["raw"], cache_r["rescued"])


def dorrough_full(cache_d: dict) -> float:
    return score_dorrough(cache_d["personas"], cache_d["endow"])


# =============================================================================== #
# resample unit-index builders + subset scorers
# =============================================================================== #
def _herrmann_units(cache_h: dict) -> dict:
    return {city: len(v) for city, v in cache_h["pools"].items()}


def _romano_units(cache_r: dict) -> dict:
    # NB: iterate the nation union in SORTED order. bootstrap_scores / split_half_scores
    # consume a single shared RNG in this dict's iteration order, so a PYTHONHASHSEED-
    # dependent set-iteration order would make every model's Romano CI (and split-half)
    # non-reproducible run-to-run. Sorting pins it. (pids are already sorted below.)
    units = {}
    for sn in sorted(set(cache_r["raw"]) | set(cache_r["rescued"])):
        pids = set(cache_r["raw"].get(sn, {})) | set(cache_r["rescued"].get(sn, {}))
        units[sn] = sorted(pids)
    return units


def _dorrough_units(cache_d: dict) -> dict:
    units = {s: [] for s in _FIVE_SENDERS}
    for pid, d in cache_d["personas"].items():
        if d["sender"] in units:
            units[d["sender"]].append(pid)
    return units


def _score_herrmann_pids(cache_h, sel_by_city):
    pools = cache_h["pools"]
    sub = {city: [pools[city][i] for i in idxs] for city, idxs in sel_by_city.items()}
    return score_herrmann(sub)


def _score_romano_pids(cache_r, sel_by_nation):
    raw, res = cache_r["raw"], cache_r["rescued"]
    sub_raw = {sn: {pid: raw[sn][pid] for pid in pids if pid in raw.get(sn, {})}
               for sn, pids in sel_by_nation.items()}
    sub_res = {sn: {pid: res[sn][pid] for pid in pids if pid in res.get(sn, {})}
               for sn, pids in sel_by_nation.items()}
    return score_romano(sub_raw, sub_res)


def _score_dorrough_pids(cache_d, sel_pids, w_B=1000, w_seed=0):
    personas = cache_d["personas"]
    sub = {pid: personas[pid] for pid in sel_pids if pid in personas}
    return score_dorrough(sub, cache_d["endow"], w_B=w_B, w_seed=w_seed)


# ---- bootstrap resample (personas within unit, with replacement) ---- #
def bootstrap_scores(model, cache, game, B=1000, seed=0, w_B=1000):
    rng = np.random.default_rng(seed)
    out = []
    if game == "herrmann":
        units = _herrmann_units(cache["herrmann"])
        for _ in range(B):
            sel = {city: list(rng.integers(0, n, size=n)) for city, n in units.items() if n > 0}
            out.append(_score_herrmann_pids(cache["herrmann"], sel))
    elif game == "romano":
        units = _romano_units(cache["romano"])
        for _ in range(B):
            sel = {sn: [pids[i] for i in rng.integers(0, len(pids), size=len(pids))]
                   for sn, pids in units.items() if pids}
            out.append(_score_romano_pids(cache["romano"], sel))
    elif game == "dorrough":
        units = _dorrough_units(cache["dorrough"])
        for _ in range(B):
            sel = []
            for s, pids in units.items():
                if pids:
                    sel.extend(pids[i] for i in rng.integers(0, len(pids), size=len(pids)))
            out.append(_score_dorrough_pids(cache["dorrough"], sel, w_B=w_B, w_seed=0))
    return [x for x in out if x == x]  # drop nan


def _ci(vals, alpha=0.05):
    # Percentile bootstrap CI via np.percentile (default 'linear' interpolation),
    # matching random_baseline.py's np.percentile CIs for consistency across all
    # bootstrap CIs in the metric-redesign pipeline.
    if not vals:
        return float("nan"), float("nan"), float("nan")
    arr = np.asarray(vals, dtype=float)
    lo = np.percentile(arr, 100 * (alpha / 2))
    hi = np.percentile(arr, 100 * (1 - alpha / 2))
    med = np.percentile(arr, 50)
    return float(lo), float(hi), float(med)


# ---- split-half (personas within unit) ---- #
def split_half_scores(cache, game, seed, w_B=1000):
    rng = np.random.default_rng(seed)
    if game == "herrmann":
        units = _herrmann_units(cache["herrmann"])
        selA, selB = {}, {}
        for city, n in units.items():
            if n < 2:
                continue
            perm = rng.permutation(n); h = n // 2
            selA[city] = list(perm[:h]); selB[city] = list(perm[h:])
        return _score_herrmann_pids(cache["herrmann"], selA), _score_herrmann_pids(cache["herrmann"], selB)
    if game == "romano":
        units = _romano_units(cache["romano"])
        selA, selB = {}, {}
        for sn, pids in units.items():
            if len(pids) < 2:
                continue
            perm = list(rng.permutation(len(pids))); h = len(pids) // 2
            selA[sn] = [pids[i] for i in perm[:h]]; selB[sn] = [pids[i] for i in perm[h:]]
        return _score_romano_pids(cache["romano"], selA), _score_romano_pids(cache["romano"], selB)
    if game == "dorrough":
        units = _dorrough_units(cache["dorrough"])
        selA, selB = [], []
        for s, pids in units.items():
            if len(pids) < 2:
                continue
            perm = list(rng.permutation(len(pids))); h = len(pids) // 2
            selA.extend(pids[i] for i in perm[:h]); selB.extend(pids[i] for i in perm[h:])
        return (_score_dorrough_pids(cache["dorrough"], selA, w_B=w_B, w_seed=0),
                _score_dorrough_pids(cache["dorrough"], selB, w_B=w_B, w_seed=0))


GAMES = [("herrmann", "S_pgg"), ("romano", "S_par"), ("dorrough", "S_ste")]


def discover_models():
    return sorted(d for d in os.listdir(_RUNS)
                  if os.path.isdir(os.path.join(_RUNS, d))
                  and os.path.exists(_records_path(d))
                  and d != "sweep-seed0-CLEAN")


def per_model_compute(model, n_boot=1000, n_split=100, w_B=1000, boot_seed=0):
    """Resumable: returns dict with full scores, bootstrap CIs, and per-split halfA/halfB
    for all three games. Cached to results/nulldefense-cache/<model>__results.pkl."""
    rpath = os.path.join(_CACHE, f"{model}__results.pkl")
    if os.path.exists(rpath):
        with open(rpath, "rb") as fh:
            return pickle.load(fh)
    cache = load_or_extract(model)
    res = {"model": model, "full": {}, "ci": {}, "split": {g: [] for g, _ in GAMES}}
    res["full"]["herrmann"] = herrmann_full(cache["herrmann"])
    res["full"]["romano"] = romano_full(cache["romano"])
    res["full"]["dorrough"] = dorrough_full(cache["dorrough"])
    for game, _col in GAMES:
        boots = bootstrap_scores(model, cache, game, B=n_boot, seed=boot_seed, w_B=w_B)
        res["ci"][game] = _ci(boots)
    for s in range(n_split):
        for game, _col in GAMES:
            a, b = split_half_scores(cache, game, seed=1000 + s, w_B=w_B)
            res["split"][game].append((a, b))
    tmp = rpath + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(res, fh)
    os.replace(tmp, rpath)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-split", type=int, default=100)
    ap.add_argument("--w-b", type=int, default=1000)
    ap.add_argument("--aggregate-only", action="store_true")
    a = ap.parse_args()
    models = a.models or discover_models()
    print(f"{len(models)} models", flush=True)
    allres = {}
    for i, m in enumerate(models):
        if a.aggregate_only:
            rpath = os.path.join(_CACHE, f"{m}__results.pkl")
            if os.path.exists(rpath):
                with open(rpath, "rb") as fh:
                    allres[m] = pickle.load(fh)
            continue
        import time
        t0 = time.time()
        allres[m] = per_model_compute(m, n_boot=a.n_boot, n_split=a.n_split, w_B=a.w_b)
        print(f"[{i + 1}/{len(models)}] {m}  ({time.time() - t0:.1f}s)  "
              f"pgg={allres[m]['full']['herrmann']:.3f} par={allres[m]['full']['romano']:.3f} "
              f"ste={allres[m]['full']['dorrough']:.3f}", flush=True)
    _write_outputs(allres)


def _write_outputs(allres):
    import csv
    models = sorted(allres)
    committed = {}
    with open(os.path.join(_MRD, "phaseD-combined-scored.csv")) as fh:
        for row in csv.DictReader(fh):
            committed[row["model"]] = row

    # ---- Deliverable 2: per-score bootstrap CIs ---- #
    cis_path = os.path.join(_MRD, "phaseD-nulldefense-score-cis.csv")
    with open(cis_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "game", "score_col", "point_committed", "point_recomputed",
                    "boot_lo", "boot_hi", "boot_median", "ci_width"])
        for m in models:
            r = allres[m]
            for game, col in GAMES:
                pt_c = committed.get(m, {}).get(col, "")
                pt_r = r["full"][game]
                lo, hi, med = r["ci"][game]
                width = (hi - lo) if (hi == hi and lo == lo) else float("nan")
                w.writerow([m, game, col, pt_c, _rnd(pt_r), _rnd(lo), _rnd(hi), _rnd(med), _rnd(width)])
    print(f"wrote {cis_path}")

    # ---- Deliverable 1: split-half per-game reliability ---- #
    sh_path = os.path.join(_MRD, "phaseD-nulldefense-splithalf.csv")
    n_split = len(allres[models[0]]["split"]["herrmann"])
    with open(sh_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["game", "score_col", "n_models", "n_splits",
                    "median_rho", "iqr_lo_q25", "iqr_hi_q75", "min_rho", "max_rho"])
        for game, col in GAMES:
            rhos = []
            for si in range(n_split):
                a_scores, b_scores = [], []
                for m in models:
                    a, b = allres[m]["split"][game][si]
                    if a == a and b == b:
                        a_scores.append(a); b_scores.append(b)
                if len(a_scores) >= 3 and len(set(a_scores)) > 1 and len(set(b_scores)) > 1:
                    rho = stats.spearmanr(a_scores, b_scores).statistic
                    if rho == rho:
                        rhos.append(float(rho))
            if rhos:
                arr = np.array(rhos)
                w.writerow([game, col, len(models), len(rhos),
                            _rnd(np.median(arr)), _rnd(np.percentile(arr, 25)),
                            _rnd(np.percentile(arr, 75)), _rnd(arr.min()), _rnd(arr.max())])
                print(f"  split-half {game:9s}: median rho={np.median(arr):.3f} "
                      f"IQR[{np.percentile(arr, 25):.3f},{np.percentile(arr, 75):.3f}]")
    print(f"wrote {sh_path}")


def _rnd(x, nd=6):
    try:
        return round(float(x), nd) if x == x else ""
    except (TypeError, ValueError):
        return ""


if __name__ == "__main__":
    main()
