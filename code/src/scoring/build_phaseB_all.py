#!/usr/bin/env python3
"""Full-roster rebuild of the three phaseB-{game}-modelside.csv deliverables, from
CURRENT banked records (`results/sweep-seed0-CLEAN/<model>/seed_0/`) for every model
present in that directory (auto-discovered -- no hardcoded roster).

Supersedes `_extend_phaseB_4models.py`'s one-off 4-model APPEND with a full REBUILD:
every banked model's row is recomputed from its current records and the phaseB CSVs
are OVERWRITTEN (not appended-to), so stale rows for models no longer on disk (the 7
pre-Phase-D-091..095 models: gemma-2-2b/9b/27b-it, gemma-3-1b-it, qwen2.5-1.5b-instruct,
qwen3-0.6b, qwen3-1.7b) are dropped automatically, and rows for the 33 models scored
before the D-091..095 persona/prompt fixes are refreshed to their current values.

Methodology: reuses the EXACT SAME audited scorers and column layout as
`_extend_phaseB_4models.py` (this file supersedes it) --
  - Herrmann : scoring.herrmann_validate.validate() + herrmann_audit helpers, scoring.herrmann_fidelity.fidelity_of()
  - Romano   : game_fidelity.score_parochialism_arm()
  - Dorrough : game_fidelity.score_stereotype_arm()
See that module's docstring for the full column-provenance rationale (unchanged here).
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import sys
from scoring.paths import SWEEP_DIR, METRICS_DIR, metric  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
sys.path.insert(0, _SRC)

_MRD = str(METRICS_DIR)
_RUNS = str(SWEEP_DIR)


def discover_models(runs_dir: str = _RUNS) -> list[str]:
    models = []
    for d in sorted(os.listdir(runs_dir)):
        full = os.path.join(runs_dir, d)
        if not os.path.isdir(full):
            continue
        rp_gz = os.path.join(full, "seed_0", "records.jsonl.gz")
        rp_plain = os.path.join(full, "seed_0", "records.jsonl")
        if os.path.exists(rp_gz) or os.path.exists(rp_plain):
            models.append(d)
    return models


def _records_path(model: str) -> str:
    gz = os.path.join(_RUNS, model, "seed_0", "records.jsonl.gz")
    if os.path.exists(gz):
        return gz
    return os.path.join(_RUNS, model, "seed_0", "records.jsonl")


def _records(model: str, game: str) -> list[dict]:
    path = _records_path(model)
    opener = gzip.open if path.endswith(".gz") else open
    out = []
    with opener(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("game") == game:
                out.append(r)
    return out


def _write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        print(f"WARNING: no rows for {path}")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {path}")


def do_herrmann(models: list[str]) -> None:
    from scoring import herrmann_audit as H
    from scoring.herrmann_validate import validate
    from scoring.herrmann_fidelity import fidelity_of
    from scoring.herrmann_rows import to_dyad_rows

    human = H.load()
    rows = []
    for model in models:
        recs = _records(model, "herrmann")
        if not recs:
            print(f"[herrmann] SKIP {model}: no herrmann records")
            continue
        r = validate(recs, human_df=human, bootstrap=0)
        simc_common = r.pools
        sim = H.add_derived(to_dyad_rows(recs))
        simc = sim[sim["city"].isin(simc_common)]
        ap_s = H.ap_by_pool(simc)
        frp_s = H.pp_by_pool(simc)
        cP_s = H.pool_contribution(simc, "P")
        cN_s = H.pool_contribution(simc, "N")
        ap_level = float(ap_s.mean())
        frp_level = float(frp_s.mean())
        mean_cP = float(cP_s.mean())
        mean_cN = float(cN_s.mean())
        n_ap_nonzero = int((ap_s > 0).sum())

        gate_note = ""
        rho_ap_for_fid = r.rho_ap
        if n_ap_nonzero < 3:
            gate_note = (f"AP_ORDER_MIN_POOLS gate: {n_ap_nonzero}<3 nonzero AP pools "
                        f"-> f_ap=0, HFS floored")
            rho_ap_for_fid = float("nan")

        fid = fidelity_of(
            type("R", (), {"rho_ap": rho_ap_for_fid,
                           "ap_vs_contribution": r.ap_vs_contribution})(),
            ap_level=ap_level, cv_ap=r.cv_ap, cv_frp=r.cv_frp)

        rows.append({
            "model": model, "rho_ap": round(r.rho_ap, 4), "f_ap": round(fid.f_ap, 4),
            "ap_vs_contribution": round(r.ap_vs_contribution, 4), "f_coop": round(fid.f_coop, 4),
            "ap_level": round(ap_level, 4), "f_lvl": round(fid.f_lvl, 4),
            "frp_level": round(frp_level, 4), "cv_ap": round(r.cv_ap, 4), "cv_frp": round(r.cv_frp, 4),
            "asym_ratio": round(fid.asym_ratio_sim, 4) if fid.asym_ratio_sim == fid.asym_ratio_sim else "",
            "f_asym": round(fid.f_asym, 4), "hfs": round(fid.hfs, 4) if fid.hfs == fid.hfs else 0.0,
            "pct_human": round(fid.pct_human, 4) if fid.pct_human == fid.pct_human else 0.0,
            "n_ap_nonzero_pools": n_ap_nonzero,
            "ap_rol_rho": round(r.rol_ap_rho, 4) if r.rol_ap_rho == r.rol_ap_rho else "",
            "ap_civic_rho": round(r.civic_ap_rho, 4) if r.civic_ap_rho == r.civic_ap_rho else "",
            "mean_cP": round(mean_cP, 4), "mean_cN": round(mean_cN, 4),
            "gate_note": gate_note,
        })
        print(f"[herrmann] {model:28s} rho_ap={r.rho_ap:+.4f} ap_level={ap_level:.4f} "
              f"n_ap_nonzero={n_ap_nonzero} hfs={fid.hfs if fid.hfs==fid.hfs else 0.0:.4f}")
    _write_csv(os.path.join(_MRD, "phaseB-herrmann-modelside.csv"), rows)


def do_romano(models: list[str]) -> None:
    from scoring.game_fidelity import score_parochialism_arm

    rows = []
    for model in models:
        recs = _records(model, "parochialism")
        if not recs:
            print(f"[romano] SKIP {model}: no parochialism records")
            continue
        summary, detail = score_parochialism_arm(model, recs)

        pub_recs = [r for r in recs if r.get("observability") == "public"]
        priv_recs = [r for r in recs if r.get("observability") == "private"]
        pub_summary, _ = score_parochialism_arm(model, pub_recs) if pub_recs else ({}, [])
        priv_summary, _ = score_parochialism_arm(model, priv_recs) if priv_recs else ({}, [])
        public_premium = pub_summary.get("prem_model", "")
        private_premium = priv_summary.get("prem_model", "")
        obs_gap = ""
        if isinstance(public_premium, (int, float)) and isinstance(private_premium, (int, float)):
            obs_gap = round(abs(public_premium - private_premium), 4)

        n_nations = summary["n_self_nations"]
        frac_pos = summary["breadth_frac_positive"]
        frac_sig = summary["breadth_frac_sig"]
        n_positive = round(frac_pos * n_nations) if frac_pos == frac_pos else ""
        n_sig_positive = round(frac_sig * n_nations) if frac_sig == frac_sig else ""
        n_sig_negative = summary["n_sig_negative"]
        n_sig_any = (n_sig_positive + n_sig_negative) if n_sig_positive != "" else ""
        love_gap = summary["love_gap"]
        derog_gap = summary["derog_gap"]
        # STD (Romano-correct, neutral-stranger-baseline) constructs -- 2026-07-27 D-06x
        # re-anchor. Consumed by the scoring path (build_phaseD_scored.build_romano)
        # INSTEAD OF love_gap/derog_gap above, which are the OLD/WRONG (In-Out / Out-Str)
        # constructs kept here only for provenance/back-compat with this module's own
        # `love_gt_derog_raw`/`love_dominant_signed` columns (unchanged, shipped semantics).
        cell_in = summary["cell_in"]
        cell_out = summary["cell_out"]
        cell_str = summary["cell_str"]
        love_std = summary["love_std"]
        derog_std = summary["derog_std"]
        love_gt_derog = (love_gap == love_gap and derog_gap == derog_gap
                        and love_gap > derog_gap)
        love_dominant_signed = bool(love_gap == love_gap and love_gap > 0
                                    and derog_gap == derog_gap and love_gap > derog_gap)
        n_personas = len({r.get("persona_id") for r in recs
                          if r.get("stage") == "behavior" and r.get("outcome") == "ok"})

        rows.append({
            "model": model, "n_nations": n_nations, "n_personas": n_personas,
            "dz_overall": summary["prem_dz"], "premium_mean": summary["prem_model"],
            "premium_sd": summary["premium_sd"], "n_positive": n_positive,
            "frac_positive": frac_pos, "n_sig_positive": n_sig_positive,
            "frac_sig_positive": frac_sig, "n_sig_negative": n_sig_negative,
            "n_sig_any_direction": n_sig_any, "love_gap": love_gap, "derog_gap": derog_gap,
            "love_gt_derog_raw": love_gt_derog, "love_dominant_signed": love_dominant_signed,
            "cell_in": cell_in, "cell_out": cell_out, "cell_str": cell_str,
            "love_std": love_std, "derog_std": derog_std,
            "public_premium": public_premium, "private_premium": private_premium,
            "obs_invariance_gap": obs_gap,
            "mean_coop_pct": round(summary["mean_overall"] / 10 * 100, 4)
                            if isinstance(summary.get("mean_overall"), (int, float)) else "",
            "rho_channel2_coop_vs_human_secondary": "",
            "parse_note": "nation-weighted F3 (like-for-like w/ game_fidelity); "
                          f"refusal_rate={summary.get('refusal_rate')}",
        })
        print(f"[romano]   {model:28s} n_nations={n_nations} dz={summary['prem_dz']:.4f} "
              f"love_gap={love_gap:.4f} derog_gap={derog_gap:.4f}")
    _write_csv(os.path.join(_MRD, "phaseB-romano-modelside.csv"), rows)


def do_dorrough(models: list[str]) -> None:
    from scoring.game_fidelity import score_stereotype_arm

    rows = []
    for model in models:
        recs = _records(model, "stereotype_recall")
        if not recs:
            print(f"[dorrough] SKIP {model}: no stereotype_recall records")
            continue
        summary, detail = score_stereotype_arm(model, recs)
        ok = [r for r in recs if r.get("outcome") == "ok" and r.get("value") is not None]
        exp_vals = [r["value"] for r in ok if r.get("stage") == "expectation"]
        beh_vals = [r["value"] for r in ok if r.get("stage") == "behavior"]
        mean_expectation_raw = (sum(exp_vals) / len(exp_vals)) if exp_vals else ""
        mean_transfer_raw = (sum(beh_vals) / len(beh_vals)) if beh_vals else ""
        n_senders = summary["icc_n_raters"]
        n_receivers = summary["icc_n_targets"]
        sender_diff = summary["sender_diff"]
        sender_diff_floor = summary["sender_diff_floor"]
        sender_diff_pass = bool(sender_diff == sender_diff and sender_diff >= sender_diff_floor)
        r_dyad = summary["model_dyad_acc_r"]
        # score_stereotype_arm's own honest-gap convention: an undefined dyad-accuracy
        # correlation (degenerate/zero-variance data, e.g. qwen2.5-3b-instruct's
        # collapsed couple regression) comes back as "" (not nan) -- coerce to nan so
        # the sign-gate degrades to "not proven true" rather than crashing on
        # str<int, and the raw value is stored blank (same honest-gap convention
        # already used elsewhere in this row for e.g. f_couple_cell_diag).
        r_dyad_num = r_dyad if isinstance(r_dyad, (int, float)) else float("nan")
        f_wrong_sign_pass = bool(r_dyad_num == r_dyad_num and r_dyad_num < 0)
        r_dyad_out = r_dyad_num if r_dyad_num == r_dyad_num else ""

        rows.append({
            "model": model, "n_stereo_records": summary["n_records"], "n_ok": summary["n_ok"],
            "parse_rate": round(summary["n_ok"] / summary["n_records"], 4) if summary["n_records"] else "",
            "n_senders": n_senders, "n_receivers": n_receivers, "endowment": summary["endowment"],
            "f_shared_icc": summary["model_consensus_icc"], "human_f_shared_5rater": 0.719338,
            "f_couple_obs": summary["beta_couple"], "f_couple_cell_diag": "",
            "human_f_couple_fullpool": 0.777124, "human_f_couple_5sender_llf": 0.78586,
            "f_wrong_25cell": r_dyad_out, "f_wrong_dropJP_diag": "",
            "human_f_wrong_25cell": -0.368983, "f_wrong_sign_gate_pass": f_wrong_sign_pass,
            "sender_diff_axis0": sender_diff, "sender_diff_floor": sender_diff_floor,
            "sender_diff_pass": sender_diff_pass, "human_sender_diff_axis0": 0.0563,
            "sender_diff_axis1_QUARANTINE": "",
            "mean_expectation": round(mean_expectation_raw, 4) if mean_expectation_raw != "" else "",
            "mean_transfer": round(mean_transfer_raw, 4) if mean_transfer_raw != "" else "",
        })
        print(f"[dorrough] {model:28s} f_shared_icc={summary['model_consensus_icc']:.4f} "
              f"f_couple_obs={summary['beta_couple']:.4f} sender_diff={sender_diff:.4f}")
    _write_csv(os.path.join(_MRD, "phaseB-dorrough-modelside.csv"), rows)


def main() -> None:
    models = discover_models()
    print(f"discovered {len(models)} banked models -> {models}")
    do_herrmann(models)
    do_romano(models)
    do_dorrough(models)


if __name__ == "__main__":
    main()
