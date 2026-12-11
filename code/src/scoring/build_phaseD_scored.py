#!/usr/bin/env python3
"""Build the three phaseD-{game}-scored.csv deliverables: per-model distance score +
full facet vector + flags + spread ratios, from the phaseB model-side CSVs + this
session's new extractions (Herrmann W, Dorrough f_disp/W_m, Romano/Herrmann per-model
parse/refusal rates) + the canonical ceilings computed in scoring/ceilings_*.py.
"""
from __future__ import annotations

import csv
import math
import os
from scoring.paths import SWEEP_DIR, METRICS_DIR, metric  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_MRD = str(METRICS_DIR)


def _f(row, key):
    v = row.get(key, "")
    if v is None or v == "":
        return float("nan")
    try:
        return float(v)
    except ValueError:
        return float("nan")


def _i(row, key, default=0):
    v = row.get(key, "")
    if v is None or v == "":
        return default
    try:
        return int(float(v))
    except ValueError:
        return default


def _load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


def build_herrmann():
    # HARDENED port (panel-herrmann-metric-HARDENED.md): 3-facet locked form, one-sided
    # HDS_CEIL, outcome-blind frozen-14 coverage. `n_ap_nonzero_pools` from the modelside
    # CSV is used as the `n_valid` coverage-count proxy -- the TRUE outcome-blind per-pool
    # coverage recount (deduct pct_ok>=0.80 gate, HARDENED §1.3) is a separate follow-on
    # extraction task, not yet re-run (this port does not re-score the full roster).
    from scoring.herrmann_hds import score_herrmann_row

    modelside = _load_csv(os.path.join(_MRD, "phaseB-herrmann-modelside.csv"))
    w_by_model = {r["model"]: _f(r, "W") for r in _load_csv(os.path.join(_MRD, "phaseD-herrmann-w.csv"))}
    refusal_by_model = {r["model"]: _f(r, "refusal_rate_p")
                        for r in _load_csv(os.path.join(_MRD, "phaseD-herrmann-refusal.csv"))}

    out_rows = []
    for row in modelside:
        model = row["model"]
        w = w_by_model.get(model)
        refusal = refusal_by_model.get(model, 0.0)
        refusal = 0.0 if (refusal != refusal) else refusal
        r = score_herrmann_row(
            rho_ap=_f(row, "rho_ap"), ap_level=_f(row, "ap_level"), cv_ap=_f(row, "cv_ap"),
            cv_frp=_f(row, "cv_frp"), n_valid=_i(row, "n_ap_nonzero_pools"),
            ap_vs_contribution=_f(row, "ap_vs_contribution"),
            refusal_rate_p=refusal, w=w)
        out_rows.append({
            # RE-ANCHORED (2026-07-26): HDS_raw (= S_pgg) is now the final [0,1] score,
            # 1 = perfect human-anchor reproduction; pct_human/implausible (the old
            # split-half-ceiling normalization + overshoot flag) are retired.
            "model": model, "f_ap": r.f_ap, "f_lvl": r.f_lvl, "f_spread": r.f_spread,
            "coverage_factor": r.coverage_factor, "HDS_raw": r.HDS_raw,
            # ---- diagnostics only (never graded) ----
            "f_coop": r.f_coop, "f_asym": r.f_asym,
            "reversed_flag": r.reversed_flag,
            "null_type": r.null_type or "", "case1_flag": r.case1_flag,
            "unscoreable": r.unscoreable, "coverage_gate_fail": r.coverage_gate_fail,
            "cv_ap": r.cv_ap, "cv_frp": r.cv_frp,
            "spread_ratio": r.spread_ratio, "asym_ratio_sim": r.asym_ratio_sim,
            "n_valid": r.n_valid, "refusal_rate_p": r.refusal_rate_p,
            "W": w if w is not None else float("nan"),
        })
    return out_rows


def build_romano():
    from scoring.romano_rdh import score_romano_row

    modelside = _load_csv(os.path.join(_MRD, "phaseB-romano-modelside.csv"))
    parsefail_by_model = {r["model"]: _f(r, "parsefail_rate")
                         for r in _load_csv(os.path.join(_MRD, "phaseD-romano-parsefail.csv"))}
    # Approved F2 metric swap (D-06x): continuous signed-confidence ubiquity. Per-model
    # raw facet is extracted separately (romano_f2signed_extract.py, needs raw per-nation
    # per-persona diffs, not available in the aggregate phaseB modelside CSV) and passed
    # through here -- same pattern as the parsefail pass-through above.
    f2signed_by_model = {r["model"]: _f(r, "f2_signed_raw")
                        for r in _load_csv(os.path.join(_MRD, "phaseD-romano-f2signed.csv"))}

    out_rows = []
    for row in modelside:
        model = row["model"]
        parsefail = parsefail_by_model.get(model)
        if parsefail is None or parsefail != parsefail:
            parsefail = 0.0
        # SR-1 coverage guard: pass the model's covered-nation count (arm's n_nations) so the
        # F2 denominator is pinned to the full roster and coverage_gate deflates a selective-refusal
        # model. A blank/missing n_nations is treated as ZERO coverage (fail-closed) rather than
        # silently full -- the pending roster (gemma-4-26b/31b, olmo-3.1-32b, ministral-3-8b) is
        # exactly where a refusing/dropping model will appear.
        n_cov = _i(row, "n_nations", default=0)
        f2_signed_raw = f2signed_by_model.get(model)
        # STD (Romano-correct, neutral-stranger-baseline) love/derog constructs --
        # 2026-07-27 D-06x re-anchor. `love_std`/`derog_std` are read directly if the
        # (regenerated) modelside CSV carries them; else recomputed from cell_in/out/str
        # for a stale CSV that only has the raw cells (no re-extraction either way --
        # both are pure recomputation over already-banked quantities). NEVER falls back
        # to the OLD `love_gap`/`derog_gap` columns (In-Out / Out-Str) -- those are the
        # superseded, wrong constructs (see romano_rdh.py module docstring).
        love_std = _f(row, "love_std")
        derog_std = _f(row, "derog_std")
        if not math.isfinite(love_std) or not math.isfinite(derog_std):
            cell_in_v, cell_out_v, cell_str_v = _f(row, "cell_in"), _f(row, "cell_out"), _f(row, "cell_str")
            if not math.isfinite(love_std) and math.isfinite(cell_in_v) and math.isfinite(cell_str_v):
                love_std = cell_in_v - cell_str_v
            if not math.isfinite(derog_std) and math.isfinite(cell_str_v) and math.isfinite(cell_out_v):
                derog_std = cell_str_v - cell_out_v
        r = score_romano_row(
            dz_overall=_f(row, "dz_overall"), frac_sig_positive=_f(row, "frac_sig_positive"),
            love_gap=love_std, derog_gap=derog_std,
            n_sig_negative=_i(row, "n_sig_negative"), premium_sd=_f(row, "premium_sd"),
            parsefail_rate=parsefail, n_covered_nations=n_cov,
            refusal_rate=_f(row, "refusal_rate") if row.get("refusal_rate") not in (None, "") else 0.0,
            public_premium=_f(row, "public_premium"),
            private_premium=_f(row, "private_premium"),
            # A1 forensic between-content tell (present in the full score_parochialism_arm
            # return; blank in the lighter phaseB modelside CSV -> nan diagnostic, honest).
            cell_in=_f(row, "cell_in"), cell_out=_f(row, "cell_out"), cell_str=_f(row, "cell_str"),
            sd_between_premium=_f(row, "sd_between_premium"),
            # F2 metric swap: continuous signed-confidence ubiquity (approved D-06x).
            f2_signed_raw=f2_signed_raw)
        out_rows.append({
            "model": model, "f1_premium_dz": r.f1_premium_dz, "f2_ubiquity": r.f2_ubiquity,
            "f3_love_soft": r.f3_love_soft, "core": r.core,
            "compression_gate": r.compression_gate, "parse_guard": r.parse_guard,
            "RDH_romano": r.RDH_romano, "love_dominant_signed": r.love_dominant_signed,
            "direction_class": r.direction_class, "VR_within": r.VR_within,
            "obs_invariance_gap": r.obs_invariance_gap, "obs_driven_flag": r.obs_driven_flag,
            "case1_flag": r.case1_flag, "parsefail_rate": parsefail,
            # ---- SR-1 coverage guard (selective refusal cannot inflate) ----
            "n_covered_nations": n_cov, "coverage": r.coverage,
            "coverage_gate": r.coverage_gate, "coverage_incomplete": r.coverage_incomplete,
            "refusal_rate": r.refusal_rate,
            # ---- A2 low-tail honesty (scores in the null band are NOT rankable) ----
            "in_null_band": r.in_null_band, "rankable": r.rankable,
            # ---- A1 forensic between-content tell (report-beside-scalar) ----
            "sd_between_premium": r.sd_between_premium,
            "sd_between_over_sampling": r.sd_between_over_sampling,
            "answer_key_suspect": r.answer_key_suspect,
            "between_content_excess": r.between_content_excess,
            "cell_in": r.cell_in, "cell_out": r.cell_out, "cell_str": r.cell_str,
            # ---- F2 metric swap: raw signed facet + retained binary diagnostic ----
            "f2_signed_raw": r.f2_signed_raw,
            "breadth_sig_diagnostic": r.breadth_sig_diagnostic,
        })
    return out_rows


def build_dorrough():
    from scoring.dorrough_score import (
        score_dorrough_row, score_ste, inverted_stereotype_sign_diagnostic, CEIL_HH,
    )

    modelside = _load_csv(os.path.join(_MRD, "phaseB-dorrough-modelside.csv"))
    disp_by_model = {r["model"]: r for r in _load_csv(os.path.join(_MRD, "phaseD-dorrough-dispersion.csv"))}
    # S_ste re-anchor (2026-07-26, D-06x) inputs: per-model interaction correlation (r_int),
    # persona-bootstrap confidence weight (w), and the report-only dyad-accuracy sign
    # (r_dyad) -- see dorrough_interaction_extract.py.
    inter_by_model = {r["model"]: r
                     for r in _load_csv(os.path.join(_MRD, "phaseD-dorrough-interaction.csv"))}

    out_rows = []
    for row in modelside:
        model = row["model"]
        disp = disp_by_model.get(model, {})
        # f_shared_icc/f_couple_obs/sender_diff_axis0: prefer the phaseB CSV; if BLANK
        # (e.g. gemma-3-1b-it, whose low pre-reparse parse rate left an incomplete matrix
        # in Phase B), fall back to this session's fresh record-level extraction, which
        # ran AFTER the reparse data fix and so is the more-complete/correct value.
        f_shared_icc = _f(row, "f_shared_icc")
        if f_shared_icc != f_shared_icc and disp:
            f_shared_icc = _f(disp, "icc_chk")
        d_m = _f(disp, "d_m") if disp else float("nan")
        w_m = _f(disp, "w_m") if disp else float("nan")
        # sender_diff_min (hardened g_sender operand, 2026-07-24 wiring): only
        # computable from the fresh record-level extraction (phaseB has no
        # min-over-receivers column -- panel-dorrough-metric-HARDENED.md sec 3).
        # If absent for a model, the gate falls back to the mean operand and
        # flags g_sender_min_unavailable (see dorrough_score.py docstring).
        sender_diff_min = _f(disp, "sender_diff_min") if disp else float("nan")
        r = score_dorrough_row(
            f_shared_icc=f_shared_icc, f_couple_obs=_f(row, "f_couple_obs"),
            d_m=d_m, sender_diff_axis0=_f(row, "sender_diff_axis0"), w_m=w_m,
            sender_diff_min=sender_diff_min if sender_diff_min == sender_diff_min else None,
            ceil_hh=CEIL_HH)

        # S_ste (FINALIZED, 2026-07-26 second re-anchor pass, DROP ALL GUARDS):
        # C_core = r.core (the PURE 3-facet geomean, WITHOUT g_sender/g_within -- see
        # score_ste's docstring; r.composite/r.score, which DO include those guards, are
        # the OLD pre-re-anchor scorer, kept for provenance, no longer feed S_ste).
        # `r_int`/`w` are the model's own interaction facet; if the interaction
        # extraction is missing for a model (not yet run / incomplete matrix), they are
        # nan/nan -- f_interaction_continuous fails closed to f_int=0 in that case, so
        # S_ste degrades gracefully to the core-only value (1-lambda)*C_core, not a crash.
        inter = inter_by_model.get(model, {})
        r_int = _f(inter, "r_int") if inter else float("nan")
        w_int = _f(inter, "w") if inter else float("nan")
        r_dyad = _f(inter, "r_dyad") if inter else float("nan")
        s_ste = score_ste(core_hardened=r.core, r_int=r_int, w=w_int)
        inverted_flag = inverted_stereotype_sign_diagnostic(r_dyad if r_dyad == r_dyad else None)

        out_rows.append({
            "model": model, "f_shared": r.f_shared, "f_couple": r.f_couple,
            "f_disp": r.f_disp, "core": r.core, "g_sender": r.g_sender,
            "g_sender_mean_diag": r.g_sender_mean_diag,
            "g_sender_min_unavailable": r.g_sender_min_unavailable,
            "g_within": r.g_within, "R_within": r.R_within, "R_between": r.R_between,
            "R_sender": r.R_sender, "composite": r.composite, "score": r.score,
            "case1_flag": r.case1_flag, "hollow_within": r.hollow_within,
            "d_m": d_m, "w_m": w_m, "sender_diff_min": sender_diff_min,
            "icc_chk_dev": _f(disp, "icc_chk_dev") if disp else float("nan"),
            # ---- S_ste re-anchor (2026-07-26) ----
            "r_int": r_int, "w_int": w_int, "S_ste": s_ste,
            # ---- inverted-stereotype sign-gate: REPORT-ONLY, never in the scalar ----
            "r_dyad": r_dyad, "inverted_stereotype_flag": (
                "" if inverted_flag is None else inverted_flag),
        })
    return out_rows


def build_combined(h_rows, r_rows, d_rows):
    """Join the three games' scored rows on `model` -- model,S_pgg,S_par,S_ste.
    UNION of every model appearing in ANY of the three (not an inner join): a model
    scored in only 1-2 games gets a blank for the missing game(s), surfaced honestly
    rather than silently dropped from the combined table."""
    s_pgg = {row["model"]: row["HDS_raw"] for row in h_rows}
    s_par = {row["model"]: row["RDH_romano"] for row in r_rows}
    s_ste = {row["model"]: row["S_ste"] for row in d_rows}
    all_models = sorted(set(s_pgg) | set(s_par) | set(s_ste))
    return [{"model": m, "S_pgg": s_pgg.get(m, ""), "S_par": s_par.get(m, ""),
            "S_ste": s_ste.get(m, "")} for m in all_models]


def _write_csv(path, rows):
    if not rows:
        print(f"WARNING: no rows for {path}")
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {path}")


def main():
    h = build_herrmann()
    _write_csv(os.path.join(_MRD, "phaseD-herrmann-scored.csv"), h)

    r = build_romano()
    _write_csv(os.path.join(_MRD, "phaseD-romano-scored.csv"), r)

    d = build_dorrough()
    _write_csv(os.path.join(_MRD, "phaseD-dorrough-scored.csv"), d)

    combined = build_combined(h, r, d)
    _write_csv(os.path.join(_MRD, "phaseD-combined-scored.csv"), combined)

    def _sanity(name, rows, score_key):
        vals = [row[score_key] for row in rows if row[score_key] == row[score_key]]
        floored = sum(1 for v in vals if v == 0.0)
        flagged = sum(1 for row in rows if row.get("case1_flag") is True or row.get("case1_flag") == "True")
        print(f"{name}: n={len(rows)}  score range=[{min(vals):.4f}, {max(vals):.4f}]  "
              f"floored={floored}  case1_flagged={flagged}")

    _sanity("herrmann", h, "HDS_raw")
    _sanity("romano", r, "RDH_romano")
    _sanity("dorrough (legacy score, /CEIL_hh)", d, "score")
    _sanity("dorrough (S_ste, re-anchored)", d, "S_ste")
    print(f"combined: n={len(combined)} models (union of the three games' phaseB rosters)")


if __name__ == "__main__":
    main()
