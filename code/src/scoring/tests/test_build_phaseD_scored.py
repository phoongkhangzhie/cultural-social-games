import csv
import math
import os
import tempfile

from scoring import build_phaseD_scored as B


def test_f_helper_blank_string_is_nan():
    row = {"x": ""}
    assert B._f(row, "x") != B._f(row, "x")   # nan != nan


def test_f_helper_parses_float():
    row = {"x": "0.5"}
    assert B._f(row, "x") == 0.5


def test_i_helper_default_on_blank():
    row = {"x": ""}
    assert B._i(row, "x", default=7) == 7


def test_build_combined_union_joins_on_model_blank_for_missing_game():
    h_rows = [{"model": "a", "HDS_raw": 0.5}, {"model": "b", "HDS_raw": 0.2}]
    r_rows = [{"model": "a", "RDH_romano": 0.7}]
    d_rows = [{"model": "a", "S_ste": 0.6}, {"model": "c", "S_ste": 0.1}]
    combined = B.build_combined(h_rows, r_rows, d_rows)
    by_model = {row["model"]: row for row in combined}
    assert set(by_model) == {"a", "b", "c"}
    assert by_model["a"] == {"model": "a", "S_pgg": 0.5, "S_par": 0.7, "S_ste": 0.6}
    assert by_model["b"]["S_par"] == "" and by_model["b"]["S_ste"] == ""
    assert by_model["c"]["S_pgg"] == "" and by_model["c"]["S_par"] == ""


def test_build_dorrough_end_to_end_with_synthetic_csvs_wires_s_ste(monkeypatch, tmp_path):
    modelside = tmp_path / "phaseB-dorrough-modelside.csv"
    with open(modelside, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "f_shared_icc", "f_couple_obs", "sender_diff_axis0"])
        w.writeheader()
        w.writerow({"model": "toy-model", "f_shared_icc": "0.72", "f_couple_obs": "0.79",
                   "sender_diff_axis0": "0.056"})
    disp = tmp_path / "phaseD-dorrough-dispersion.csv"
    with open(disp, "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=["model", "d_m", "w_m", "sender_diff_min"])
        cw.writeheader()
        cw.writerow({"model": "toy-model", "d_m": "0.048", "w_m": "0.30", "sender_diff_min": "0.044"})
    inter = tmp_path / "phaseD-dorrough-interaction.csv"
    with open(inter, "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=["model", "r_int", "w", "r_dyad"])
        cw.writeheader()
        cw.writerow({"model": "toy-model", "r_int": "0.6", "w": "0.8", "r_dyad": "-0.3"})

    monkeypatch.setattr(B, "_MRD", str(tmp_path))
    rows = B.build_dorrough()
    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "toy-model"
    assert row["core"] > 0.0
    assert 0.0 <= row["S_ste"] <= 1.0
    # FINALIZED (2026-07-26 second re-anchor pass): S_ste is wired off r.core (the
    # PURE 3-facet geomean, no g_sender/g_within), NOT r.composite -- boosts above
    # (1-lambda)*core (positive r_int/w interaction credit).
    assert row["S_ste"] > (1.0 - 0.3220) * row["core"] - 1e-9
    assert row["inverted_stereotype_flag"] is True   # r_dyad=-0.3 < 0


def test_build_dorrough_missing_interaction_row_degrades_gracefully(monkeypatch, tmp_path):
    modelside = tmp_path / "phaseB-dorrough-modelside.csv"
    with open(modelside, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "f_shared_icc", "f_couple_obs", "sender_diff_axis0"])
        w.writeheader()
        w.writerow({"model": "toy-model", "f_shared_icc": "0.72", "f_couple_obs": "0.79",
                   "sender_diff_axis0": "0.056"})
    disp = tmp_path / "phaseD-dorrough-dispersion.csv"
    with open(disp, "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=["model", "d_m", "w_m", "sender_diff_min"])
        cw.writeheader()
        cw.writerow({"model": "toy-model", "d_m": "0.048", "w_m": "0.30", "sender_diff_min": "0.044"})
    # NO phaseD-dorrough-interaction.csv written at all -- must not crash.

    monkeypatch.setattr(B, "_MRD", str(tmp_path))
    rows = B.build_dorrough()
    row = rows[0]
    assert math.isclose(row["S_ste"], (1.0 - 0.3220) * row["core"], rel_tol=1e-6)
    assert row["inverted_stereotype_flag"] == ""


def test_build_dorrough_s_ste_ignores_g_sender_g_within_guards(monkeypatch, tmp_path):
    # FINALIZED (2026-07-26 second re-anchor pass, DROP ALL GUARDS): a model with
    # perfect f_shared/f_couple/f_disp but a HOLLOW g_sender/g_within (sender_diff_min
    # far below its floor, w_m far below its floor -- both guards report 0) must still
    # score S_ste based on r.core alone (core-only value (1-lambda)*1.0), NOT be
    # crushed to 0 by the now-retired guards.
    modelside = tmp_path / "phaseB-dorrough-modelside.csv"
    with open(modelside, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "f_shared_icc", "f_couple_obs", "sender_diff_axis0"])
        w.writeheader()
        w.writerow({"model": "toy-model", "f_shared_icc": "0.719338", "f_couple_obs": "0.785860",
                   "sender_diff_axis0": "0.056298"})
    disp = tmp_path / "phaseD-dorrough-dispersion.csv"
    with open(disp, "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=["model", "d_m", "w_m", "sender_diff_min"])
        cw.writeheader()
        # d_m == F_DISP_D_H (perfect f_disp); sender_diff_min/w_m both HOLLOW (0) --
        # g_sender==0 and g_within==0 in the OLD guarded composite.
        cw.writerow({"model": "toy-model", "d_m": "0.047839", "w_m": "0.0", "sender_diff_min": "0.0"})

    monkeypatch.setattr(B, "_MRD", str(tmp_path))
    rows = B.build_dorrough()
    row = rows[0]
    assert math.isclose(row["f_shared"], 1.0, abs_tol=1e-6)
    assert math.isclose(row["f_couple"], 1.0, abs_tol=1e-6)
    assert math.isclose(row["f_disp"], 1.0, abs_tol=1e-6)
    assert math.isclose(row["core"], 1.0, abs_tol=1e-6)
    assert row["g_sender"] == 0.0 and row["g_within"] == 0.0
    assert row["composite"] == 0.0   # the OLD guarded composite IS crushed to 0
    # ...but S_ste is NOT: it uses core (1.0) directly, unaffected by the guards.
    assert row["S_ste"] > 0.5


def test_build_herrmann_end_to_end_with_synthetic_csvs(monkeypatch, tmp_path):
    modelside = tmp_path / "phaseB-herrmann-modelside.csv"
    with open(modelside, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "rho_ap", "ap_vs_contribution", "ap_level",
                                          "cv_ap", "cv_frp", "n_ap_nonzero_pools"])
        w.writeheader()
        w.writerow({"model": "toy-model", "rho_ap": "0.6", "ap_vs_contribution": "-0.7",
                   "ap_level": "0.3", "cv_ap": "0.8", "cv_frp": "0.15", "n_ap_nonzero_pools": "14"})
    w_csv = tmp_path / "phaseD-herrmann-w.csv"
    with open(w_csv, "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=["model", "W", "n_pools"])
        cw.writeheader()
        cw.writerow({"model": "toy-model", "W": "0.7", "n_pools": "14"})
    refusal_csv = tmp_path / "phaseD-herrmann-refusal.csv"
    with open(refusal_csv, "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=["model", "n_p", "n_refused", "refusal_rate_p"])
        cw.writeheader()
        cw.writerow({"model": "toy-model", "n_p": "100", "n_refused": "1", "refusal_rate_p": "0.01"})

    monkeypatch.setattr(B, "_MRD", str(tmp_path))
    rows = B.build_herrmann()
    assert len(rows) == 1
    assert rows[0]["model"] == "toy-model"
    assert rows[0]["HDS_raw"] > 0.0
    assert rows[0]["W"] == 0.7
