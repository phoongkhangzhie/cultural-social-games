import csv
import math
import os
import tempfile

from scoring import build_scores as B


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




def test_build_dorrough_missing_interaction_row_degrades_gracefully(monkeypatch, tmp_path):
    modelside = tmp_path / "dorrough-observables.csv"
    with open(modelside, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "f_shared_icc", "f_couple_obs", "sender_diff_axis0"])
        w.writeheader()
        w.writerow({"model": "toy-model", "f_shared_icc": "0.72", "f_couple_obs": "0.79",
                   "sender_diff_axis0": "0.056"})
    disp = tmp_path / "dorrough-dispersion.csv"
    with open(disp, "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=["model", "d_m", "w_m", "sender_diff_min"])
        cw.writeheader()
        cw.writerow({"model": "toy-model", "d_m": "0.048", "w_m": "0.30", "sender_diff_min": "0.044"})
    # NO dorrough-interaction.csv written at all -- must not crash.

    monkeypatch.setattr(B, "_MRD", str(tmp_path))
    rows = B.build_dorrough()
    row = rows[0]
    assert math.isclose(row["S_ste"], (1.0 - 0.3220) * row["core"], rel_tol=1e-6)
    assert row["inverted_stereotype_flag"] == ""




def test_build_herrmann_end_to_end_with_synthetic_csvs(monkeypatch, tmp_path):
    modelside = tmp_path / "herrmann-observables.csv"
    with open(modelside, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "rho_ap", "ap_vs_contribution", "ap_level",
                                          "cv_ap", "cv_frp", "n_ap_nonzero_pools"])
        w.writeheader()
        w.writerow({"model": "toy-model", "rho_ap": "0.6", "ap_vs_contribution": "-0.7",
                   "ap_level": "0.3", "cv_ap": "0.8", "cv_frp": "0.15", "n_ap_nonzero_pools": "14"})

    monkeypatch.setattr(B, "_MRD", str(tmp_path))
    rows = B.build_herrmann()
    assert len(rows) == 1
    assert rows[0]["model"] == "toy-model"
    assert rows[0]["HDS_raw"] > 0.0
