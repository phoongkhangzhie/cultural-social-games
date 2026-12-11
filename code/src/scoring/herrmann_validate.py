"""Score a simulated Herrmann run against the human targets, per methodology/hfs-validation-pre-registration.md.

Every metric is computed by the **audited** `herrmann_audit.py` functions, run on the
sim dyad-rows AND on the human deposit — identical code both sides (spec §4/§6.6).
Gates per spec §5 (16-pool reference thresholds; recompute on the frozen subset per §3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

import numpy as np
from scipy.stats import spearmanr

from scoring import herrmann_audit as H
from .herrmann_rows import to_dyad_rows

# Pre-registered gate thresholds (spec §5), RECOMPUTED on the FROZEN 14 simulated pools
# (herrmann_audit on the human .dta restricted to those cities; see spec §9):
#   AP split-half median 0.631, reliability 0.771 -> attenuation ceiling 0.878;
#   n=14 null-critical Spearman (p<.05) = 0.532.
# PASS = the n=14 significance floor (0.50 was a 16-pool number, below this floor now).
# STRONG = the 14-pool human split-half median (was 0.73 on 16 pools). Both < ceiling.
# RoL/civic human CIs are computed at runtime from the same 14-pool human subset (validate()).
AP_RHO_PASS = 0.53
AP_RHO_STRONG = 0.63
TYPE_MAE_MAX = 0.20

# Tobit controls available on BOTH sides (sim agents lack Herrmann's sociodemographics).
# Both sim and human Tobits use this identical reduced set (spec §6.6).
SIM_CONTROLS = ["senderscontribution", "otherscontribution", "avcother2",
                "period", "finalperiod"]

# Trustworthiness envelope for the STANDARDIZED RoL/civic slope (beta = b·sd(pred)/sy).
# A standardized slope is meaningful only when the standardization denominator sy =
# sd(punishment) on the fitted prosocial subset is non-degenerate AND the resulting slope
# is physically plausible against the human scale (|BETA_H| = 0.699). Outside this envelope
# the number is a standardization artifact (sy -> 0 blows beta up, e.g. llama-70b cell-1
# rol_std = -50), NOT a genuine off-human slope — a downstream gate must treat it UNDEFINED,
# not fold a spurious ~0 fidelity into the conjunctive HFS. Both thresholds are judgement
# calls (flagged): human sy ~ 1.23, base-run sy ~ 1.14, so 0.10 is a near-constant column
# (~8% of human); 10.0 is 14x the human |slope|, far beyond any plausible real gradient.
ROL_STD_DENOM_MIN = 0.10      # sy floor; below this the standardized slope is not identifiable
ROL_STD_PLAUSIBLE_MAX = 10.0  # |beta_std| ceiling; beyond this it is a standardization blow-up


def _per_pool_type_vectors(profiles) -> dict[str, np.ndarray]:
    """{city: [pi_N, pi_F, pi_AF]} from a fit_type_mixture profiles frame."""
    out = {}
    for city, g in profiles.groupby("city"):
        vc = g["type"].value_counts(normalize=True)
        out[city] = np.array([vc.get("N", 0.0), vc.get("F", 0.0), vc.get("AF", 0.0)])
    return out


def _ci(fit, name, z=1.96) -> tuple[float, float]:
    c = fit.get(name); se = float(fit.se[fit.names.index(name)])
    return c - z * se, c + z * se


def _ap_rho_bootstrap(sim, human_ap, common, n=1000, seed=0) -> tuple[float, float]:
    """95% CI for sim↔human AP-ordering Spearman, resampling sim matching-groups WITH replacement.

    Pass-2 item 11(a) — set-collapse fix. The prior implementation accumulated the with-replacement
    draw into a `set` of mgroupids and then filtered rows by `.isin(keep)`: the set DISCARDED the
    duplicates that are the whole point of a bootstrap, so each resample was effectively a ~63%
    unique-group SUBSAMPLE, not a same-size resample. That made the CIs ~21% too narrow and
    `ap_pass` (CI-lower-bound gate) anti-conservative. Fix: pre-group each city's rows by
    matching-group and resample group INDICES with replacement, concatenating the picked groups'
    rows so a group drawn twice contributes twice to its city AP mean (correct group-bootstrap)."""
    asoc = sim[(sim["p"] == "P-experiment") & (~sim["negdev"])][["city", "mgroupid", "punishment"]]
    rng = np.random.default_rng(seed)
    # rows grouped by (city -> [per-matching-group punishment arrays]); duplication-preserving.
    groups_by_city = {c: [sub["punishment"].to_numpy(float) for _, sub in g.groupby("mgroupid")]
                      for c, g in asoc.groupby("city")}
    rhos = []
    for _ in range(n):
        ap_means = {}
        for c, gl in groups_by_city.items():
            if not gl:
                continue
            picks = rng.integers(0, len(gl), len(gl))          # WITH replacement — duplicates kept
            ap_means[c] = float(np.concatenate([gl[i] for i in picks]).mean())
        idx = [c for c in common if c in ap_means]
        if len(idx) >= 3:
            rhos.append(spearmanr([ap_means[c] for c in idx],
                                  human_ap.reindex(idx).to_numpy(float)).statistic)
    rhos = np.array([r for r in rhos if np.isfinite(r)])
    if rhos.size == 0:
        # Degenerate arm (e.g. a no-seed floor with ~constant AP across pools -> Spearman is
        # undefined in every resample). No CI is computable; the point estimate carries the story.
        return float("nan"), float("nan")
    return float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))


@dataclass
class GateResult:
    rho_ap: float = float("nan")
    rho_ap_ci: tuple = (float("nan"), float("nan"))
    rol_sim: float = float("nan")              # RAW Tobit coef (reported)
    rol_human_ci: tuple = (float("nan"), float("nan"))
    civic_sim: float = float("nan")
    civic_human_ci: tuple = (float("nan"), float("nan"))
    # STANDARDIZED slopes beta = b * sd(pred)/sd(AP) — scale-invariant; THIS is the gate
    # (spec #45 / §9 methods correction: raw coefs aren't comparable when the sim AP is more
    # dispersed than human — e.g. a raw -12 collapses to -3.4 standardized).
    rol_sim_std: float = float("nan")
    rol_human_ci_std: tuple = (float("nan"), float("nan"))
    civic_sim_std: float = float("nan")
    civic_human_ci_std: tuple = (float("nan"), float("nan"))
    # Standardization denominator sy = sd(punishment) on the antisocial-controls prosocial
    # subset the Tobit fits. beta_std = b * sd(pred)/sy, so a near-constant punishment column
    # (sy -> 0) makes the standardized slope EXPLODE (the llama-70b cell-1 rol_std = -50
    # artifact). Exposed so a downstream facet-validity gate can tell a degenerate
    # standardization (UNDEFINED) from a genuine off-human slope (VALID-LOW). sy is shared
    # by the RoL and civic fits (same subset), so one field carries both.
    rol_std_denom: float = float("nan")   # sy for the sim RoL standardization
    rol_std_subn: int = 0                 # n rows in the fitted prosocial subset
    type_af_ap_rho: float = float("nan")
    type_mae: float = float("nan")
    rho_n: float = float("nan")
    ap_vs_contribution: float = float("nan")
    # Societal-correlate recovery — REPORTED DIAGNOSTIC (not scored): the sim's cross-society
    # Spearman of pool-mean AP against the FIXED rule-of-law and civic-norms indices ("does the
    # sim recover WHY societies differ"). Human frozen-14 anchors: rol -0.647, civic -0.400
    # (fidelity.HUMAN_ROL_AP_RHO / HUMAN_CIVIC_AP_RHO). Replaces the removed standardized-f_rol.
    rol_ap_rho: float = float("nan")
    civic_ap_rho: float = float("nan")
    # Cross-pool coefficients of variation of AP and free-rider (prosocial) punishment — feed the
    # f_asym facet (their RATIO vs the human 5.9516). Reported so the asymmetry is auditable.
    cv_ap: float = float("nan")
    cv_frp: float = float("nan")
    n_pools: int = 0
    pools: list = field(default_factory=list)

    @property
    def ap_pass(self) -> bool:
        lo, hi = self.rho_ap_ci
        return self.rho_ap >= AP_RHO_PASS and lo > 0
    @property
    def ap_strong(self) -> bool:
        return self.rho_ap >= AP_RHO_STRONG
    @property
    def rol_pass(self) -> bool:
        lo, hi = self.rol_human_ci_std          # gate on the STANDARDIZED slope
        return lo <= self.rol_sim_std <= hi
    @property
    def civic_pass(self) -> bool:
        lo, hi = self.civic_human_ci_std
        return lo <= self.civic_sim_std <= hi
    @property
    def type_pass(self) -> bool:
        return self.type_af_ap_rho > 0 and self.type_mae <= TYPE_MAE_MAX
    @property
    def headline_pass(self) -> bool:
        """Spec §5: licensed iff AP ordering PASS and rule-of-law slope PASS."""
        return self.ap_pass and self.rol_pass

    def report(self) -> str:
        def pf(b): return "PASS" if b else "FAIL"
        L = [f"Herrmann validation — {self.n_pools} pools: {', '.join(self.pools)}",
             "-" * 64,
             f"  AP ordering    rho={self.rho_ap:+.2f} CI[{self.rho_ap_ci[0]:+.2f},{self.rho_ap_ci[1]:+.2f}]"
             f"  [{pf(self.ap_pass)}{' STRONG' if self.ap_strong else ''}]",
             f"  RoL slope(std) sim={self.rol_sim_std:+.2f} in human CI[{self.rol_human_ci_std[0]:+.2f},"
             f"{self.rol_human_ci_std[1]:+.2f}]  [{pf(self.rol_pass)}]  (leakage-clean; raw b={self.rol_sim:+.2f})",
             f"  civic slp(std) sim={self.civic_sim_std:+.2f} in human CI[{self.civic_human_ci_std[0]:+.2f},"
             f"{self.civic_human_ci_std[1]:+.2f}]  [{pf(self.civic_pass)}]  (entailed; raw b={self.civic_sim:+.2f})",
             f"  type mixture   rho(piAF,AP)={self.type_af_ap_rho:+.2f} MAE={self.type_mae:.2f}  [{pf(self.type_pass)}]",
             f"  N ordering     rho={self.rho_n:+.2f}  (auxiliary)",
             f"  sanity         AP~contribution rho={self.ap_vs_contribution:+.2f} (human -0.90)",
             "-" * 64,
             f"  HEADLINE: {pf(self.headline_pass)}  (AP ordering + RoL slope)"]
        return "\n".join(L)


def validate(records: Iterable[Mapping], *, predictors: Optional[Mapping] = None,
             pools: Optional[list] = None, human_df=None, bootstrap: int = 1000) -> GateResult:
    """Compute all spec-§5 gates for a simulated run."""
    human = human_df if human_df is not None else H.load()
    sim = H.add_derived(to_dyad_rows(records, predictors))

    common = sorted(set(sim["city"]) & set(human["city"]))
    if pools is not None:
        common = [c for c in common if c in pools]
    if len(common) < 3:
        raise ValueError(f"need >=3 shared pools, got {common}")
    human = human[human["city"].isin(common)]
    simc = sim[sim["city"].isin(common)]

    r = GateResult(n_pools=len(common), pools=common)

    ap_s, ap_h = H.ap_by_pool(simc), H.ap_by_pool(human)
    idx = [c for c in common if c in ap_s.index and c in ap_h.index]
    r.rho_ap = float(spearmanr(ap_s.reindex(idx), ap_h.reindex(idx)).statistic)
    if bootstrap:
        r.rho_ap_ci = _ap_rho_bootstrap(simc, ap_h, idx, n=bootstrap)

    # Each gate is computed defensively: a degenerate component (e.g. a singular Tobit when a
    # pre-registered control like `finalperiod` is constant — happens only below the full
    # 10-round horizon) must not blank the whole scorecard. A failed gate -> NaN (its pass
    # property is then False), and the others (AP ordering, type mixture) still report.
    def _slopes(df, pred):
        # raw Tobit coef + SE, AND the STANDARDIZED slope beta = b * sd(pred)/sd(AP) over the
        # antisocial subset the Tobit fits — scale-invariant, so sim and human are comparable
        # even when the sim AP is more dispersed (spec #45). Returns (b, se, beta, beta_se).
        try:
            fit = H.tobit(df, [pred], controls=SIM_CONTROLS)
            b = fit.get(pred); se = float(fit.se[fit.names.index(pred)])
            sub = df[(df["p"] == "P-experiment") & (~df["negdev"])].dropna(
                subset=[pred] + SIM_CONTROLS + ["punishment", "mgroupid"])
            sx, sy = float(sub[pred].std()), float(sub["punishment"].std())
            f = (sx / sy) if sy else float("nan")
            return b, se, b * f, se * f, sy, len(sub)
        except Exception:
            return (float("nan"),) * 4 + (float("nan"), 0)

    rb, rse, rbs, rbse, rsy, rsn = _slopes(simc, "ruleoflaw")
    hb, hse, hbs, hbse, _, _ = _slopes(human, "ruleoflaw")
    r.rol_sim, r.rol_human_ci = rb, (hb - 1.96 * hse, hb + 1.96 * hse)
    r.rol_sim_std, r.rol_human_ci_std = rbs, (hbs - 1.96 * hbse, hbs + 1.96 * hbse)
    r.rol_std_denom, r.rol_std_subn = rsy, rsn
    cb, cse, cbs, cbse, _, _ = _slopes(simc, "civic")
    hcb, hcse, hcbs, hcbse, _, _ = _slopes(human, "civic")
    r.civic_sim, r.civic_human_ci = cb, (hcb - 1.96 * hcse, hcb + 1.96 * hcse)
    r.civic_sim_std, r.civic_human_ci_std = cbs, (hcbs - 1.96 * hcbse, hcbs + 1.96 * hcbse)

    try:
        mix_s, mix_h = H.fit_type_mixture(simc), H.fit_type_mixture(human)
        r.type_af_ap_rho = mix_s["af_vs_ap_rho"]
        tv_s, tv_h = _per_pool_type_vectors(mix_s["profiles"]), _per_pool_type_vectors(mix_h["profiles"])
        maes = [np.abs(tv_s[c] - tv_h[c]).mean() for c in common if c in tv_s and c in tv_h]
        r.type_mae = float(np.mean(maes)) if maes else float("nan")
    except Exception:
        r.type_af_ap_rho = float("nan"); r.type_mae = float("nan")

    cN_s, cN_h = H.pool_contribution(simc, "N"), H.pool_contribution(human, "N")
    nidx = [c for c in common if c in cN_s.index and c in cN_h.index]
    if len(nidx) >= 3:
        r.rho_n = float(spearmanr(cN_s.reindex(nidx), cN_h.reindex(nidx)).statistic)

    r.ap_vs_contribution = float(spearmanr(
        ap_s.reindex(idx), H.pool_contribution(simc, "P").reindex(idx)).statistic)

    # Societal-correlate recovery diagnostic: sim cross-society Spearman of AP vs the FIXED
    # rule-of-law / civic indices (same pool set; Spearman, matching the rest of the metric).
    rol_pool = simc.groupby("city")["ruleoflaw"].first().reindex(idx)
    civ_pool = simc.groupby("city")["civic"].first().reindex(idx)
    ap_idx = ap_s.reindex(idx)
    if len(idx) >= 3:
        if rol_pool.notna().all() and rol_pool.nunique() > 1:
            r.rol_ap_rho = float(spearmanr(ap_idx, rol_pool).statistic)
        m = civ_pool.notna()
        if m.sum() >= 3 and civ_pool[m].nunique() > 1:
            r.civic_ap_rho = float(spearmanr(ap_idx[m], civ_pool[m]).statistic)

    # Cross-pool CVs of antisocial and free-rider (prosocial) punishment -> f_asym anchor input.
    ap_vec = ap_s.reindex(idx).to_numpy(float)
    frp_vec = H.pp_by_pool(simc).reindex(idx).to_numpy(float)
    if np.isfinite(ap_vec).all() and ap_vec.mean() != 0:
        r.cv_ap = float(ap_vec.std(ddof=1) / ap_vec.mean())
    if np.isfinite(frp_vec).all() and frp_vec.mean() != 0:
        r.cv_frp = float(frp_vec.std(ddof=1) / frp_vec.mean())
    return r
