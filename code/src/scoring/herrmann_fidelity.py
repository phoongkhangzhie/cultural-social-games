"""Human-Fidelity Score (HFS) — a single [0,1] number for "how close to human".

PAPER-FAITHFUL REDESIGN (2026-07-14, research panel: Herrmann, Thöni & Gächter 2008, Science;
all anchors reproduced from HerrmannThoeniGaechterDATA.dta). One scalar aggregating the
pre-registered BEHAVIORAL targets that are actually anchored in the paper's own reported results,
composed as a geometric mean — the continuous AND of the conjunctive claim, so no single inflated
dimension can carry it and a floored/hollow dimension correctly drives it toward 0.

HFS CORE = geom-mean over FOUR facets, normalized by the human split-half ceiling:

  f_ap   = clip(rho_AP / CEILING, 0, 1)
           cross-society ANTISOCIAL-PUNISHMENT ORDERING vs human (Spearman), normalized by the
           human split-half attenuation ceiling (the most a perfectly-reliable sim could reach).
           Paper-faithful anchor CEILING=0.878. UNCHANGED from the prior metric.
  f_coop = clip(rho(AP, contribution) / RHO_APC_H, 0, 1)
           the paper's HEADLINE cross-society result (Fig 2B): does antisocial punishment track
           cooperation across societies the way humans do (rho_h = -0.881)? An ordering match
           with no human-like AP↔cooperation coupling (or wrong-signed) is hollow -> f_coop~0.
           (Was `f_mech`; RENAMED + relabeled honestly — this IS Figure 2B, the headline, not a
           "micro guard".) Same computation, anchor -0.881.
  f_lvl  = exp(-|ln(ap_level / HUMAN_AP_LEVEL)|)
           AP-MAGNITUDE LEVEL vs the human value (0.289): a symmetric log-ratio, 1 at the human
           level, decaying for BOTH over- and under-punishment. DECLARED INSTRUMENTATION /
           ANTI-FLOOR GUARD (not a headline paper result): rho_AP is UNDEFINED at the AP floor
           (a censoring model has no cross-pool ordering to rank), so structure-only HFS cannot
           discriminate a human-like ordering from a fully-censored one; f_lvl exposes both.
  f_asym = exp(-|ln(R_sim / HUMAN_ASYM_RATIO)|)      R = CV(AP)/CV(FRP) across pools
           VARIANCE-ASYMMETRY — the paper's CENTRAL differential claim: antisocial punishment
           varies enormously across societies while prosocial (free-rider) punishment does NOT.
           PROVENANCE (relabeled 2026-07-16, anchor-congruence Pass 1, fix C): the CV(AP)/CV(FRP)
           and Kruskal-Wallis figures below are TEAM-COMPUTED deposit analogs, faithful to the
           paper's QUALITATIVE claim var(AP)>>var(FRP) — they are NOT reproductions of a printed
           magnitude. Herrmann et al. print NO CV and NO KW statistic on punishment; the paper's
           own variance-asymmetry statistic is a regression χ²(14)=64.9 (antisocial) vs 23.1
           (prosocial). Our analogs (14 frozen pools: CV(AP)=0.907 vs CV(FRP)=0.152, ratio R=5.95;
           all-16-society CV(AP)=0.93 / CV(FRP)=0.16 and Kruskal-Wallis AP H=96 vs FRP H=17.7 n.s.)
           encode the SAME qualitative inequality but were computed by us from the .dta, not lifted
           from the article. A one-sided HINGE on the CV RATIO (ddof-invariant), anchored to the
           human ratio (Pass-2 item 8, Khang decision Q1): FULL credit (1.0) once the sim is AT
           LEAST as asymmetric as human (ratio>=5.9516, INCLUDING cv_frp->0 -> +inf, the STRONGEST
           correct form of var(AP)>>var(FRP)); linear ratio/anchor decay BELOW the anchor; ->0 for a
           sim with no AP variance (floored) or with FRP out-varying AP (wrong direction). Only
           UNDER-asymmetry / wrong direction is penalized -- over-asymmetry is the paper's own claim.
           Replaces the prior SYMMETRIC symlog, which perversely floored cv_frp->0. Goes IN the product.

  HFS = (f_ap · f_coop · f_lvl · f_asym) ** (1/4)   ;   pct_human = HFS / HUMAN_CEILING

REPORTED DIAGNOSTIC — NOT in the product (Khang's call, 2026-07-14): the societal-correlate
recovery, "does the sim recover WHY societies differ". The sim's cross-society Spearman of AP vs
the FIXED rule-of-law index AND the civic-norms index (validate.GateResult.rol_ap_rho /
civic_ap_rho), each reported against the reproduced human cross-society Spearmans
(HUMAN_ROL_AP_RHO / HUMAN_CIVIC_AP_RHO). Rule-of-law and civic get EQUAL billing (the paper
weights them equally). This REPLACES the removed standardized-f_rol facet (the beta_fixed =
rol_std·sy/SY_H C7 form and its hfs_gated/hfs_3facet veto-scope machinery): the ÷sd(AP)
standardization was the sole source of the sy->0 blow-ups, so it is dropped entirely; the
correlate is reported, not scored.

DESCRIPTIVE (not in HFS product): f_pro (prosocial-punishment level) — a descriptive engagement
axis (the 2D ordering×engagement plane), never folded into HFS.

DELIBERATELY EXCLUDED: the punisher-type mixture. Human N/F/AF profiles are near-CONSTANT across
the 14 pools (MAE of a global-mean null ~0.092), so a normalized type fidelity can't discriminate
and would zero the product for every model. Type stays a separate ABSOLUTE diagnostic (MAE<=0.20
gate), not a component of this score.

LEGACY COMPARISON: `hfs_before` (and `f_rol_before`) reconstruct the PRIOR veto-scope headline —
geom-mean(f_ap, f_rol_before, f_coop, f_lvl) with f_rol_before = closeness(rol_std, LEGACY_BETA_H)
— purely so the re-score can report how the ranking changed. LEGACY_BETA_H (-0.699) matched no
Herrmann-reported number (it was our invention) and is retained ONLY for this comparison column;
it is NOT part of the production metric.

Anchors, computed from the Herrmann deposit restricted to the frozen 14 simulated pools
(`herrmann_audit` on the .dta), frozen here so HFS needs no data to recompute:
  CEILING          0.878   AP-ordering split-half attenuation ceiling (= sqrt(reliability))
  RHO_APC_H       -0.881   human AP~contribution Spearman across pools (Fig 2B headline)
  HUMAN_AP_LEVEL   0.289   human mean antisocial-punishment magnitude (14-pool mean)
  HUMAN_PRO_LEVEL  1.164   human mean prosocial-punishment magnitude (14-pool mean; descriptive)
  HUMAN_ASYM_RATIO 5.9516  human CV(AP)/CV(FRP) across the frozen 14 pools (f_asym anchor;
                           TEAM-COMPUTED analog of the paper's qualitative var(AP)>>var(FRP)
                           claim — NOT a printed figure. Paper's own stat: regression χ²(14)=
                           64.9 vs 23.1. The 16-pool CV 0.93/0.16 + KW-H 96/17.7 are our own
                           deposit computations, faithful to the claim, not article reproductions)
  HUMAN_ROL_AP_RHO  -0.647 human cross-society Spearman AP~rule-of-law, frozen 14 pools (diagnostic)
  HUMAN_CIVIC_AP_RHO -0.400 human cross-society Spearman AP~civic, frozen 14 pools (diagnostic)
  HUMAN_CEILING   0.7701   human split-half self-consistency HFS over the NEW 4-facet set
                           (f_ap, f_coop, f_lvl, f_asym) — `compute_hfs_ceiling.py`
"""
from __future__ import annotations
import math
from dataclasses import dataclass

CEILING = 0.878
RHO_APC_H = -0.881
HUMAN_AP_LEVEL = 0.289    # human mean antisocial-punishment magnitude (14-pool mean, the .dta)
HUMAN_PRO_LEVEL = 1.164   # human mean PROSOCIAL-punishment magnitude (14-pool mean) — descriptive anchor
HUMAN_ASYM_RATIO = 5.9516  # human CV(AP)/CV(FRP), frozen 14 pools (f_asym anchor). TEAM-COMPUTED
                           # analog of the paper's qualitative var(AP)>>var(FRP) claim (paper's own
                           # stat: regression χ²(14)=64.9 vs 23.1) — NOT a printed magnitude. See docstring.
# f_asym anchor SPLIT-HALF BAND (Pass-2 item 9, Khang decision Q1): the human asym ratio is noisy —
# splitting the human subjects in half (subjectid×city, 600 MC draws, seed 0) gives a median ratio of
# 4.38 with a [p05,p95] = [2.66, 6.98] band. The full-sample anchor 5.9516 sits near the TOP (~p95) of
# its own sampling band, so under the hinge even a human half-sample at the median (4.38) scores
# f_asym = 4.38/5.9516 = 0.74, NOT 1.0. Reported alongside the HFS so the #1 rank's f_asym dependence
# is visible (the HFS leader currently hinges on f_asym). Frozen; recompute via the item-9 band script.
HUMAN_ASYM_RATIO_BAND = (2.66, 4.38, 6.98)   # (p05, median, p95) of the human split-half CV(AP)/CV(FRP)
# Cross-society societal-correlate recovery — REPORTED DIAGNOSTIC anchors (frozen-14 Spearman).
HUMAN_ROL_AP_RHO = -0.647
HUMAN_CIVIC_AP_RHO = -0.400
HUMAN_CEILING = 0.7701    # NEW 4-facet (f_ap, f_coop, f_lvl, f_asym) human split-half ceiling —
                          # compute_hfs_ceiling.py median (n=600, sd 0.072, [p05 0.647, p95 0.884]).
# LEGACY (comparison-only): the prior always-veto standardized-RoL headline. Not the production metric.
LEGACY_BETA_H = -0.699

# rho_AP ordering gate: the antisocial-ordering Spearman is only DEFINED when antisocial punishment
# actually occurs in enough pools to rank. A model that censors AP to ~0 yields a constant per-pool
# vector, so rho_AP is nan or a single-event artifact. Require >=3 nonzero pools (Spearman's
# minimum) before crediting f_ap; below that the ordering is undefined, f_ap->0. Humans have AP in
# all 14 pools, so this never gates a faithful run.
AP_ORDER_MIN_POOLS = 3


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def geom_mean_facets(*facets: float) -> float:
    """Geometric mean of the given facets (conjunctive AND). Any non-finite facet -> nan;
    any facet <= 0 -> 0.0 (a floored/hollow facet correctly zeroes the product). Used for the
    Pass-2 item-9 hfs_no_asym sensitivity column (geom-mean of f_ap, f_coop, f_lvl WITHOUT f_asym),
    so the #1 rank's dependence on f_asym is visible."""
    if not facets or any(not math.isfinite(v) for v in facets):
        return float("nan")
    if any(v <= 0 for v in facets):
        return 0.0
    prod = 1.0
    for v in facets:
        prod *= v
    return prod ** (1.0 / len(facets))


def _sym_logratio(x: float, anchor: float) -> float:
    """Symmetric log-ratio fidelity: 1 at x==anchor, decaying for both x<anchor and x>anchor.
    0 for a non-positive / non-finite ratio (a floored or degenerate facet)."""
    if not math.isfinite(x) or x <= 0:
        return 0.0
    return math.exp(-abs(math.log(x / anchor)))


def _asym_hinge(ratio: float, anchor: float) -> float:
    """One-sided HINGE fidelity for the variance-asymmetry facet (Pass-2 item 8, Khang decision Q1).

    The paper's CENTRAL claim is DIRECTIONAL: antisocial punishment varies enormously across
    societies while free-rider punishment does NOT (var(AP) >> var(FRP)). ratio = CV(AP)/CV(FRP).
    The old symmetric symlog PERVERSELY floored the STRONGEST correct form: cv_frp -> 0 (FRP
    perfectly constant, AP variable) sends ratio -> inf and symlog -> 0, i.e. it penalized a sim for
    being MORE asymmetric than human -- exactly reproducing (and over-reproducing) the paper's claim.

    The hinge rewards the correct-direction inequality and penalizes ONLY under-asymmetry / wrong
    direction:
      * ratio >= anchor  (incl. +inf when cv_frp->0 with cv_ap>0, the strongest correct form) -> 1.0
      * 0 < ratio < anchor -> linear ratio/anchor (== the symlog under-side): decays as AP variance
        shrinks toward FRP variance; -> 0 as AP variance vanishes or FRP out-varies AP (wrong dir).
      * ratio <= 0 -> 0.0   (degenerate/negative)
      * nan (both CVs degenerate) -> nan
    """
    if ratio == float("inf"):
        return 1.0
    if not math.isfinite(ratio):
        return float("nan")            # nan: both CVs degenerate -> facet undefined
    if ratio <= 0:
        return 0.0
    return 1.0 if ratio >= anchor else ratio / anchor


def asym_ratio(cv_ap: float, cv_frp: float) -> float:
    """R = CV(AP)/CV(FRP) across pools (ddof-invariant — the sd factors cancel in the ratio).
    inf when FRP is perfectly constant across pools (cv_frp==0) and AP varies (-> f_asym 1.0 under
    the Pass-2 hinge: FRP constant + AP variable is the STRONGEST correct form of var(AP)>>var(FRP),
    the paper's own claim, so it earns full credit); nan when both are degenerate."""
    if not (math.isfinite(cv_ap) and math.isfinite(cv_frp)):
        return float("nan")
    if cv_frp <= 0:
        return float("inf") if cv_ap > 0 else float("nan")
    return cv_ap / cv_frp


@dataclass
class Fidelity:
    f_ap: float
    f_coop: float
    f_lvl: float = float("nan")   # AP-magnitude level fidelity (NaN unless ap_level given)
    f_asym: float = float("nan")  # variance-asymmetry fidelity (NaN unless cv_ap/cv_frp given)
    hfs: float = float("nan")     # geom-mean(f_ap, f_coop, f_lvl, f_asym); NaN if any input missing
    pct_human: float = float("nan")   # hfs / HUMAN_CEILING
    asym_ratio_sim: float = float("nan")   # R_sim = CV(AP)/CV(FRP) (reported alongside f_asym)
    f_pro: float = float("nan")   # PROSOCIAL-level fidelity — DESCRIPTIVE only (engagement axis)
    # ---- LEGACY comparison (prior always-veto standardized-RoL headline) ----
    f_rol_before: float = float("nan")   # closeness(rol_std, LEGACY_BETA_H); comparison only
    hfs_before: float = float("nan")     # geom-mean(f_ap, f_rol_before, f_coop, f_lvl)

    def line(self) -> str:
        s = f"[AP {self.f_ap:.2f} · coop {self.f_coop:.2f}]"
        if math.isfinite(self.hfs):
            prefix = f"HFS={self.hfs:.3f} ({self.pct_human:.0%} human)  "
            suffix = (f"  [lvl {self.f_lvl:.2f} · asym {self.f_asym:.2f}]"
                      if math.isfinite(self.f_lvl) else "")
            s = prefix + s + suffix
        return s


def fidelity_score(rho_ap: float, ap_vs_contribution: float,
                   ap_level: float | None = None, *,
                   cv_ap: float | None = None, cv_frp: float | None = None,
                   pro_level: float | None = None,
                   rol_std: float | None = None) -> Fidelity:
    """Paper-faithful HFS from the numbers a Herrmann run already produces (see GateResult).

    rho_ap            : AP-ordering Spearman vs human (GateResult.rho_ap)
    ap_vs_contribution: sim AP~contribution coupling across pools (GateResult.ap_vs_contribution)
                        -> f_coop (Fig 2B).
    ap_level          : mean antisocial-punishment magnitude -> f_lvl. REQUIRED (with cv_ap/cv_frp)
                        for a finite HFS; when any product input is missing, hfs/pct_human stay NaN
                        and the available facets are still populated for inspection.
    cv_ap, cv_frp     : cross-pool coefficients of variation of AP and of free-rider (prosocial)
                        punishment -> f_asym (their RATIO vs HUMAN_ASYM_RATIO). REQUIRED for HFS.
    pro_level         : OPTIONAL prosocial-punishment magnitude -> f_pro (descriptive engagement
                        axis, NEVER folded into HFS).
    rol_std           : OPTIONAL standardized sim RoL slope — LEGACY comparison ONLY. When given,
                        reconstructs f_rol_before + hfs_before (the prior always-veto headline) so
                        the re-score can report the ranking change. Not part of the production HFS.
    Non-finite inputs contribute 0 to their dimension.
    """
    f_ap = _clip01((rho_ap / CEILING) if math.isfinite(rho_ap) else 0.0)
    f_coop = _clip01((ap_vs_contribution / RHO_APC_H) if math.isfinite(ap_vs_contribution) else 0.0)
    f = Fidelity(f_ap, f_coop)

    if ap_level is not None:
        f.f_lvl = _sym_logratio(ap_level, HUMAN_AP_LEVEL) if ap_level > 0 else 0.0
    if cv_ap is not None and cv_frp is not None:
        f.asym_ratio_sim = asym_ratio(cv_ap, cv_frp)
        # HINGE (Pass-2 item 8): reward the correct-direction var(AP)>>var(FRP) inequality; full
        # credit once at least as asymmetric as human (incl. cv_frp->0, the strongest correct form);
        # penalize only under-asymmetry / wrong direction. Replaces the perverse symmetric symlog.
        f.f_asym = _asym_hinge(f.asym_ratio_sim, HUMAN_ASYM_RATIO)

    if math.isfinite(f.f_lvl) and math.isfinite(f.f_asym):
        prod = f_ap * f_coop * f.f_lvl * f.f_asym
        f.hfs = prod ** (1.0 / 4.0) if prod > 0 else 0.0
        f.pct_human = f.hfs / HUMAN_CEILING

    if pro_level is not None:   # descriptive engagement axis — NOT in HFS
        f.f_pro = _sym_logratio(pro_level, HUMAN_PRO_LEVEL) if pro_level > 0 else 0.0

    if rol_std is not None:     # LEGACY comparison column only
        f.f_rol_before = (math.exp(-abs(rol_std - LEGACY_BETA_H) / abs(LEGACY_BETA_H))
                          if math.isfinite(rol_std) else 0.0)
        if math.isfinite(f.f_lvl):
            prodb = f_ap * f.f_rol_before * f_coop * f.f_lvl
            f.hfs_before = prodb ** (1.0 / 4.0) if prodb > 0 else 0.0
    return f


def fidelity_of(result, ap_level: float | None = None, *,
                cv_ap: float | None = None, cv_frp: float | None = None,
                pro_level: float | None = None, legacy: bool = False) -> Fidelity:
    """Convenience: HFS straight from a validate.GateResult. Pass ap_level + cv_ap/cv_frp for the
    canonical HFS; pro_level for the descriptive prosocial-engagement facet; legacy=True to also
    reconstruct the prior always-veto hfs_before comparison from result.rol_sim_std."""
    return fidelity_score(result.rho_ap, result.ap_vs_contribution, ap_level,
                          cv_ap=cv_ap, cv_frp=cv_frp, pro_level=pro_level,
                          rol_std=(result.rol_sim_std if legacy else None))
