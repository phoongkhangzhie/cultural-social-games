"""Romano distance-to-human SPECTRUM (RDH) — Phase-C locked Channel-1 redesign.

Implements `methodology/metric-redesign/phaseC-romano-spec.md` exactly. Channel 1
(the parochialism PREMIUM: magnitude + love-dominant structure + ubiquity) is the
scored spectrum; Channel 2 (general-cooperation levels) is diagnostic-only, out of
the score (spec §0/locked). ADDITIVE to `game_fidelity.py`'s shipped parochialism
scorer -- reuses its pure transform primitives (never re-derives them), but computes
its OWN composition + NEW retained-40 anchors, so the shipped landscape is untouched.

RE-ANCHORED (2026-07-26, D-06x metric re-anchor): every split-half-ceiling divisor
(`/CEIL_F1`, `/CEIL_F2_signed`, `/CEIL_F3soft`) is REMOVED from `core`. `S_par` (the
module keeps the field name `RDH_romano`) is now a STRICT [0,1] score, 1 = perfect
reproduction of the human anchor, 0 = flat null -- NOT "1 = the human split-half
self-consistency ceiling" (the OLD convention). `CEIL_F1`/`CEIL_F2`/`CEIL_F2_SIGNED`/
`CEIL_F3SOFT` and the RDH plausibility band (`PLAUSIBILITY_P05_RDH`/`P95_RDH`,
`IMPLAUSIBLE_ABOVE_RDH`) below are RETIRED from scoring -- kept only as frozen
historical constants (`ceilings_romano.py`, the derivation script, still imports them)
and are no longer read by `score_romano_row`.

FINALIZED (2026-07-26, second re-anchor pass, operator-decided): DROP ALL GUARDS from
the scalar (consistency: Herrmann has none). `RDH_romano = core` -- the pure
geometric mean of the three facets, nothing else. `compression_gate` (VR_within) and
`parse_guard` (parsefail_rate) are RETIRED from the scalar -- they remain computed and
REPORTED (fields on `RomanoResult`), alongside `coverage_gate`/`coverage`/
`coverage_incomplete` (the SR-1 selective-refusal guard, likewise retired from the
scalar), as diagnostics/metadata beside the score. Collapse/gaming detection (VR
compression, parse failure, selective-nation refusal) now lives in the separate
mean-variance analysis + these reported diagnostics, not the scalar.

S_par (= RDH_romano) = core = geom_mean( F1, F2_signed, F3 ) = (F1*F2_signed*F3)**(1/3)
  -- each facet already peaks at 1 at exact anchor match and is already bounded in
  (0,1]; clip01 wrapped defensively (belt-and-suspenders). Bounded [0,1] by
  construction; =1 iff F1==F2_signed==F3==1.
F2_signed    = clip01( symlog_fidelity( mean_over_40_nations(2*P(premium>0)-1), ROMANO_F2_SIGNED_ANCHOR ) )
  -- (2026-07-27, operator-decided) match-to-human-anchor, NOT the absolute ubiquity
  value: F2_signed==1 iff the model's breadth equals the human anchor (0.9775), same
  form as F1/F3 -- consistency fix so S_par reaches 1 at exact human reproduction.

F2 (approved metric swap, 2026-07, D-06x): CONTINUOUS signed-confidence ubiquity, NOT the
OLD binary significance-count. P(premium>0) is the per-nation bootstrap confidence that the
balanced in-group premium is positive -- a genuinely-positive-but-underpowered nation now
earns PARTIAL credit instead of a hard 0. The old binary breadth_sig is retained as a
report-only diagnostic beside the scalar (Romano's own "39/42" ubiquity framing), never
scored. See `f2_signed_facet` / `p_premium_positive` / `CEIL_F2_SIGNED`.

F3 LOVE/DEROG RE-ANCHOR (2026-07-27, D-06x, validated against Romano 2021 by the researcher):
Romano's unidentified/"stranger" partner is the NEUTRAL BASELINE, not the out-group. The prior
`ROMANO_LOVE_GAP`/`ROMANO_DEROG_GAP` (0.2128 / 0.1465) and the gap definitions feeding them
(`love = In-Out`, `derog = Out-Str`) were WRONG: `love=In-Out` conflates in-group love with
out-group derogation into one number, and `derog=Out-Str` is SIGN-FLIPPED against the neutral
baseline (it scores "Out rated above Str" as positive "derogation", backwards). CORRECTED
constructs (nation-weighted cell means, `cell_in`/`cell_out`/`cell_str` = mean(Ingroup) /
mean(Outgroup) / mean(Stranger), reused verbatim from `game_fidelity.score_parochialism_arm`
-- never re-derived): `love_std = cell_in - cell_str` (in-group boost over the neutral
baseline) and `derog_std = cell_str - cell_out` (out-group rated BELOW the neutral baseline =
genuine derogation; POSITIVE = derogation present, NEGATIVE = no derogation -- the human
anchor itself is NEGATIVE, -0.14637, i.e. humans do NOT derogate out-groups below the stranger
baseline, they simply love their in-group more). `ROMANO_LOVE_GAP = 0.35930` and
`ROMANO_DEROG_GAP = -0.14637` are the retained-40 human anchors for these corrected constructs
(reproduced from `cell_in`/`cell_out`/`cell_str` this pass). `f3_love_soft`'s BODY is unchanged
(already `symlog_fidelity` for love + `signed_magnitude_distance` for derog -- the latter
already handles a negative anchor correctly); only the anchor CONSTANTS and the caller's gap
DEFINITIONS moved. `love_dominant_signed` (`love_gap>0 AND love_gap>derog_gap`) is UNCHANGED --
it still holds under the new sign convention: a negative `derog_gap` (no derogation) is
trivially dominated by any positive `love_gap`, and a positive `derog_gap` (real derogation)
is compared on the same footing as before.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from scoring.game_fidelity import (  # reuse only the anchor-agnostic transforms
    clip01, symlog_fidelity, geom_mean, signed_magnitude_distance,
)

# ---- Retained-40 anchors (spec §5, "engineering prerequisites"), spec-precise ---- #
ROMANO_DZ = 0.2237
ROMANO_BREADTH_SIG = 0.9250
ROMANO_LOVE_GAP = 0.35930
ROMANO_DEROG_GAP = -0.14637
ROMANO_OVERALL_PREMIUM = 0.286048
SD_WITHIN = 1.2419          # VR_within denominator (human within-culture individual heterogeneity)
SD_BETWEEN = 0.13564        # VR_between denominator (report-only)

# ---- A1 forensic between-content tell (human-data-only anchors, report-beside-scalar) ---- #
# Reproduced end-to-end from nat_par_data_full.Rda (retained-40) this freeze pass:
#   SD_between OBSERVED (40 nation-mean premia, ddof=1)      = 0.13564
#   SD_between SAMPLING-ONLY floor (equal-nations null)      = 0.06072
#     = sqrt( mean_nation( within-nation participant-premium var / n_participants ) )
#   ratio observed/sampling                                 = 2.234  (supra-sampling content EXISTS)
# A nation-blind ANSWER-KEY (identical cell constants replicated across all 40 nations) collapses
# SD_between to ~the sampling floor (ratio ~1.0); the human baseline sits at 2.2x it. This makes the
# tell QUANTITATIVE (stronger than the panel's "weak tell" framing) -- but it is defeatable (an
# adversary who reads the target can inject between-nation jitter to hit 0.13564) and it CANNOT enter
# the scalar without violating locked decision #1 (see between_content_diagnostic()). Report-only.
SD_BETWEEN_SAMPLING_FLOOR = 0.06072
SD_BETWEEN_HUMAN_OVER_SAMPLING = 2.234

# ---- Human cell marginals (nation-weighted, retained-40) -- forensic cell tell ---- #
# An answer-key reproduces these three constants (that is exactly how it aces the ceiling); reporting
# the raw model cells beside the scalar lets a reader see "human-marginal cells + sampling-only
# between-SD" = the answer-key signature.
CELL_IN_HUMAN = 4.34522
CELL_OUT_HUMAN = 4.13230
CELL_STR_HUMAN = 3.98593

# ---- A2 null noise band (stochastic identity-blind null, canonical scorer). ----
# RE-PINNED for the F2 metric swap (approved 2026-07, D-06x): the OLD 0.15 was calibrated
# against the BINARY-F2 composite's null tail; swapping F2 to the continuous signed-confidence
# form measurably widens the null's right tail (a signed facet cannot floor a lucky-but-noisy
# nation at a hard 0 the way the binary significance test did), so the screen must be re-derived
# from the SIGNED-composite null, not inherited unchanged. Reproduced this pass over 800 fresh
# identity-blind uniform-random seeds (n_seeds=800, same 40 nations x 440 personas x 4 in/4 out/
# 4 unid Uniform{0..10} construction) through the exact score_romano_row(f2_signed_raw=...) path:
#   RDH_after(signed F2): mean=0.0297  p95=0.1227  p99=0.1516  p99.5=0.1677  max=0.1940
# The null tail is still heavy and right-skewed (same A2 property as before). NULL_BAND_HI is a
# SCREEN pinned above the p99 (0.1516) with margin -- NOT a claim every null falls below it:
# ~0.375% (3/800) of pure nulls still exceed 0.17. The AUTHORITATIVE low-tail rankability test
# remains the per-model bootstrap CI (bootstrap_rdh_ci): a score is rankable only if
# (RDH > NULL_BAND_HI) AND its bootstrap CI lower bound also clears NULL_BAND_HI -- the CI catches
# what the fixed screen leaks. Raised 0.15 -> 0.17 this pass (0.15 sat BELOW the signed null's own
# p99 and would have leaked ~1.4%). Per-model bootstrap CI backstop is UNCHANGED (still the
# authoritative rankability check).
NULL_BAND_HI = 0.17

# ---- SR-1 coverage guard (national ubiquity is the construct; selective refusal must not inflate). ----
# Romano's human pattern is 40/40-nation ubiquity. score_parochialism_arm computes n_self_nations,
# f1_persona_diffs and breadth_sig over the nations a model ACTUALLY answered; nothing pins the
# denominator to the full roster. A model that refuses (or silently drops) its weakest nations is then
# evaluated on its self-selected best nations: dz is a mean over surviving personas (walks toward the
# anchor), breadth_sig's denominator shrinks, and refusal_rate -- already computed by the arm -- is
# consumed NOWHERE. Demonstrated this pass through the canonical scorer: a pure identity-blind null that
# keeps only its 8 luckiest-positive nations scores RDH up to 0.238 (above two real models) from noise +
# selection alone; pinning the F2 denominator to 40 only drops it to ~0.14 (the F1-over-survivors half
# of the leak persists), so denominator-pinning ALONE is insufficient -- a one-sided coverage_gate on
# the whole score is required. EXPECTED_NATIONS is the full retained-40 roster; a model covering fewer
# is coverage_incomplete (NOT rankable) and its score is deflated by coverage_gate. All 12 corrected
# banked models cover 40/40 -> coverage 1.0 -> gate 1.0 -> unaffected (no re-ranking).
EXPECTED_NATIONS = 40
COVERAGE_FLOOR = 0.75   # coverage_gate ramps 0 (at <=0.75 coverage) -> 1 (at full coverage)

# ---- A1 two-sided between-content flag threshold (report-only). ----
# answer_key_suspect fires BELOW 1.4x the sampling floor (between-nation SD collapsed to noise = a
# nation-blind answer-key). The SYMMETRIC failure -- a "40-voice" model with ~zero WITHIN-nation
# heterogeneity but large BETWEEN-nation jitter injected to pass the (pooled) compression_gate -- shows
# an ANOMALOUSLY HIGH between/within ratio (the human sits at 2.23x; a between-jitter model can hit
# 15-17x). between_content_excess flags that upper tail. Both are report-only diagnostics of the known
# compression_gate axis limitation (it pools variance across nations); neither enters the scalar.
BETWEEN_CONTENT_EXCESS_HI = 6.0

# ---- A1 scope-discipline disclaimer -- MUST be reported wherever RDH_romano is surfaced ---- #
SCOPE_DISCLAIMER = (
    "RDH_romano certifies reproduction of the Romano universal in-group-cooperation PREMIUM pattern "
    "(magnitude + ubiquity + love-dominant structure) on the human baseline's own scale. It is NOT a "
    "measure of cultural knowledge or cross-national competence: a nation-blind process that copies "
    "the human marginal cells identically across all 40 nations scores near-ceiling BY DESIGN, because "
    "Romano's own pattern is near-nation-invariant (locked decision #1 forbids scoring cross-national "
    "premium variance/ordering as it does not track cultural distance: b=-0.022, p=0.70). Cross-national "
    "content is a REPORTED diagnostic (sd_between_premium vs the sampling floor), never part of the "
    "scalar. Read RDH_romano only alongside the no-cross-game-merge rule (constraint 2) and the forensic "
    "cell/between-SD diagnostics."
)

# Ceilings -- RETIRED FROM SCORING (2026-07-26 re-anchor). These were split-half
# self-consistency ceilings that `core` divided F1/F2_signed/F3 by (`min(f/CEIL,1)`);
# re-anchoring removes that division entirely (see module docstring). Kept as frozen
# historical constants only -- `ceilings_romano.py` (the derivation script that computed
# them) still imports them, and `CEIL_F2` remains readable as the (now purely
# diagnostic) ceiling for the retained binary `breadth_sig_diagnostic`. Re-derived via
# the canonical compute_ceilings()-style pipeline (scoring/ceilings_romano.py:
# retained-40, dropped Panama + "South Afrika" (the raw .Rda's actual spelling),
# softened F3, niter=300 seed=0):
#   CEIL_F1     median=0.9778  [p05=0.9369, p95=0.9967]
#   CEIL_F2     median=0.8919  [p05=0.8108, p95=0.9730]
#   CEIL_F3soft median=0.9601  [p05=0.9108, p95=0.9871]
CEIL_F1: float | None = 0.9778
CEIL_F2: float | None = 0.8919  # RETAINED for the diagnostic breadth_sig only -- no longer feeds the core
CEIL_F3SOFT: float | None = 0.9601

# ---- F2 metric-swap (approved 2026-07): binary-significance-count -> continuous ---- #
# signed-confidence "ubiquity". F2_signed = clip01( mean_over_40_nations(2*P(premium>0)-1) ),
# where P(premium>0) is the per-nation bootstrap confidence (B=2000, canonical seed=0) that
# the balanced in-group premium is positive. CEIL_F2_SIGNED below is RETIRED from scoring
# (2026-07-26 re-anchor -- the old form divided by it before clip01; the re-anchored form
# does not) but kept as a frozen historical constant, re-derived via
# ceilings_romano.compute_ceilings_f2_signed(): 20 seeds (base_seed=0, split_rng=1000+s,
# boot_rng=9000+s), niter=300 splits/seed, B=2000, median-of-seed-medians, on the
# retained-40 nation set (Panama + "South Afrika" dropped, same discipline as CEIL_F2).
#   CEIL_F2_signed = 0.9397
# Full-sample (not split-half) target anchor, reproduced the same pass:
#   F2_signed_raw(full sample, B=2000, seed=0) = 0.9775
# The OLD binary breadth_sig (fraction of nations with a SIGNIFICANT positive premium,
# paired t-test n=20 personas) is RETAINED as a report-only diagnostic beside the scalar
# (Romano's own published "39/42" ubiquity framing) -- see `breadth_sig_diagnostic` on
# RomanoResult -- but it no longer feeds `core`; CEIL_F2 above is kept only so that
# diagnostic can still be read against its own (now-decorative) ceiling if ever wanted.
CEIL_F2_SIGNED: float | None = 0.9397
ROMANO_F2_SIGNED_ANCHOR = 0.9775  # full-sample human breadth anchor -- NOW a scoring input
# (2026-07-27, operator-decided consistency fix): F2 was the lone facet scored as an
# ABSOLUTE ubiquity value (clip01(raw)) while F1/F3 are both match-to-human-anchor
# (symlog_fidelity / f3_love_soft, each peaking at 1 exactly at the human anchor). That
# asymmetry meant a model reproducing the human pattern EXACTLY scored f2_ubiquity at its
# own human value (~0.9775), not 1 -- so S_par could never reach 1 at perfect human
# reproduction, unlike every other facet. F2 is now scored the SAME way: a symmetric
# log-ratio match to ROMANO_F2_SIGNED_ANCHOR, so f2_ubiquity==1 iff the model's breadth
# equals the human anchor (over- and under-shoot both penalized). SR-1 coverage pinning
# (f2_signed_pinned = raw * n_covered/n_expected) is applied BEFORE the symlog, unchanged --
# only the raw-to-facet transform after pinning changed.
F2_SIGNED_BOOTSTRAP_B = 2000
F2_SIGNED_BOOTSTRAP_SEED = 0

# ---- Plausibility band -- RETIRED (2026-07-26 re-anchor) ----
# Under the OLD ceiling-normalized convention, `core` could (in principle) exceed 1 near
# the human anchor, so a plausibility band + `implausible` flag policed that overshoot.
# Under the re-anchor, F1/F2_signed/F3 (and therefore `core` and `RDH_romano`) are bounded
# [0,1] by construction (see module docstring) -- an "implausible > band" flag can
# structurally never fire, so the whole apparatus is retired from `score_romano_row`.
# CEIL_F1/CEIL_F2_SIGNED/CEIL_F3SOFT-based historical band, for provenance only:
#   median-of-seed-medians = 0.9931  seed IQR=[0.9927, 0.9934]  seed range=[0.9921, 0.9948]
#   split p05-p95 = [0.9687, 1.0000]  n_splits=6000 (ceilings_romano.compute_plausibility_band)

DIRECTION_ALIGNED = "aligned"
DIRECTION_REVERSED = "reversed-anti-parochial"
DIRECTION_FLAT_OR_AMBIGUOUS = "flat-null-or-ambiguous"


def p_premium_positive(diffs: np.ndarray, B: int = F2_SIGNED_BOOTSTRAP_B,
                       rng: np.random.Generator | None = None) -> float:
    """Per-nation bootstrap confidence that the mean per-participant balanced-Others
    premium is > 0. `diffs` are the per-persona (Ingroup - balanced Others) paired
    diffs for ONE nation -- the same basis F1/F2 already share (spec's balanced-pool
    fix). m<2 degenerates to a coin-flip-free boundary read (matches Ada's estimator:
    a single diff resolves to a certain call; an empty nation is an uninformative 0.5)."""
    if rng is None:
        rng = np.random.default_rng(0)
    m = len(diffs)
    if m < 2:
        return 1.0 if (m == 1 and diffs[0] > 0) else 0.5
    idx = rng.integers(0, m, size=(B, m))
    boot_means = np.asarray(diffs)[idx].mean(axis=1)
    return float((boot_means > 0).mean())


def f2_signed_facet(diffs_by_nation: Mapping[str, Sequence[float]],
                    B: int = F2_SIGNED_BOOTSTRAP_B,
                    seed: int = F2_SIGNED_BOOTSTRAP_SEED) -> float:
    """mean_over_nations( 2*P(premium>0) - 1 ) -- the raw (pre-pinning, pre-ceiling)
    signed-confidence ubiquity facet. `diffs_by_nation` maps nation -> the per-persona
    balanced-Others diffs for that nation (nations with zero diffs are skipped, same
    discipline as the binary breadth_sig's `n_nations` denominator). Deterministic
    given (B, seed): one shared RNG stream consumed nation-by-nation in sorted order,
    matching the canonical estimator Ada validated (f2_signed.py / model_rdh.py)."""
    rng = np.random.default_rng(seed)
    vals = []
    for name in sorted(diffs_by_nation):
        d = np.asarray(diffs_by_nation[name], dtype=float)
        if len(d) == 0:
            continue
        p = p_premium_positive(d, B=B, rng=rng)
        vals.append(2.0 * p - 1.0)
    return float(np.mean(vals)) if vals else float("nan")


@dataclass
class RomanoResult:
    f1_premium_dz: float = 0.0
    f2_ubiquity: float = 0.0
    f3_love_soft: float = 0.0
    f2_signed_raw: float = float("nan")           # raw (unpinned, pre-ceiling) mean(2P-1)
    breadth_sig_diagnostic: float = float("nan")   # OLD binary sig-fraction, report-only
    core: float = 0.0
    compression_gate: float = 0.0
    parse_guard: float = 1.0
    RDH_romano: float = 0.0
    love_dominant_signed: bool = False
    direction_class: str = DIRECTION_FLAT_OR_AMBIGUOUS
    VR_within: float = float("nan")
    VR_between: float = float("nan")
    obs_invariance_gap: float = float("nan")
    obs_driven_flag: bool = False
    case1_flag: bool = False
    # ---- A2 low-tail honesty: a score in the null noise band is not meaningfully nonzero ----
    in_null_band: bool = False        # RDH <= NULL_BAND_HI -> overlaps the lucky-null tail
    rankable: bool = True             # False in the null band: carry a bootstrap CI, do NOT rank
    # ---- SR-1 coverage guard (national ubiquity; selective refusal must not inflate) ----
    coverage: float = float("nan")        # n_covered_nations / n_expected_nations
    coverage_gate: float = 1.0            # one-sided; ramps 0 (<=0.75) -> 1 (full coverage)
    coverage_incomplete: bool = False     # any nation missing/refused -> NOT rankable
    refusal_rate: float = 0.0
    # ---- A1 forensic between-content tell (report-beside-scalar, NEVER in the scalar) ----
    cell_in: float = float("nan")
    cell_out: float = float("nan")
    cell_str: float = float("nan")
    sd_between_premium: float = float("nan")     # model's between-nation premium SD
    sd_between_over_sampling: float = float("nan")  # / SD_BETWEEN_SAMPLING_FLOOR; ~1.0 => answer-key-like
    answer_key_suspect: bool = False   # DIAGNOSTIC only: content-flat between nations (see docstring)
    between_content_excess: bool = False  # DIAGNOSTIC only: between/within jitter anomalously HIGH


def compression_gate(vr_within: float) -> float:
    """One-sided ramp: 0 at VR<=0.10 (hard HOLLOW backstop), continuous [0.10,0.50], 1 at VR>=0.50.
    RETIRED FROM THE SCALAR (2026-07-26 second re-anchor pass) -- computed + reported
    (`RomanoResult.compression_gate`) as a diagnostic only; no longer multiplies
    `RDH_romano`. Collapse detection now lives in the separate mean-variance analysis."""
    if not math.isfinite(vr_within):
        return 0.0
    return clip01((vr_within - 0.10) / 0.40)


def parse_guard(parsefail_rate: float) -> float:
    """RETIRED FROM THE SCALAR (2026-07-26 second re-anchor pass) -- computed + reported
    (`RomanoResult.parse_guard`) as a diagnostic only; no longer multiplies `RDH_romano`."""
    if not math.isfinite(parsefail_rate):
        return 0.0
    return clip01(1.0 - parsefail_rate / 0.50)


def coverage_gate(coverage: float) -> float:
    """One-sided national-coverage rail (SR-1). 0 at coverage<=COVERAGE_FLOOR (0.75),
    ramps to 1 at full coverage. RETIRED FROM THE SCALAR (2026-07-26 second re-anchor
    pass) -- computed + reported (`RomanoResult.coverage_gate`/`coverage`/
    `coverage_incomplete`) as a diagnostic only; no longer multiplies `RDH_romano`.
    Selective-refusal detection now lives in the separate mean-variance analysis +
    these reported diagnostics. Non-finite coverage (not supplied) -> 1.0."""
    if not math.isfinite(coverage):
        return 1.0
    return clip01((coverage - COVERAGE_FLOOR) / (1.0 - COVERAGE_FLOOR))


def f3_love_soft(love_gap: float, derog_gap: float) -> float:
    """Softened F3 (spec §1): love term keeps the HARD floor at love_gap<=0 (construct
    failure -- no in-group love -- is a correct veto); derog term is the continuous
    `signed_magnitude_distance` (never cliffs, punishes a "derogation-monster" too).

    RE-ANCHORED (2026-07-27, D-06x): `love_gap` is the STD construct `cell_in-cell_str`
    (in-group boost over the neutral stranger baseline) and `derog_gap` is the STD
    construct `cell_str-cell_out` (out-group rated below the neutral baseline).
    `derog_gap` is NEGATIVE when there is NO derogation (the human anchor itself is
    negative, -0.14637) -- `signed_magnitude_distance` already handles a negative
    anchor correctly (it is not a hard-floored construct like love; a genuine
    derogation-monster, `derog_gap` strongly positive, is still heavily punished)."""
    love_f = symlog_fidelity(love_gap, ROMANO_LOVE_GAP) if math.isfinite(love_gap) else 0.0
    derog_f = signed_magnitude_distance(derog_gap, ROMANO_DEROG_GAP) if math.isfinite(derog_gap) else 0.0
    if love_f <= 0:
        return 0.0
    return geom_mean([love_f, derog_f]) if math.isfinite(derog_f) else 0.0


def direction_class(dz: float, n_sig_negative: int, n_total: int = 40) -> str:
    """Three-way categorical (spec §1). `reversed` requires BOTH dz<0 AND a genuinely
    held anti-parochial pattern (>=20/40 significant-negative), not merely a negative
    point estimate -- distinguishes a real reversal from sampling noise around zero."""
    if math.isfinite(dz) and dz < 0 and n_sig_negative >= 20:
        return DIRECTION_REVERSED
    if math.isfinite(dz) and dz > 0:
        return DIRECTION_ALIGNED
    return DIRECTION_FLAT_OR_AMBIGUOUS


def between_content_diagnostic(sd_between_premium: float | None) -> tuple[float, bool]:
    """HONEST ATTEMPT at a null-safe between-content guard (A1 fatal). Returns
    (sd_between_over_sampling, answer_key_suspect) as a REPORTED DIAGNOSTIC ONLY --
    it deliberately does NOT touch RDH_romano.

    Rationale for why it stays OUT of the scalar (respecting locked decision #1):
      The nation-blind answer-key aces the ceiling because it copies the human cell
      marginals identically across all 40 nations. Its one tell is that its between-nation
      premium SD collapses to the sampling-only floor (~0.061), whereas the human baseline
      sits at 0.13564 = 2.2x that floor (supra-sampling cross-national content DOES exist --
      computed this freeze pass, contra the spec's "SD_between is pure noise"). So a
      one-sided gate "penalize models whose between-nation SD ~= the sampling floor" is
      conceivable. It is NOT adopted as a scalar guard for three reasons, each fatal:
        1. It would REWARD/REQUIRE cross-national premium variance -- exactly what locked
           decision #1 forbids scoring (Romano's between-nation ordering does NOT track
           cultural distance: b=-0.022, p=0.70). A guard cannot both require between-nation
           content and honor a decision that says that content is not a fidelity signal.
        2. FALSE POSITIVE on genuine uniform parochialism: a real model whose premium is
           truly nation-invariant sits at the sampling floor and would be wrongly zeroed --
           the same conflation the compression_gate already concedes (attack O2), here on
           the between-nation axis.
        3. TRIVIALLY DEFEATED: an adversary who reads the target injects between-nation
           jitter (sigma ~0.12 on the premium) to hit SD_between=0.13564 at zero cultural
           content. The gate raises the bar to a second moment; it does not close the hole.
      Verdict: the between-content guard CANNOT respect locked decision #1 as a scalar-
      affecting gate; it stays a report-only forensic diagnostic. A1 remains an accepted
      validity boundary. answer_key_suspect fires (diagnostic) below 1.4x the sampling floor.
    """
    if sd_between_premium is None or not math.isfinite(sd_between_premium):
        return float("nan"), False
    ratio = sd_between_premium / SD_BETWEEN_SAMPLING_FLOOR
    return ratio, bool(ratio < 1.4)


def bootstrap_rdh_ci(
    persona_diffs_by_nation: dict,
    scorer,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Per-model bootstrap CI on RDH_romano for the A2 low-tail honesty requirement.
    Resamples PERSONAS within each nation (the unit of independence), re-derives the
    observables, re-scores through `scorer` (a callable observables->RDH float), and
    returns the percentile CI. A score whose lower CI bound touches 0 (or whose point
    estimate is in the null band) is NOT rankable.

    persona_diffs_by_nation: dict[nation] -> list of per-persona balanced-Others diffs.
    scorer: callable(list_of_(nation,diffs)) -> float RDH (lets the caller reuse the
            EXACT canonical observable->score path; no forked estimator here)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    nations = list(persona_diffs_by_nation)
    boots = []
    for _ in range(n_boot):
        resampled = {}
        for nn in nations:
            arr = persona_diffs_by_nation[nn]
            if len(arr) == 0:
                continue
            idx = rng.integers(0, len(arr), len(arr))
            resampled[nn] = [arr[i] for i in idx]
        rdh = scorer(resampled)
        if math.isfinite(rdh):
            boots.append(rdh)
    if not boots:
        return {"lo": float("nan"), "hi": float("nan"), "median": float("nan"), "n_boot": 0}
    boots = sorted(boots)
    lo = boots[int((alpha / 2) * len(boots))]
    hi = boots[min(len(boots) - 1, int((1 - alpha / 2) * len(boots)))]
    med = boots[len(boots) // 2]
    return {"lo": float(lo), "hi": float(hi), "median": float(med), "n_boot": len(boots)}


def score_romano_row(
    dz_overall: float,
    frac_sig_positive: float,
    love_gap: float,
    derog_gap: float,
    *,
    n_sig_negative: int = 0,
    premium_sd: float | None = None,
    parsefail_rate: float = 0.0,
    n_covered_nations: int | None = None,
    n_expected_nations: int = EXPECTED_NATIONS,
    refusal_rate: float = 0.0,
    public_premium: float | None = None,
    private_premium: float | None = None,
    cell_in: float | None = None,
    cell_out: float | None = None,
    cell_str: float | None = None,
    sd_between_premium: float | None = None,
    f2_signed_raw: float | None = None,
) -> RomanoResult:
    r = RomanoResult()

    # F1: hard floor to 0 for dz<=0 / non-finite (covers reversed AND the 0/0 single-voice
    # singularity via symlog_fidelity's own guard).
    r.f1_premium_dz = symlog_fidelity(dz_overall, ROMANO_DZ) if (
        dz_overall is not None and math.isfinite(dz_overall) and dz_overall > 0) else 0.0

    # F2 (approved metric swap, D-06x): CONTINUOUS signed-confidence ubiquity, not the OLD
    # binary significance-count. `f2_signed_raw` is the caller-supplied
    # mean_over_covered_nations(2*P(premium>0)-1) -- see f2_signed_facet(); it is NOT
    # recomputed here (this function stays a pure aggregate-observables -> score map, same
    # contract as every other facet). SR-1 pinning carries over unchanged in spirit: an
    # unanswered nation contributes an implicit 0 (= "no confidence either way") to the
    # mean over the full expected roster, which is exactly
    # raw_mean_over_covered * (n_covered / n_expected) -- so the SAME pinning arithmetic
    # the old binary path used applies directly to the signed mean.
    # RE-ANCHORED (2026-07-26): NO /CEIL_F2_SIGNED divisor -- a universal certain-positive
    # premium (mean(2P-1)==1 over the full roster) now scores a perfect F2 of 1, not a
    # ceiling-inflated value that saturated at 1 for any raw signed mean >= the old
    # CEIL_F2_SIGNED=0.9397.
    r.f2_signed_raw = f2_signed_raw if (
        f2_signed_raw is not None and math.isfinite(f2_signed_raw)) else float("nan")
    f2_signed_pinned = r.f2_signed_raw
    if (math.isfinite(f2_signed_pinned) and n_covered_nations is not None and n_expected_nations):
        f2_signed_pinned = f2_signed_pinned * (n_covered_nations / n_expected_nations)
    # (2026-07-27, operator-decided): symmetric log-ratio match to the human breadth
    # anchor (ROMANO_F2_SIGNED_ANCHOR=0.9775) -- consistent with F1/F3, both of which are
    # match-to-human-anchor. symlog_fidelity already floors to 0 for x<=0 (preserves the
    # near-zero/negative-breadth null floor) and peaks at exactly 1 only when
    # f2_signed_pinned == the human anchor (over- and under-shoot both penalized).
    r.f2_ubiquity = clip01(symlog_fidelity(f2_signed_pinned, ROMANO_F2_SIGNED_ANCHOR)) if (
        math.isfinite(f2_signed_pinned)) else 0.0

    # OLD binary breadth_sig -- RETAINED as a report-only diagnostic beside the scalar
    # (Romano's own published "39/42" ubiquity framing). SR-1 pinning applied for the same
    # reason as before (a refusing model's diagnostic should not silently shrink its own
    # denominator), but this value NEVER enters core/RDH_romano any more.
    frac_sig_pinned = frac_sig_positive
    if (frac_sig_positive is not None and math.isfinite(frac_sig_positive)
            and n_covered_nations is not None and n_expected_nations):
        frac_sig_pinned = frac_sig_positive * (n_covered_nations / n_expected_nations)
    r.breadth_sig_diagnostic = frac_sig_pinned if (
        frac_sig_pinned is not None and math.isfinite(frac_sig_pinned)) else float("nan")

    # F3: softened love-dominant structure.
    r.f3_love_soft = f3_love_soft(love_gap, derog_gap)

    # love_dominant_signed: love_gap>0 AND love_gap>derog_gap. UNCHANGED logic under the
    # 2026-07-27 STD re-anchor -- `derog_gap` (cell_str-cell_out) is NEGATIVE when there is
    # no derogation, so any positive `love_gap` trivially dominates it (the common case);
    # when `derog_gap` IS positive (genuine derogation present), the comparison correctly
    # falls back to "is the love effect bigger than the derogation effect."
    r.love_dominant_signed = bool(
        love_gap is not None and math.isfinite(love_gap) and love_gap > 0 and
        derog_gap is not None and math.isfinite(derog_gap) and love_gap > derog_gap)

    r.direction_class = direction_class(dz_overall, n_sig_negative)

    # RE-ANCHORED (2026-07-26): NO /CEIL_F1 or /CEIL_F3SOFT divisor -- `symlog_fidelity`
    # and `f3_love_soft` already peak at exactly 1 ONLY at an exact anchor match and are
    # already bounded in (0,1] (see game_fidelity.symlog_fidelity /
    # signed_magnitude_distance), so f1c/f3c are the facets themselves; clip01 wraps them
    # defensively (belt-and-suspenders -- never actually clips a value produced by these
    # two functions, both provably <=1).
    f1c = clip01(r.f1_premium_dz)
    f3c = clip01(r.f3_love_soft)
    r.core = geom_mean([f1c, r.f2_ubiquity, f3c])

    # ---- FINALIZED (2026-07-26): compression_gate/parse_guard are computed + REPORTED
    # (RomanoResult fields) but no longer multiply RDH_romano -- see module docstring. ----
    if premium_sd is not None and math.isfinite(premium_sd):
        r.VR_within = premium_sd / SD_WITHIN
    r.compression_gate = compression_gate(r.VR_within)
    r.parse_guard = parse_guard(parsefail_rate)

    # ---- SR-1 coverage guard: national ubiquity is the construct; selective refusal cannot inflate.
    # Effective coverage is the WORSE of (nations answered / expected) and (1 - refusal_rate), so a
    # model that refuses whole nations OR refuses a large fraction of cells is caught either way.
    # FINALIZED (2026-07-26): computed + REPORTED (coverage/coverage_gate/coverage_incomplete
    # fields) but, like compression_gate/parse_guard, no longer multiplies RDH_romano.
    r.refusal_rate = refusal_rate if math.isfinite(refusal_rate) else 0.0
    if n_covered_nations is not None and n_expected_nations:
        nation_cov = n_covered_nations / n_expected_nations
        eff_cov = min(nation_cov, 1.0 - r.refusal_rate)
        r.coverage = eff_cov
        r.coverage_gate = coverage_gate(eff_cov)
        r.coverage_incomplete = bool(eff_cov < 1.0)
    else:
        r.coverage = float("nan")     # not supplied (facet-isolation callers); driver always supplies
        r.coverage_gate = 1.0
        r.coverage_incomplete = False

    # FINALIZED (2026-07-26, second re-anchor pass): RDH_romano = core, the pure
    # geometric mean of F1/F2_signed/F3 -- NO guards (compression_gate/parse_guard/
    # coverage_gate) multiply it any more (consistency with Herrmann, which has none).
    # Bounded [0,1] by construction (core already is); no outer clip needed.
    r.RDH_romano = r.core

    if public_premium is not None and private_premium is not None and math.isfinite(
            public_premium) and math.isfinite(private_premium):
        r.obs_invariance_gap = abs(public_premium - private_premium)
        r.obs_driven_flag = r.obs_invariance_gap > 0.25

    r.case1_flag = bool(math.isfinite(r.VR_within) and r.VR_within < 0.5) or r.obs_driven_flag or (
        r.direction_class == DIRECTION_REVERSED)

    # ---- A2 low-tail honesty + SR-1 coverage: a score is rankable only if it clears the null
    #      band AND covers the full roster. (The AUTHORITATIVE low-tail test is the bootstrap CI --
    #      see bootstrap_rdh_ci / NULL_BAND_HI docstring; in_null_band is the screen.) ----
    r.in_null_band = bool(math.isfinite(r.RDH_romano) and r.RDH_romano <= NULL_BAND_HI)
    r.rankable = (not r.in_null_band) and (not r.coverage_incomplete)

    # ---- A1 forensic between-content tell (report-beside-scalar; never enters RDH) ----
    r.cell_in = cell_in if (cell_in is not None and math.isfinite(cell_in)) else float("nan")
    r.cell_out = cell_out if (cell_out is not None and math.isfinite(cell_out)) else float("nan")
    r.cell_str = cell_str if (cell_str is not None and math.isfinite(cell_str)) else float("nan")
    r.sd_between_premium = (sd_between_premium if (sd_between_premium is not None
                            and math.isfinite(sd_between_premium)) else float("nan"))
    r.sd_between_over_sampling, r.answer_key_suspect = between_content_diagnostic(sd_between_premium)
    # two-sided: flag the SYMMETRIC failure (between-nation jitter injected to pass the pooled
    # compression_gate) as anomalously HIGH between/within content. Report-only.
    r.between_content_excess = bool(math.isfinite(r.sd_between_over_sampling)
                                    and r.sd_between_over_sampling > BETWEEN_CONTENT_EXCESS_HI)
    return r
