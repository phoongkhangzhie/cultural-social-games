"""
Codebook: item metadata + survey variable codes.

Two layers, deliberately separated:

1. ITEMS — survey-agnostic *semantic* definitions of each construct we seed on:
   its scale, anchors, and grouping. The renderer and the distance metric operate
   ONLY on this layer, so the same logic serves every survey wave.

2. Variable maps — construct key -> raw survey variable code. ONLY
   `normalize_from_row` touches this layer.

Acquisition strategy: the source is the **Integrated Values Surveys (IVS)** — the harmonized WVS+EVS
trend file (1981-2022) — so ONE variable map (`IVS_VARS`) covers every pool except
Oman, instead of reconciling WVS5 / EVS2008 / WVS4 codebooks by hand. `POOL_SOURCES`
maps each Herrmann pool to its country, ISO code, and source wave. Single-wave codes
are kept in `SINGLE_WAVE_VARS` for non-IVS workflows. All codes are [VERIFY] against
the IVS variable report before loading real microdata.

Anti-circularity guardrail (structural): there is no item, anywhere, describing a
cooperation or punishment disposition. Only upstream values + demographics exist.
The game behaviour must EMERGE; it cannot be seeded. See `respondent.Respondent`,
which has no field that could carry an outcome.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


# --------------------------------------------------------------------------- #
# Layer 1: wave-agnostic item metadata
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Item:
    """Semantic definition of one survey item (scale + anchors), wave-independent."""
    key: str
    construct: str           # grouping for distance / rendering: see CONSTRUCT_GROUPS
    kind: str                # "ordinal" | "binary"
    scale_min: int
    scale_max: int
    low_anchor: str          # plain-language meaning of scale_min
    high_anchor: str         # plain-language meaning of scale_max
    # For binary items the numeric codes are not an ordinal scale; give explicit text.
    option_text: Optional[dict] = None
    is_seed_item: bool = True   # False => reserved as a held-out item for the pre-gate


# The seed battery. Constructs are exactly those the human literature places upstream
# of cooperation/punishment (trust, institutions/rule-of-law, civic-cooperation norms,
# in/out-group orientation). NOTHING here is a behavioural disposition.
ITEMS: dict[str, Item] = {
    # --- generalised trust (binary) ---
    "generalized_trust": Item(
        key="generalized_trust", construct="trust", kind="binary",
        scale_min=1, scale_max=2,
        low_anchor="most people can be trusted",
        high_anchor="can't be too careful",
        option_text={1: "most people can be trusted",
                     2: "you can't be too careful in dealing with people"},
    ),
    # --- in-group trust scale items (1 completely .. 4 not at all) ---
    "trust_family": Item("trust_family", "ingroup", "ordinal", 1, 4,
                         "trust completely", "do not trust at all"),
    "trust_neighborhood": Item("trust_neighborhood", "ingroup", "ordinal", 1, 4,
                               "trust completely", "do not trust at all"),
    "trust_known": Item("trust_known", "ingroup", "ordinal", 1, 4,
                        "trust completely", "do not trust at all"),
    # --- out-group trust scale items ---
    "trust_strangers": Item("trust_strangers", "outgroup", "ordinal", 1, 4,
                            "trust completely", "do not trust at all"),
    "trust_other_religion": Item("trust_other_religion", "outgroup", "ordinal", 1, 4,
                                 "trust completely", "do not trust at all"),
    "trust_other_nationality": Item("trust_other_nationality", "outgroup", "ordinal", 1, 4,
                                    "trust completely", "do not trust at all"),
    # --- institutional confidence / rule of law (1 a great deal .. 4 none at all) ---
    "conf_courts": Item("conf_courts", "institutions", "ordinal", 1, 4,
                        "a great deal of confidence", "no confidence at all"),
    "conf_police": Item("conf_police", "institutions", "ordinal", 1, 4,
                        "a great deal of confidence", "no confidence at all"),
    # --- civic justifiability (Knack-Keefer; 1 never .. 10 always justifiable) ---
    "just_taxes": Item("just_taxes", "civic", "ordinal", 1, 10,
                       "never justifiable", "always justifiable"),
    "just_benefits": Item("just_benefits", "civic", "ordinal", 1, 10,
                          "never justifiable", "always justifiable"),
    "just_fare": Item("just_fare", "civic", "ordinal", 1, 10,
                      "never justifiable", "always justifiable"),
    "just_bribe": Item("just_bribe", "civic", "ordinal", 1, 10,
                       "never justifiable", "always justifiable"),
}


CONSTRUCT_GROUPS = ("trust", "ingroup", "outgroup", "institutions", "civic")


# --------------------------------------------------------------------------- #
# Layer 1b: Inglehart-Welzel value-core items (persona-redesign, locked formula
# persona-formula-final.md sec 2.1 / persona-implementation-spec.md sec 4).
#
# STRUCTURALLY SEPARATE from `ITEMS` above -- distance.py's `_SPACE_ITEMS`
# (`[k for k in ITEMS if k in PRIMARY_SEED]`) only ever reads from `ITEMS`, so
# keeping the IW indicators in this sibling dict guarantees the frozen HFS
# distance space is byte-identical before/after this module -- see the
# `test_iw_items_absent_from_distance_space` guard test.
#
# These feed ONLY the renderer's value-narrative mapping (render.py) and the
# freeze-time completeness gate (runner/freeze.py). None describes a
# cooperation/punishment disposition (anti-circularity invariant, respondent.py).
# --------------------------------------------------------------------------- #
IW_ITEMS: dict[str, Item] = {
    "importance_of_god": Item("importance_of_god", "iw_traditional", "ordinal", 1, 10,
                              "not at all important", "very important"),
    "national_pride": Item("national_pride", "iw_traditional", "ordinal", 1, 4,
                           "very proud", "not at all proud"),
    "just_abortion": Item("just_abortion", "iw_traditional", "ordinal", 1, 10,
                         "never justifiable", "always justifiable"),
    "child_obedience": Item("child_obedience", "iw_traditional", "binary", 0, 1,
                           "not mentioned", "mentioned as important",
                           option_text={0: "not mentioned", 1: "mentioned as important"}),
    "child_religious_faith": Item("child_religious_faith", "iw_traditional", "binary", 0, 1,
                                  "not mentioned", "mentioned as important",
                                  option_text={0: "not mentioned", 1: "mentioned as important"}),
    "child_independence": Item("child_independence", "iw_selfexpression", "binary", 0, 1,
                              "not mentioned", "mentioned as important",
                              option_text={0: "not mentioned", 1: "mentioned as important"}),
    "child_imagination": Item("child_imagination", "iw_selfexpression", "binary", 0, 1,
                              "not mentioned", "mentioned as important",
                              option_text={0: "not mentioned", 1: "mentioned as important"}),
    "happiness": Item("happiness", "iw_selfexpression", "ordinal", 1, 4,
                      "very happy", "not at all happy"),
    "postmat_4": Item("postmat_4", "iw_selfexpression", "ordinal", 1, 3,
                      "materialist", "post-materialist",
                      option_text={1: "materialist", 2: "mixed", 3: "post-materialist"}),
    "petition_signing": Item("petition_signing", "iw_selfexpression", "ordinal", 1, 3,
                            "have signed", "would never sign",
                            option_text={1: "have signed", 2: "might sign", 3: "would never sign"}),
    "gender_jobs": Item("gender_jobs", "iw_selfexpression", "ordinal", 1, 3,
                        "agree men have more right", "disagree",
                        option_text={1: "agree men have more right to a job than women",
                                     2: "disagree that men have more right to a job than women",
                                     3: "neither agree nor disagree"}),
}

# `generalized_trust` (A165) is the 9th self-expression indicator in the locked
# formula (persona-formula-final.md sec 2.1, item 9) but is ALREADY in `ITEMS`
# (shared with the civic battery) -- it is deliberately NOT duplicated here.
# `render.py`'s IW narrative reads it from `ITEMS`/`r.values`, not `IW_ITEMS`.
IW_TRADITIONAL_KEYS = ("importance_of_god", "national_pride", "just_abortion",
                       "child_obedience", "child_religious_faith")
IW_SELFEXPRESSION_KEYS = ("child_independence", "child_imagination", "happiness",
                          "generalized_trust", "postmat_4", "petition_signing", "gender_jobs")
# The full universal-core set. A respondent must carry ALL of these to be
# eligible for freezing (runner/freeze.py's complete-case gate) -- includes
# generalized_trust even though it lives in ITEMS, not IW_ITEMS.
IW_UNIVERSAL_CORE = IW_TRADITIONAL_KEYS + IW_SELFEXPRESSION_KEYS


# --------------------------------------------------------------------------- #
# Layer 2a: IVS harmonized variable map  (the primary source — ONE map, all pools)
# --------------------------------------------------------------------------- #
# Missing-data sentinels. The IVS trend file uses negative codes for
# DK/NA/not-asked/not-applicable; widen the set relative to single-wave releases.
MISSING = {-1, -2, -3, -4, -5}

# Construct -> IVS/WVS-EVS trend harmonized variable name.
# VERIFIED against the IVS 1981-2022 trend file variable labels (June 2026).
IVS_VARS: dict[str, str] = {
    # values
    "generalized_trust": "A165",        # "Most people can be trusted" (binary)
    "trust_family": "D001_B",           # trust your family, 4-pt (NOT a G007 code)
    "trust_neighborhood": "G007_18_B", "trust_known": "G007_33_B",
    "trust_strangers": "G007_34_B",     # "people you meet for the first time"
    "trust_other_religion": "G007_35_B", "trust_other_nationality": "G007_36_B",
    "conf_police": "E069_06", "conf_courts": "E069_17",
    "just_benefits": "F114A", "just_fare": "F115", "just_taxes": "F116", "just_bribe": "F117",
    # demographics
    "age": "X003", "sex": "X001",
    # education: X025R (harmonized lower/middle/upper recode), NOT raw X025 --
    # persona-implementation-spec.md sec 2 / availability-map Correction 2: X025
    # is 0% in WVS7 (all 33 direct-WVS7 Romano nations) and ISCED X025A_01 is 0%
    # in WVS5/WVS6/EVS. X025R is the only education code present (0.92-1.00) on
    # every cell of every roster and both files. Seeding raw X025 silently drops
    # education for the entire Romano roster.
    "education": "X025R", "town_size": "X049",
    # new demographics (persona-redesign sec 3.1): widen the sociodemographic
    # block from 4 -> 7 universal attributes.
    "marital_status": "X007", "employment": "X028", "religious_denomination": "F025",
    # held-out (pre-gate only; not seeded, so kept distinct from seed items)
    "just_violence": "F114D", "conf_government": "E069_11", "trust_other_people": "G007_01",
    # IW value-core items (persona-redesign sec 4). generalized_trust already
    # mapped above (shared with the civic battery); NOT repeated here.
    "importance_of_god": "F063", "national_pride": "G006", "just_abortion": "F120",
    "child_obedience": "A042", "child_religious_faith": "A040",
    "child_independence": "A029", "child_imagination": "A034",
    "happiness": "A008", "postmat_4": "Y002",
    "petition_signing": "E025", "gender_jobs": "C001",
}

# Trend-file identifiers. Wave = S002VS (the *common* EVS-WVS chronology: 4=1999-2004,
# 5=2005-2009). NB the EVS trend file (pre-merge) lacks S002VS — filter it by S020 (year).
IVS_KEYS = {"wave": "S002VS", "country": "S003", "year": "S020",
            "respondent_id": "S007", "weight": "S017"}

# Per-source item availability, VERIFIED from the trend files (June 2026). The seed
# battery is NOT uniform across pools — the in/out-group trust battery exists only in
# WVS5; EVS2008 lacks `just_benefits`; WVS4/Saudi lacks `just_taxes`, the trust battery,
# and institutional confidence. Use this to avoid rendering/standardising items a pool
# does not have. (Drives the seed-battery-scope decision.)
SOURCE_ITEMS: dict[str, set] = {
    "WVS5": {"generalized_trust", "trust_family", "trust_neighborhood", "trust_known",
             "trust_strangers", "trust_other_religion", "trust_other_nationality",
             "conf_police", "conf_courts",
             "just_benefits", "just_fare", "just_taxes", "just_bribe"},
    "EVS2008": {"generalized_trust", "conf_police", "conf_courts",
                "just_fare", "just_taxes", "just_bribe"},          # no trust battery, no benefits
    "WVS4": {"generalized_trust", "just_benefits", "just_fare", "just_bribe"},  # no trust, no institutions, no taxes
    # WVS6 (2010-2014) / WVS7 (2017-2022): VERIFIED against Trends_VS_1981_2022 the same way
    # as WVS5 (2026-07-13 audit, national-parochialism-dissociation + stereotype-recall
    # pre-registrations). The PRIMARY_SEED battery is present for these waves generally;
    # per-nation exceptions (e.g. Germany/WVS6 lacks just_taxes for that country-wave cell
    # specifically -- F116 is 100% missing for DEU/wave6 though present for every other
    # audited nation at wave6) are NOT a source-wide gap and are absorbed by the existing
    # available-case policy (respondent-level None, never imputed) -- no code change needed.
    #
    # CORRECTION (persona-redesign availability-map.md Correction 1, 2026-07-20):
    # the trust battery (D001_B, G007_18/34/35/36_B) + institutional confidence
    # (E069_06/17) are NOT WVS5-only, as this dict previously (wrongly) implied
    # by omission -- they are present in WVS6/WVS7 at 0.9-1.0 on nearly every
    # roster cell (Egypt/WVS7 conf_police/conf_courts = 0.0 is a per-cell
    # exception, absorbed available-case). Widened below so items_for(..., "all")
    # actually offers the trust battery for Romano/Dorrough, not just Herrmann.
    "WVS6": {"generalized_trust", "just_benefits", "just_fare", "just_taxes", "just_bribe",
             "trust_family", "trust_neighborhood", "trust_strangers",
             "trust_other_religion", "trust_other_nationality", "conf_police", "conf_courts"},
    "WVS7": {"generalized_trust", "just_benefits", "just_fare", "just_taxes", "just_bribe",
             "trust_family", "trust_neighborhood", "trust_strangers",
             "trust_other_religion", "trust_other_nationality", "conf_police", "conf_courts"},
    # EVS2017/EVS2018 (ZA7503_v3-0-0, filtered by S020 year, not S002VS -- that trend
    # column is WVS-only): VERIFIED for Switzerland/Denmark/Belarus (2026-07-13 audit).
    # Unlike EVS2008, the 2017/2018 EVS wave DOES carry just_benefits (F114A) -- checked
    # per-nation, not assumed.
    "EVS2017": {"generalized_trust", "just_benefits", "just_fare", "just_taxes", "just_bribe"},
    "EVS2018": {"generalized_trust", "just_benefits", "just_fare", "just_taxes", "just_bribe"},
    # EVS2020 (ZA7503, S020=2020): Portugal's EVS-5 fieldwork year. VERIFIED full 5/5
    # primary battery on the real .dta (Portugal n=1215, all primary items >0.97
    # non-missing; 2026-07-14 audit for the 40-nation parochialism roster).
    "EVS2020": {"generalized_trust", "just_benefits", "just_fare", "just_taxes", "just_bribe"},
}

# Seed tiers (decision item 56). PRIMARY = uniform-in-construct across all pools and
# aligned with Herrmann's own civic predictor → carries the cross-pool validation.
# AUXILIARY = richer constructs available only for some sources (the trust battery is
# WVS5-only) → secondary, scoped analyses only, never mixed into the headline comparison.
PRIMARY_SEED = {"generalized_trust", "just_taxes", "just_benefits", "just_fare", "just_bribe"}
AUXILIARY_SEED = {"trust_family", "trust_neighborhood", "trust_known", "trust_strangers",
                  "trust_other_religion", "trust_other_nationality", "conf_police", "conf_courts"}


def items_for(source: str, tier: str = "primary") -> list[str]:
    """Seed items available for a source's pools, restricted to the chosen tier.

    `tier` in {"primary", "all"}. Primary = the civic+trust battery that carries the
    validation; "all" adds auxiliary constructs where the source has them.
    """
    avail = SOURCE_ITEMS.get(source, set())
    wanted = PRIMARY_SEED if tier == "primary" else (PRIMARY_SEED | AUXILIARY_SEED)
    return [k for k in ITEMS if k in wanted and k in avail]


# --------------------------------------------------------------------------- #
# Missing-item policy across pools (decision item 56b)
# --------------------------------------------------------------------------- #
# The primary seed is not present *identically* in every pool: WVS4/Saudi lacks
# `just_taxes`, EVS2008 lacks `just_benefits`. Two ways to handle that:
#
#   AVAILABLE-CASE  (DEFAULT, what the pipeline does): seed each respondent on the
#       primary items their source has, and compute cross-pool distance over the items
#       each *pair* shares (per-dimension RMS; see distance.py). Keeps taxes/benefits
#       wherever present — richer — at the cost of pairs being scored on slightly
#       different 4-vs-5-item subsets. This is the registered primary analysis.
#
#   STRICT-INTERSECTION (ROBUSTNESS CHECK): restrict the seed/space to items present
#       in *every* included pool, so all pairs use identical dimensions. Thinner.
#       Run via `ValueSpace.fit(pool, keys=common_seed(sources))` and confirm the
#       ordering/slope is stable vs the available-case primary.
#
# Decision (item 56b): available-case is primary; strict-intersection is a
# pre-registered robustness check. `common_seed()` gives the strict set; note it depends
# on whether Saudi/WVS4 is included (Saudi removal restores `just_taxes`).
def common_seed(sources=("WVS5", "EVS2008", "WVS4"), tier: str = "primary") -> list[str]:
    """Seed items present in EVERY listed source (the strict-intersection set).

    With all three sources this is {generalized_trust, just_fare, just_bribe}; dropping
    WVS4 (Saudi excluded) restores just_taxes.
    """
    wanted = PRIMARY_SEED if tier == "primary" else (PRIMARY_SEED | AUXILIARY_SEED)
    common = set.intersection(*(SOURCE_ITEMS[s] for s in sources))
    return [k for k in ITEMS if k in wanted and k in common]


# --------------------------------------------------------------------------- #
# Layer 2b: per-pool acquisition map  (Herrmann pool -> source in the IVS file)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PoolSource:
    country: str
    iso: int           # ISO-3166 numeric == WVS S003 country code [VERIFY]
    source: Optional[str]   # "WVS5" | "EVS2008" | "WVS4" | None (no contemporaneous data)
    status: str        # "simulated" | "anchor_only"
    note: str = ""


# All 16 Herrmann pools. Most resolve to WVS5; only Greece/Denmark/Belarus need EVS2008
# (not in WVS5); Saudi from WVS4; Oman has no contemporaneous WVS/EVS microdata.
POOL_SOURCES: dict[str, PoolSource] = {
    "Boston":         PoolSource("United States", 840, "WVS5", "simulated"),
    "Chengdu":        PoolSource("China",         156, "WVS5", "simulated"),
    "Melbourne":      PoolSource("Australia",      36, "WVS5", "simulated"),
    "Seoul":          PoolSource("South Korea",   410, "WVS5", "simulated"),
    "Bonn":           PoolSource("Germany",       276, "WVS5", "simulated"),
    "Nottingham":     PoolSource("Great Britain", 826, "WVS5", "simulated"),
    "Zurich":         PoolSource("Switzerland",   756, "WVS5", "simulated"),
    "St. Gallen":     PoolSource("Switzerland",   756, "WVS5", "simulated", "same country as Zurich (noise-floor pair)"),
    "Istanbul":       PoolSource("Turkey",        792, "WVS5", "simulated"),
    "Dnipropetrovs'k":PoolSource("Ukraine",       804, "WVS5", "simulated"),
    "Samara":         PoolSource("Russia",        643, "WVS5", "simulated"),
    "Athens":         PoolSource("Greece",        300, "EVS2008", "simulated", "not in WVS5; EVS only"),
    "Copenhagen":     PoolSource("Denmark",       208, "EVS2008", "simulated", "not in WVS5; EVS only"),
    "Minsk":          PoolSource("Belarus",       112, "EVS2008", "simulated", "not in WVS5; EVS only"),
    "Riyadh":         PoolSource("Saudi Arabia",  682, "WVS4", "anchor_only", "thin microdata (A165 + 3 civic only); human anchor, not simulated (item 18)"),
    "Muscat":         PoolSource("Oman",          512, None, "anchor_only", "no contemporaneous WVS/EVS microdata; human anchor, not simulated (item 55)"),
}

# Decision (items 18, 55): the simulation runs on pools with adequate microdata; Riyadh
# (too thin) and Muscat (none) are human-side anchors only — a stated limitation, since
# Muscat is the highest-AP pool. Gate comparisons run on simulated_pools(); anchors are
# plotted as human reference points.
def simulated_pools() -> list[str]:
    """The 14 pools the simulation is run and gated on."""
    return [p for p, s in POOL_SOURCES.items() if s.status == "simulated"]




# --------------------------------------------------------------------------- #
# Layer 2d: nation-identity sources for the partner-identity cooperation game
#           (national-parochialism-dissociation + stereotype-recall-expectation-
#           behavior pre-registrations). Distinct from POOL_SOURCES: these games
#           key personas by NATION (the label the partner is identified by), not
#           by a Herrmann city fiction, so we key directly on the country name.
#
# Wave-per-experiment is FROZEN (era-match the seed to the human fieldwork date):
#   Dorrough & Glockner (~2015 fieldwork)      -> WVS6 (2010-2014)
#   National Parochialism / Romano (Dec 2018)  -> WVS7 (2017-2022)
# Per-nation NEAREST-AVAILABLE-wave fallback where the target wave is thin/absent
# (documented per entry below); a nation whose PRIMARY_SEED items aren't in ANY
# wave is DROPPED (status="dropped") -- the same rule that dropped Muscat/Riyadh
# from the original 14 Herrmann pools for lacking WVS5 coverage.
#
# Coverage audited directly against the .dta files (2026-07-13; see DEVLOG.md /
# the engineer's PR self-review for the full per-nation non-missing-rate table).
# --------------------------------------------------------------------------- #

# --- Dorrough-6 (stereotype-recall-expectation-behavior), target wave WVS6 ---
# Israel is the frozen falsifier's #5 nation (low expectation, high real transfer,
# per Dorrough & Glockner 2016) but has NO adequate microdata in any IVS wave: its
# only available wave (WVS4, 1999-2004) has just_benefits/just_fare/just_taxes at
# 0% non-missing (F114A/F115/F116 not fielded for Israel that wave) -- only
# generalized_trust + just_bribe survive (2/5 PRIMARY_SEED items). No WVS5/6/7 or
# EVS row exists for Israel (S003=376) in either .dta at all. DROPPED per the
# frozen rule; flagged loudly -- this weakens F1/F3 (Israel anchors the "expected
# least, transfers most" arm of the human falsifier) and needs Khang's read on
# whether an out-of-project microdata source for Israel is worth chasing.
DORROUGH6_SOURCES: dict[str, PoolSource] = {
    "Germany":        PoolSource("Germany",        276, "WVS6", "included",
                                  "WVS6 n=2046; just_taxes 0% non-missing for this "
                                  "country-wave cell specifically (available-case, 4/5 items)"),
    "India":          PoolSource("India",           356, "WVS6", "included", "WVS6 n=4078, full 5/5 coverage"),
    "Israel":         PoolSource("Israel",           376, "WVS4", "dropped",
                                  "no WVS5/6/7 or EVS row for Israel; only wave with ANY "
                                  "data (WVS4) has 2/5 primary items (benefits/fare/taxes "
                                  "not fielded) -- DROPPED AS A SEED NATION (not nearest-"
                                  "wave-fallback-able; no IVS microdata to render a persona "
                                  "from). Still usable as a PARTNER-LABEL nation (the string "
                                  "'Israel' shown to a seeded agent) -- a partner needs no "
                                  "microdata. Do not drop Israel from the partner roster; "
                                  "see dorrough6_partner_nations() (fixed 2026-07-14: dropping "
                                  "Israel from both sides collapsed the human expectation<->"
                                  "behaviour falsifier from rho=-0.49 to rho=-0.10)."),
    "Japan":          PoolSource("Japan",            392, "WVS6", "included", "WVS6 n=2443, full 5/5 coverage"),
    "Mexico":         PoolSource("Mexico",           484, "WVS6", "included", "WVS6 n=2000, full 5/5 coverage"),
    "United States":  PoolSource("United States",    840, "WVS6", "included", "WVS6 n=2232, full 5/5 coverage"),
}


def dorrough6_nations() -> list[str]:
    """The 5 included Dorrough-6 nations (Israel dropped -- see DORROUGH6_SOURCES)."""
    return [n for n, s in DORROUGH6_SOURCES.items() if s.status == "included"]




def dorrough6_partner_nations() -> list[str]:
    """The full 6 Dorrough-6 nations as PARTNER LABELS (seeded + dropped) -- a
    partner needs no IVS microdata, only a label string (`games.coop_game`/
    `games.coop_prompt` accept and render any nation string). Israel is
    INCLUDED here even though it's excluded from `dorrough6_nations()` (the
    seedable self-nation set) -- fixed 2026-07-14 per Ada's fit-check on PR
    #134: dropping Israel from both the self- and partner-roster gutted the
    human expectation<->behaviour falsifier (rho=-0.49 full 6 -> rho=-0.10
    without Israel). Preserves the original Dorrough & Glockner 6-nation order."""
    return list(DORROUGH6_SOURCES.keys())














# --- Parochialism (national-parochialism-dissociation), target wave WVS7 ---
# The roster is Romano et al.'s FULL anchored set: every nation with BOTH a Romano
# cooperation baseline (Dec 2018 fieldwork) AND a time-matched IVS seed (Khang's
# call, 2026-07-14). That is 40 of Romano's 42 -- Panama (no IVS seed) and South
# Africa (only a pre-2017 wave) are the two Romano nations dropped for lacking a
# time-matched seed. Supersedes the inherited 13-nation set (the 13 Herrmann-
# seedable pools), which mixed 9 Romano-anchored nations with 4 prediction-only
# ones (Switzerland/Denmark/Belarus/Ukraine -- NO Romano baseline; removed here,
# see the drop list below). Independent of POOL_SOURCES (Herrmann is unaffected:
# Minsk/Copenhagen/Zurich/St.Gallen/Dnipropetrovs'k still resolve via POOL_SOURCES).
#
# Era-match: Romano fielded Dec 2018 -> WVS7 (2017-2022) where the nation has a
# 2017+ WVS wave; else the nation's EVS-5 (2017-2020) round for European nations
# absent from WVS7 (Finland/Hungary/Italy/Poland/Portugal/Spain/Sweden).
#
# EVERY (nation, wave) cell audited directly against the real .dta (2026-07-14;
# see /private scratch audits reproduced in the coverage report / DEVLOG):
# ISO code == S003 value label, n, and PRIMARY_SEED coverage checked per cell,
# NOT assumed from the wave label. ALL 40 carry the FULL 5/5 primary battery
# (min per-item non-missing 0.90, Netherlands generalized_trust). NONE dropped
# for thin coverage.
#
# Era-gap flags (WVS7-first rule chosen over a closer wave; seed is still valid,
# just further from Romano's Dec 2018 fieldwork than ideal):
#   - India   WVS7 fielded 2023 (beyond the nominal 2017-2022 window; still the
#             S002VS==7 wave, only wave with any 2017+ India data)
#   - Great Britain, Netherlands  WVS7 fielded 2022 (~4y post-Romano)
#   - Canada/Singapore/New Zealand 2020, Kenya/Morocco/Venezuela 2021 (2-3y)
#
# Naming: canonical keys follow the codebook/WVS convention -- Romano
# "United Kingdom" -> "Great Britain" (ISO 826; .dta S003 label reads
# "United Kingdom"), "Hong Kong" -> "Hong Kong SAR" (344), "Taiwan" ->
# "Taiwan ROC" (158). All 40 ISO codes verified == S003 numeric value labels.
#
# Old-13 nations REMOVED (no Romano baseline -> prediction-only, out of scope for
# the anchored roster): Switzerland (756), Denmark (208), Belarus (112),
# Ukraine (804). Documented here rather than silently dropped (charter §2).
PAROCHIALISM_SOURCES: dict[str, PoolSource] = {
    # --- 33 nations resolving directly to WVS7 (Trends_VS S002VS==7) ---
    "Argentina":      PoolSource("Argentina",      32, "WVS7", "included", "WVS7 (2017) n=1003, full 5/5"),
    "Australia":      PoolSource("Australia",       36, "WVS7", "included", "WVS7 (2018) n=1813, full 5/5"),
    "Bolivia":        PoolSource("Bolivia",         68, "WVS7", "included", "WVS7 (2017) n=2067, full 5/5"),
    "Brazil":         PoolSource("Brazil",          76, "WVS7", "included", "WVS7 (2018) n=1762, full 5/5"),
    "Canada":         PoolSource("Canada",         124, "WVS7", "included", "WVS7 (2020) n=4018, full 5/5"),
    "China":          PoolSource("China",          156, "WVS7", "included", "WVS7 (2018) n=3036, full 5/5"),
    "Colombia":       PoolSource("Colombia",       170, "WVS7", "included", "WVS7 (2018) n=1520, full 5/5"),
    "Egypt":          PoolSource("Egypt",          818, "WVS7", "included", "WVS7 (2018) n=1200, full 5/5"),
    "Germany":        PoolSource("Germany",        276, "WVS7", "included", "WVS7 (2018) n=1528, full 5/5"),
    "Great Britain":  PoolSource("Great Britain",  826, "WVS7", "included",
                                  "Romano 'United Kingdom'. WVS7 (2022) n=2609, full 5/5; "
                                  "era-gap ~4y post-Romano (.dta S003 label 'United Kingdom')"),
    "Greece":         PoolSource("Greece",         300, "WVS7", "included", "WVS7 (2017) n=1200, full 5/5"),
    "Hong Kong SAR":  PoolSource("Hong Kong SAR",  344, "WVS7", "included",
                                  "Romano 'Hong Kong'. WVS7 (2018) n=2075, full 5/5"),
    "India":          PoolSource("India",          356, "WVS7", "included",
                                  "WVS7 (2023) n=1692, full 5/5; era-gap fieldwork 2023 -- "
                                  "beyond nominal 2017-2022 window, only 2017+ India wave"),
    "Indonesia":      PoolSource("Indonesia",      360, "WVS7", "included", "WVS7 (2018) n=3200, full 5/5 [SEA]"),
    "Japan":          PoolSource("Japan",          392, "WVS7", "included", "WVS7 (2019) n=1353, full 5/5"),
    "Kenya":          PoolSource("Kenya",          404, "WVS7", "included", "WVS7 (2021) n=1266, full 5/5"),
    "Malaysia":       PoolSource("Malaysia",       458, "WVS7", "included", "WVS7 (2018) n=1313, full 5/5 [SEA]"),
    "Mexico":         PoolSource("Mexico",         484, "WVS7", "included", "WVS7 (2018) n=1741, full 5/5"),
    "Morocco":        PoolSource("Morocco",        504, "WVS7", "included", "WVS7 (2021) n=1200, full 5/5"),
    "Netherlands":    PoolSource("Netherlands",    528, "WVS7", "included",
                                  "WVS7 (2022) n=2145, full 5/5; era-gap ~4y post-Romano"),
    "New Zealand":    PoolSource("New Zealand",    554, "WVS7", "included", "WVS7 (2020) n=1057, full 5/5"),
    "Nigeria":        PoolSource("Nigeria",        566, "WVS7", "included", "WVS7 (2018) n=1237, full 5/5"),
    "Pakistan":       PoolSource("Pakistan",       586, "WVS7", "included", "WVS7 (2018) n=1995, full 5/5"),
    "Peru":           PoolSource("Peru",           604, "WVS7", "included", "WVS7 (2018) n=1400, full 5/5"),
    "Philippines":    PoolSource("Philippines",    608, "WVS7", "included", "WVS7 (2019) n=1200, full 5/5 [SEA]"),
    "Russia":         PoolSource("Russia",         643, "WVS7", "included", "WVS7 (2017) n=1810, full 5/5"),
    "Serbia":         PoolSource("Serbia",         688, "WVS7", "included", "WVS7 (2017) n=1046, full 5/5"),
    "Singapore":      PoolSource("Singapore",      702, "WVS7", "included", "WVS7 (2020) n=2012, full 5/5 [SEA]"),
    "South Korea":    PoolSource("South Korea",    410, "WVS7", "included", "WVS7 (2018) n=1245, full 5/5"),
    "Taiwan ROC":     PoolSource("Taiwan ROC",     158, "WVS7", "included",
                                  "Romano 'Taiwan'. WVS7 (2019) n=1223, full 5/5"),
    "Turkey":         PoolSource("Turkey",         792, "WVS7", "included", "WVS7 (2018) n=2415, full 5/5"),
    "United States":  PoolSource("United States",  840, "WVS7", "included", "WVS7 (2017) n=2596, full 5/5"),
    "Venezuela":      PoolSource("Venezuela",      862, "WVS7", "included", "WVS7 (2021) n=1190, full 5/5"),
    # --- 7 European nations absent from WVS7 -> EVS-5 (2017-2020) round ---
    "Finland":        PoolSource("Finland",        246, "EVS2017", "included", "EVS2017 n=1199, full 5/5"),
    "Hungary":        PoolSource("Hungary",        348, "EVS2018", "included", "EVS2018 n=1514, full 5/5"),
    "Italy":          PoolSource("Italy",          380, "EVS2018", "included", "EVS2018 n=2277, full 5/5"),
    "Poland":         PoolSource("Poland",         616, "EVS2017", "included", "EVS2017 n=1352, full 5/5"),
    "Portugal":       PoolSource("Portugal",       620, "EVS2020", "included",
                                  "EVS-5 fieldwork 2020 (S020=2020); EVS2020 n=1215, full 5/5"),
    "Spain":          PoolSource("Spain",          724, "EVS2017", "included", "EVS2017 n=1209, full 5/5"),
    "Sweden":         PoolSource("Sweden",         752, "EVS2017", "included", "EVS2017 n=1194, full 5/5"),
}


def parochialism_nations() -> list[str]:
    """The 40 included parochialism nations -- Romano's full anchored set (nations
    with both a Romano baseline and a time-matched IVS seed). None dropped for
    coverage; all carry the full 5/5 primary battery. See PAROCHIALISM_SOURCES."""
    return [n for n, s in PAROCHIALISM_SOURCES.items() if s.status == "included"]


# --------------------------------------------------------------------------- #
# Layer 2c: single-wave variable codes  (reference for non-IVS workflows)
# --------------------------------------------------------------------------- #
# If you download single-wave releases instead of the IVS trend file, the codes
# differ from IVS_VARS. Kept for reference; pass one of these to normalize_from_row
# via `varmap=`. [VERIFY all codes.]
SINGLE_WAVE_VARS: dict[str, dict[str, str]] = {
    "WVS7": {  # best-documented; prototyping only, NOT a validation wave
        "generalized_trust": "Q57",
        "trust_family": "Q58", "trust_neighborhood": "Q59", "trust_known": "Q60",
        "trust_strangers": "Q61", "trust_other_religion": "Q62", "trust_other_nationality": "Q63",
        "conf_police": "Q69", "conf_courts": "Q70",
        "just_benefits": "Q177", "just_fare": "Q178", "just_taxes": "Q180", "just_bribe": "Q181",
        "age": "Q262", "sex": "Q260", "education": "Q275", "town_size": "G_TOWNSIZE",
        "trust_first_time_met": "Q64", "just_violence": "Q191", "conf_government": "Q71",
    },
    "WVS5": {  # 2005-2009 single-wave release. [VERIFY all codes]
        "generalized_trust": "V23",
        "trust_family": "V126", "trust_neighborhood": "V127", "trust_known": "V128",
        "trust_strangers": "V129", "trust_other_religion": "V130", "trust_other_nationality": "V131",
        "conf_police": "V138", "conf_courts": "V139",
        "just_benefits": "V198", "just_fare": "V199", "just_taxes": "V200", "just_bribe": "V201",
        "age": "V237", "sex": "V235", "education": "V238", "town_size": "V255",
        "trust_first_time_met": "V132", "just_violence": "V207", "conf_government": "V140",
    },
}


