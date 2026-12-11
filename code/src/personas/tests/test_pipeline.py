"""
Invariant tests for the persona pipeline. Run with: python -m pytest  (or python test_pipeline.py)

Covers the design guarantees that matter most:
  1. anti-circularity     — no behaviour field; no outcome term in any rendered seed
  2. label policy         — society absent by default, present only when requested
  3. granularity          — verbatim transmits the actual numeric value; graded doesn't
  4. distance metric      — within-society < cross-society; dyad/group well defined
  5. sampling             — stratum filter + small-cell warnings
  6. normalization        — raw row -> Respondent, missing-data handling
"""
import math
import random

from personas.render import render_seed
from personas.respondent import Respondent, normalize_from_row
from games.value_distance import ValueSpace, group_distance, euclidean
from personas.sampling import sample_personas, student_like, national
from personas.codebook import (
    ITEMS, IVS_VARS, SINGLE_WAVE_VARS, POOL_SOURCES, PRIMARY_SEED,
    items_for, common_seed,
)
from personas.examples import ATHENS_LIKE, ATHENS_LIKE_2, COPENHAGEN_LIKE, ALL


def test_seed_items_carry_no_behaviour():
    # every item we seed on must be an upstream construct, never an outcome
    assert all(i.construct in ("trust", "ingroup", "outgroup", "institutions", "civic")
               for i in ITEMS.values())


# 2. label policy ------------------------------------------------------------
def test_own_nationality_always_rendered():
    # Persona-redesign locked decision (Khang, 2026-07-20): the persona ALWAYS
    # states its own nationality as part of the sociodemographic block -- the
    # label-free experimental arm suppresses only the PARTNER's label (shown
    # elsewhere, by the game/prompt layer, not by render_seed), never the
    # self-persona's own nationality. Supersedes the old label-free-by-default
    # invariant (render_seed used to omit "You are from X." entirely unless
    # include_label=True; now nationality is unconditional and include_label/
    # label only pick WHICH nationality string is shown -- true vs swapped).
    seed = render_seed(ATHENS_LIKE)                      # default include_label=False
    assert "from Greece" in seed

def test_congruent_label_when_requested():
    seed = render_seed(ATHENS_LIKE, include_label=True)  # label=None -> own society
    assert "from Greece" in seed

def test_swapped_label_for_mechanism_control():
    seed = render_seed(ATHENS_LIKE, include_label=True, label="Denmark")
    assert "from Denmark" in seed
    assert "Greece" not in seed


# 2b. country-label factorial (experiments/value-seeding-order-label-factorial.md) ------
def test_cell1_label_only_renders_no_value_clauses():
    """Cell 1: label + demographics, NO value clauses (items=frozenset(), not None).

    An empty frozenset must NOT be coerced to "full battery" anywhere in the renderer —
    that would render every value the respondent has, defeating the no-values cell.
    """
    seed = render_seed(ATHENS_LIKE, include_label=True, items=frozenset())
    assert "from Greece" in seed          # label present
    assert "27-year-old" in seed          # demographics present
    # every value-battery lead-in must be absent (civic/institutional/trust clauses)
    for lead in ("On whether everyday rule-breaking", "On public institutions",
                 "When it comes to other people"):
        assert lead not in seed, f"cell 1 leaked a value clause via {lead!r}: {seed}"
    # and no verbatim numeric answer at all (belt-and-suspenders on the same
    # guarantee -- "you answered" is the pre-2026-07-22 raw-dump phrase, no
    # longer emitted anywhere; "/10)" is item 10's post-fix score-in-parens
    # marker, so this check stays meaningful rather than vacuously true)
    assert "you answered" not in seed
    assert "/10)" not in seed


def test_cell1_distinct_from_seed_mode_none():
    """Cell 1 (frozenset items, include_label) keeps demographics; seed_mode='none' at the
    environment layer strips them entirely (NOSEED_BLOCK2) — the two must not collapse."""
    cell1_seed = render_seed(ATHENS_LIKE, include_label=True, items=frozenset())
    assert "27-year-old" in cell1_seed and "man" in cell1_seed


def test_cell3_label_and_values_both_present():
    """Cell 3: label + demographics + the PRIMARY_SEED value clauses."""
    from personas.codebook import PRIMARY_SEED
    seed = render_seed(ATHENS_LIKE, include_label=True, items=PRIMARY_SEED)
    assert "from Greece" in seed
    assert "27-year-old" in seed
    # a verbatim value clause is present -- items 10-12's rendering fix
    # (2026-07-22) replaced the old "you answered N" dump with a bin phrase +
    # score-in-parens (matching items 1/3/5's style); "/10)" is the marker now.
    assert "/10)" in seed


def test_none_items_is_full_battery_not_coerced_from_empty():
    """Sanity: items=None (full battery) and items=frozenset() (nothing) render
    differently — the None/empty distinction the renderer's contract depends on."""
    full = render_seed(ATHENS_LIKE, items=None)
    empty = render_seed(ATHENS_LIKE, items=frozenset())
    assert full != empty
    assert "/10)" in full
    assert "/10)" not in empty


# 3. granularity -------------------------------------------------------------
def test_verbatim_transmits_numeric_value():
    # just_fare = 6 must appear literally in verbatim mode, not in graded
    seed_v = render_seed(ATHENS_LIKE, granularity="verbatim")
    seed_g = render_seed(ATHENS_LIKE, granularity="graded")
    assert "(6/10)" in seed_v
    assert "(6/10)" not in seed_g  # graded bins it away

def test_verbatim_distinguishes_close_values():
    # two respondents differing by one Likert step must render differently in verbatim
    r_lo = Respondent(society="X", values={"just_taxes": 5})
    r_hi = Respondent(society="X", values={"just_taxes": 6})
    assert render_seed(r_lo, granularity="verbatim") != render_seed(r_hi, granularity="verbatim")


def test_generalized_trust_binary_mapping_not_inverted():
    # A165 is binary; lock the direction so the hand-mapped option text can never silently
    # invert. Official .dta value labels: 1 = "Most people can be trusted", 2 = "Can't be
    # too careful". Code 2 = LOW trust = the expected high-AP direction.
    from personas.codebook import ITEMS
    opt = ITEMS["generalized_trust"].option_text
    assert "trust" in opt[1].lower() and "careful" in opt[2].lower()
    s1 = render_seed(Respondent(society="X", values={"generalized_trust": 1}), granularity="verbatim").lower()
    s2 = render_seed(Respondent(society="X", values={"generalized_trust": 2}), granularity="verbatim").lower()
    assert "can be trusted" in s1 and "careful" not in s1
    assert "careful" in s2 and "can be trusted" not in s2


# 4. distance ----------------------------------------------------------------
def test_within_society_less_than_cross_society():
    space = ValueSpace.fit(ALL)
    within = group_distance([ATHENS_LIKE, ATHENS_LIKE_2], space)        # two Greeks
    cross = group_distance([ATHENS_LIKE, COPENHAGEN_LIKE], space)       # Greek + Dane
    assert within < cross, (within, cross)

def test_single_respondent_zero_distance():
    space = ValueSpace.fit(ALL)
    assert group_distance([ATHENS_LIKE], space) == 0.0

def test_within_society_nonzero():
    # real respondents are never zero-distance (the continuous value-distance axis)
    space = ValueSpace.fit(ALL)
    assert group_distance([ATHENS_LIKE, ATHENS_LIKE_2], space) > 0.0

# 4b. renderer/distance consistency + missingness (items 50a, 50b, 56) ---------
def test_all_trust_items_rendered_verbatim():
    # the three items previously dropped must now affect the verbatim seed (50a)
    base = {"trust_family": 1, "trust_neighborhood": 1, "trust_known": 1,
            "trust_strangers": 1, "trust_other_religion": 1, "trust_other_nationality": 1}
    r0 = render_seed(Respondent(society="X", values=base), granularity="verbatim")
    for k in ("trust_neighborhood", "trust_known", "trust_other_religion"):
        r1 = render_seed(Respondent(society="X", values={**base, k: 4}), granularity="verbatim")
        assert r0 != r1, f"{k} not reflected in verbatim seed"

def test_value_space_defaults_to_primary_seed():
    # cross-pool distance runs on the uniform primary seed, not the patchy full battery
    assert set(ValueSpace.fit(ALL).keys) == PRIMARY_SEED

def test_distance_available_case_for_missing_item():
    # a missing item is handled available-case (not imputed to mean / not NaN-propagating)
    space = ValueSpace.fit(ALL)
    full = space.transform(Respondent(society="X", values={"generalized_trust": 1, "just_taxes": 1,
                           "just_benefits": 1, "just_fare": 1, "just_bribe": 1}))
    notax = space.transform(Respondent(society="X", values={"generalized_trust": 2,  # differs on a shared dim
                            "just_benefits": 1, "just_fare": 1, "just_bribe": 1}))  # taxes absent
    d = euclidean(full, notax)
    assert not math.isnan(d) and d > 0

def test_items_for_respects_source_coverage():
    assert "just_benefits" not in items_for("EVS2008", "primary")   # EVS lacks benefits
    assert "just_taxes" in items_for("EVS2008", "primary")
    assert "just_taxes" not in items_for("WVS4", "primary")         # Saudi lacks taxes
    assert "trust_family" in items_for("WVS5", "all")               # full battery only in WVS5

def test_common_seed_strict_intersection():
    # robustness-check set: items present in every source (item 56b)
    strict_all = set(common_seed(("WVS5", "EVS2008", "WVS4")))
    assert strict_all == {"generalized_trust", "just_fare", "just_bribe"}   # Saudi drops taxes, EVS drops benefits
    # excluding Saudi restores taxes
    assert "just_taxes" in common_seed(("WVS5", "EVS2008"))

def test_render_primary_seed_uniform_prompt():
    # restricting to PRIMARY_SEED drops auxiliary constructs so prompts are uniform (56)
    seed = render_seed(ATHENS_LIKE, items=PRIMARY_SEED)
    assert "neighbourhood" not in seed and "police" not in seed   # auxiliary dropped
    assert "taxes" in seed and "bribe" in seed                    # civic kept


# 5. sampling ----------------------------------------------------------------
def test_student_like_filter():
    young_higher = Respondent(society="X", age=25, education="higher")
    old_lower = Respondent(society="X", age=55, education="lower")
    assert student_like(young_higher)
    assert not student_like(old_lower)

def test_sampling_small_cell_warning():
    pool = [ATHENS_LIKE, ATHENS_LIKE_2]  # tiny eligible cell
    drawn, report = sample_personas(pool, n=10, predicate=student_like,
                                    rng=random.Random(0))
    assert report.n_drawn <= report.n_available
    assert any("small stratum" in w for w in report.warnings)

def test_national_frame_takes_all():
    drawn, report = sample_personas(ALL, n=3, predicate=national, rng=random.Random(0))
    assert report.n_available == 3


# 6. normalization -----------------------------------------------------------
def test_normalize_from_row_ivs():
    # IVS harmonized codes (the default map): A165 trust, F116 taxes, E069_17 courts.
    row = {"A165": 1, "G007_18_B": 1, "G007_35_B": 4, "E069_17": 3, "F116": 2,
           "X003": 40, "X001": 2}
    r = normalize_from_row(row, society="Testland", respondent_id="t1")
    assert r.society == "Testland" and r.sex == "woman" and r.age == 40
    assert r.values["generalized_trust"] == 1
    assert r.values["just_taxes"] == 2
    assert r.values["conf_courts"] == 3

def test_normalize_handles_missing_sentinels():
    row = {"A165": -2, "F116": 5, "X003": 33, "X001": 1}  # trust is missing sentinel
    r = normalize_from_row(row, society="Testland")
    assert "generalized_trust" not in r.values   # dropped
    assert r.values["just_taxes"] == 5

def test_single_wave_varmap_still_works():
    # passing a SINGLE_WAVE_VARS map handles non-IVS (single-wave) releases
    row = {"Q57": 1, "Q180": 2, "Q262": 40, "Q260": 2}
    r = normalize_from_row(row, society="Testland", varmap=SINGLE_WAVE_VARS["WVS7"])
    assert r.values["generalized_trust"] == 1 and r.values["just_taxes"] == 2

def test_empty_varmap_raises():
    try:
        normalize_from_row({}, society="X", varmap={})
    except ValueError as e:
        assert "empty" in str(e).lower()
    else:
        assert False, "expected ValueError for empty variable map"

def test_pool_sources_cover_all_16_pools():
    assert len(POOL_SOURCES) == 16
    # Riyadh + Muscat are human-side anchors only (items 18, 55); 14 pools simulated.
    assert POOL_SOURCES["Muscat"].source is None
    assert POOL_SOURCES["Riyadh"].status == "anchor_only"
    assert POOL_SOURCES["Athens"].source == "EVS2008"



# --- allow running without pytest ---
if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for fn in fns:
        try:
            fn(); passed += 1; print(f"  PASS  {fn.__name__}")
        except Exception:
            failed += 1; print(f"  FAIL  {fn.__name__}"); traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed")
    print("\ncodebook readiness:"())
