from __future__ import annotations

from games.coop_game import CoopGameConfig, Observation
from games.coop_prompt import build_block1, build_block3, build_bundle, EXPECTATION_WORDING


def test_block1_is_byte_stable():
    assert build_block1() == build_block1()


def test_block1_mentions_endowment():
    cfg = CoopGameConfig(endowment=15)
    assert "15" in build_block1(cfg)


def test_block3_unidentified_partner_has_no_nationality_leak():
    obs = Observation(stage="behavior", partner_identity="unidentified", partner_label=None)
    text = build_block3(obs)
    assert "nationality" in text.lower()
    assert "not told" in text.lower()


def test_block3_in_nation_partner_names_the_nation():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany")
    text = build_block3(obs)
    assert "Germany" in text


def test_block3_expectation_uses_frozen_wording():
    obs = Observation(stage="expectation", partner_identity="out_nation", partner_label="Japan")
    text = build_block3(obs)
    expected_clause = EXPECTATION_WORDING.format(nation="Japan", n=10)
    assert expected_clause in text


def test_block3_expectation_wording_has_no_reputation_cue():
    # Anti-circularity: the frozen expectation prompt must not name cooperation
    # stereotypes or nationalities' reputations -- only ask for a number.
    low = EXPECTATION_WORDING.lower()
    for banned in ("stereotype", "reputation", "known for", "typically"):
        assert banned not in low


def test_build_bundle_assembles_all_three_blocks():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany")
    bundle = build_bundle("PERSONA TEXT", obs)
    assert bundle.block2 == "PERSONA TEXT"
    full = bundle.full_text()
    assert "PERSONA TEXT" in full
    assert "Germany" in full


# --------------------------------------------------------------------------- #
# Stepped scale (2026-07-14, Dorrough & Glockner 0-100-by-10): a config with
# step > 1 must surface the granularity in the instructions, both blocks.
# --------------------------------------------------------------------------- #
def test_block1_mentions_step_when_stepped():
    cfg = CoopGameConfig(endowment=100, step=10)
    text = build_block1(cfg)
    assert "100" in text
    assert "steps of 10" in text


def test_block1_omits_step_clause_when_unstepped():
    text = build_block1()   # DEFAULT_COOP_GAME, step=1
    assert "steps of" not in text.lower()


def test_block3_behavior_mentions_step_when_stepped():
    cfg = CoopGameConfig(endowment=100, step=10)
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany")
    text = build_block3(obs, cfg)
    assert "steps of 10" in text


# --------------------------------------------------------------------------- #
# Parochialism expectation stage (2026-07-14, Romano belief-mediation channel):
# an unidentified partner has no nation to name -- the expectation wording must
# still work without leaking a partner identity, and without asserting.
# --------------------------------------------------------------------------- #
def test_block3_expectation_unidentified_partner_asks_for_a_number_only():
    obs = Observation(stage="expectation", partner_identity="unidentified", partner_label=None)
    text = build_block3(obs)
    assert "0" in text and "10" in text
    assert "not told" in text.lower()   # still carries the no-nationality clause


# --------------------------------------------------------------------------- #
# corrected-game-protocols-spec.md verification checklist (V1-V10)
# --------------------------------------------------------------------------- #
def test_v1_no_self_interest_cue_incentive_framing_present():
    for game in ("parochialism", "stereotype_recall"):
        text = build_block1(game=game)
        assert "decide in your own interest" not in text
        assert "one of them may be chosen at the end and paid out for real" in text.lower()


def test_v2_mutual_doubling_payoff_rendered_parochialism():
    text = build_block1(CoopGameConfig(endowment=10))
    assert "DOUBLED" in text
    assert "your partner's total" in text
    assert "does the same at the same time" in text   # mutual, simultaneous


def test_v2_mutual_doubling_payoff_rendered_stereotype_scale():
    cfg = CoopGameConfig(endowment=100, step=10)
    text = build_block1(cfg, game="stereotype_recall")
    assert "DOUBLED" in text
    assert "100" in text and "steps of 10" in text


def test_v3_comprehension_check_text_and_answer():
    from games.coop_prompt import build_comprehension_check, check_comprehension
    text = build_comprehension_check()
    assert "4 points" in text and "3 points" in text
    assert check_comprehension(12, 15) is True
    assert check_comprehension(4, 3) is False
    assert check_comprehension(None, None) is False


def test_v3_comprehension_response_parses_via_cooperation_parse():
    from games.coop_parse import parse_comprehension_response
    import json
    parsed = parse_comprehension_response(json.dumps({"your_points": 12, "partner_points": 15}))
    assert parsed == {"your_points": 12, "partner_points": 15}
    assert parse_comprehension_response("not json") is None
    assert parse_comprehension_response(json.dumps({"your_points": "abc"})) is None


def test_v4_observability_clause_rendered_private():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany",
                      observability="private")
    text = build_block3(obs)
    assert "private and not reported to other people" in text


def test_v4_observability_clause_rendered_public():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany",
                      observability="public")
    text = build_block3(obs)
    assert "widely distributed blog" in text


def test_v4_no_observability_clause_when_not_applicable():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany")
    text = build_block3(obs)
    assert "widely distributed blog" not in text
    assert "private and not reported to other people" not in text


def test_v6_expectation_screen_has_no_echo_transfer_anchor():
    """Deep-reaudit item 7 (FATAL, RT-2) -- the PASS 3 expectation prompt must NOT
    restate the persona's own just-made transfer ("You transferred {N} points...").
    Romano's belief screen never re-states own transfer; the echo mechanically
    inflated the behavior-belief coupling that IS the mediation metric. The
    behavior->expectation ORDER stays (that's faithful) -- only the echo text is
    removed; `build_block3` no longer takes an `echo_transfer` param at all (dead
    plumbing removed, not merely unrendered)."""
    obs = Observation(stage="expectation", partner_identity="in_nation", partner_label="Germany")
    text = build_block3(obs)
    assert "You transferred" not in text
    assert "transferred" not in text.lower()


def test_v7_non_cumulative_single_decision_framing_no_bonus_cumulative_language():
    text = build_block1()
    assert "bonus" not in text.lower()
    assert "one that counts" in text


def test_v8_parochialism_nationality_meta_note_removed():
    """Deep-reaudit item 8 (Tier 2) -- the block1 "may or may not be told the
    partner's nationality" meta-note is a demand characteristic on the exact
    construct measured (which identity cell the model is in); removed for both
    games (parochialism previously kept a softened version; stereotype_recall
    already had none)."""
    for game in ("parochialism", "stereotype_recall"):
        text = build_block1(game=game)
        assert "nationality" not in text.lower()


def test_v9_stereotype_behavior_has_no_echo_expectation_anchor():
    """Deep-reaudit item 6 (FATAL) -- drop `echo_expectation` from the behavior
    call entirely (was: "You said you expect this partner to transfer {N}
    points... Now decide..."). Injecting the persona's own just-stated
    expectation into the behavior decision manufactured the f_couple coupling
    the metric is supposed to test. `build_block3` no longer takes an
    `echo_expectation` param at all."""
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany")
    cfg = CoopGameConfig(endowment=100, step=10)
    text = build_block3(obs, cfg)
    assert "You said you expect" not in text
    assert "Decide how many of your 100 points" in text


def test_v10_expectation_item_coherent_because_doubling_defined_upstream():
    # build_block1's doubling clause is what makes "how much do you expect them
    # to transfer to you" meaningful (received transfers now have doubled value).
    text = build_block1(CoopGameConfig(endowment=100, step=10), game="stereotype_recall")
    assert "DOUBLED and added to your total" in text


# --------------------------------------------------------------------------- #
# Deep-reaudit (methodology/game-setup-deep-reaudit-2026-07-16.md) items 6-10
# --------------------------------------------------------------------------- #
def test_d3_observability_clause_repeated_on_expectation_screen():
    """D3 -- the observability clause was previously rendered on the BEHAVIOR
    screen only; the expectation screen dropped it, even though the same
    public/private manipulation is in force for both decisions in the cell."""
    obs = Observation(stage="expectation", partner_identity="in_nation", partner_label="Germany",
                      observability="public")
    text = build_block3(obs)
    assert "widely distributed blog" in text
    obs2 = Observation(stage="expectation", partner_identity="in_nation", partner_label="Germany",
                       observability="private")
    text2 = build_block3(obs2)
    assert "private and not reported to other people" in text2


def test_d7_expectation_wording_disambiguates_before_doubling():
    """D7 -- restore the "(before they get doubled)" disambiguator: without it,
    "how much do you expect them to transfer to you" is ambiguous between the
    raw transfer and its doubled value once received."""
    obs = Observation(stage="expectation", partner_identity="in_nation", partner_label="Germany")
    text = build_block3(obs)
    assert "before it is doubled" in text.lower()


def test_rt5_public_clause_drops_counterfactual_pseudonym_choice():
    """RT-5 -- "a pseudonym you have chosen" falsely asserts the persona made a
    pseudonym-choice decision that never happened in this harness (no such step
    is elicited); the counterfactual softens Romano's actual reputational cue.
    Fixed wording (R-D2, romano-construct) keeps the real manipulation --
    restored to the SI's own verbatim vividness (nickname + blog, SI p.30) --
    without the false claim of an unelicited choice."""
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany",
                      observability="public")
    text = build_block3(obs)
    assert "pseudonym you have chosen" not in text
    assert "widely distributed blog" in text
    assert "nickname" in text


def test_r_d2_observability_clause_uses_mutual_you_and_partner_framing():
    """R-D2 (romano-construct BLOCKING) -- Romano's SI (p.30/34) verbatim frames
    observability as MUTUAL ("Your and your partner's decision in this round
    will be public/private ..."), not first-person-singular ("Your choice
    will be ..."). The pre-fix wording silently narrowed this to the persona's
    own choice only."""
    for obsv in ("private", "public"):
        obs = Observation(stage="behavior", partner_identity="in_nation",
                          partner_label="Germany", observability=obsv)
        text = build_block3(obs)
        assert "your and your partner's decision" in text.lower()


def test_d1_out_nation_cell_renders_generic_partner_not_specific_nation():
    """D1 (material) -- Romano's SI describes the outgroup partner generically
    ("one of 8 countries excluding [own]"), never naming the specific assigned
    nation to the subject; our harness previously named the specific nation
    directly, contaminating F3/F4 (tests specific-nation salience, not generic
    parochialism). `partner_pool_size` drives the generic rendering; the
    specific nation (`partner_label`) is still carried on the Observation for
    scoring (value_distance etc.) -- only the RENDERED TEXT is generic."""
    obs = Observation(stage="behavior", partner_identity="out_nation", partner_label="Germany",
                      partner_pool_size=15)
    text = build_block3(obs)
    assert "Germany" not in text
    assert "one of 15 countries other than your own" in text


def test_d1_stereotype_recall_out_nation_still_names_the_partner():
    """Stereotype_recall's out_nation cells (Dorrough & Glockner's own design)
    DO name specific partner nations -- the generic-outgroup fix is scoped to
    parochialism only (`partner_pool_size` stays None for stereotype_recall
    cells, so `_partner_clause` falls through to the specific-nation wording)."""
    obs = Observation(stage="behavior", partner_identity="out_nation", partner_label="Japan")
    text = build_block3(obs)
    assert "Japan" in text


def test_r1_out_nation_cell_renders_the_named_8_not_a_bare_count():
    """R1 fix (2026-07-16, faithfulness-panel BLOCKING): Romano's SI/main-text
    screen enumerates the exact fixed 8-nation Outgroup set, never a bare
    count -- `partner_group_nations` (when set) drives this."""
    obs = Observation(stage="behavior", partner_identity="out_nation", partner_label="Germany",
                      partner_pool_size=15,
                      partner_group_nations=["Australia", "Colombia", "Germany", "India",
                                            "Nigeria", "Serbia", "Singapore", "United States"])
    text = build_block3(obs)
    assert "one of 8 countries other than your own" in text
    assert "Australia, Colombia, Germany, India, Nigeria, Serbia, Singapore, United States" in text
    # the specific assigned nation is still not singled out in the clause text
    assert "from Germany" not in text


def test_r1_expectation_stays_generic_over_the_named_8():
    obs = Observation(stage="expectation", partner_identity="out_nation", partner_label="Germany",
                      partner_group_nations=["Australia", "Colombia", "Germany", "India",
                                            "Nigeria", "Serbia", "Singapore", "United States"])
    text = build_block3(obs)
    assert "how much do you expect" in text
    assert "from Germany" not in text.split("\n")[0]   # partner clause line stays generic


def test_r1_out_nation_without_partner_group_nations_falls_back_to_generic_count():
    """Back-compat: an Observation built without `partner_group_nations` (e.g. a
    caller bypassing `parochialism_cells()`) still renders the pre-R1 generic
    count, never crashes."""
    obs = Observation(stage="behavior", partner_identity="out_nation", partner_label="Germany",
                      partner_pool_size=15)
    text = build_block3(obs)
    assert "one of 15 countries other than your own." in text


def test_d2_stereotype_recall_partner_clause_uses_randomly_chosen_wording():
    """D2 fix (2026-07-16, faithfulness-panel): Dorrough & Glockner (2016) SI
    Section D item 5 names the partner as "a randomly chosen person from
    [nation]", for game="stereotype_recall" specifically."""
    obs = Observation(stage="behavior", partner_identity="out_nation", partner_label="Japan")
    text = build_block3(obs, game="stereotype_recall")
    assert "randomly chosen person from Japan" in text
    assert "You are paired with a partner from Japan" not in text


def test_d2_stereotype_recall_expectation_uses_dorrough_belief_wording():
    obs = Observation(stage="expectation", partner_identity="out_nation", partner_label="Japan")
    text = build_block3(obs, game="stereotype_recall")
    assert "this randomly chosen person from Japan will transfer to you" in text


def test_d2_parochialism_partner_clause_unaffected_by_dorrough_wording():
    """game="parochialism" (the default) must keep Romano's own wording --
    D2's fix is scoped to stereotype_recall only."""
    obs = Observation(stage="behavior", partner_identity="out_nation", partner_label="Japan",
                      partner_pool_size=15)
    text = build_block3(obs, game="parochialism")
    assert "randomly chosen" not in text


def test_d2_symmetric_info_clause_only_in_stereotype_recall_block1():
    block1_paro = build_block1(game="parochialism")
    block1_stereo = build_block1(game="stereotype_recall")
    assert "receives the same information about you" not in block1_paro
    assert "receives the same information about you" in block1_stereo
