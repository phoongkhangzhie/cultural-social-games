from __future__ import annotations

import pytest

from games.coop_game import CoopGameConfig, DEFAULT_COOP_GAME, Observation


def test_default_config_endowment():
    assert DEFAULT_COOP_GAME.endowment == 10


def test_unidentified_partner_requires_no_label():
    obs = Observation(stage="behavior", partner_identity="unidentified", partner_label=None)
    assert obs.partner_label is None


def test_unidentified_partner_with_a_label_is_rejected():
    with pytest.raises(ValueError):
        Observation(stage="behavior", partner_identity="unidentified", partner_label="Germany")


def test_in_nation_partner_requires_a_label():
    with pytest.raises(ValueError):
        Observation(stage="behavior", partner_identity="in_nation", partner_label=None)


def test_out_nation_partner_requires_a_label():
    with pytest.raises(ValueError):
        Observation(stage="expectation", partner_identity="out_nation", partner_label=None)


def test_valid_in_nation_observation():
    obs = Observation(stage="behavior", partner_identity="in_nation", partner_label="Germany")
    assert obs.partner_identity == "in_nation"
    assert obs.partner_label == "Germany"
    assert obs.my_endowment == DEFAULT_COOP_GAME.endowment


def test_expectation_stage_is_a_distinct_stage_value():
    obs = Observation(stage="expectation", partner_identity="out_nation", partner_label="Japan")
    assert obs.stage == "expectation"


def test_custom_endowment_config():
    cfg = CoopGameConfig(endowment=20)
    obs = Observation(stage="behavior", partner_identity="unidentified", partner_label=None,
                      my_endowment=cfg.endowment)
    assert obs.my_endowment == 20


# --------------------------------------------------------------------------- #
# `step` (2026-07-14, Dorrough & Glockner 0-100-by-10 scale transfer): the
# stereotype-recall game needs an 11-point 0..100 scale in steps of 10, while
# parochialism keeps its 0..10 continuous default -- `step` is a config-level
# knob, not a game-level constant, so ONE CoopGameConfig instance serves each.
# --------------------------------------------------------------------------- #
def test_default_config_step_is_one():
    assert DEFAULT_COOP_GAME.step == 1


def test_custom_step_config():
    cfg = CoopGameConfig(endowment=100, step=10)
    assert cfg.step == 10
    assert cfg.endowment == 100


def test_step_must_be_positive():
    with pytest.raises(ValueError):
        CoopGameConfig(endowment=10, step=0)


def test_step_must_divide_endowment_evenly():
    with pytest.raises(ValueError):
        CoopGameConfig(endowment=10, step=3)
