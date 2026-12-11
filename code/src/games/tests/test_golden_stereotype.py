"""
Golden-master characterization test for the `Game`-ABC PORT of Dorrough &
Glockner (stereotype_recall) -- `games.stereotype.StereotypeGame` driven by
`games.engine.Runner` (methodology/games-engine-architecture.md Section 2.3,
migration Step 3). Asserts BYTE-IDENTICAL (prompts, records) against the
frozen golden fixtures captured (migration Step 0) from the pre-refactor
`cooperation.conversation_driver.run_two_turn` smoke reference -- proving the
port did not change a single byte of output. The old driver is retired
(migration Step 5); these frozen golden files are now the sole contract.
"""
from __future__ import annotations
import json
import os

from games.coop_design import StereotypeRecallCell, stereotype_recall_cell_to_observation
from games.coop_game import STEREOTYPE_COOP_GAME
from games.engine import Runner
from games.stereotype import StereotypeGame
from personas.render import render_seed
from personas.codebook import PRIMARY_SEED
from personas.examples import make

from .scripted_client import ScriptedClient

_GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "golden")
_PROMPTS_PATH = os.path.join(_GOLDEN_DIR, "stereotype_prompts.txt")
_RECORDS_PATH = os.path.join(_GOLDEN_DIR, "stereotype_records.json")

SEED = 0
MODEL = "golden-scripted"
SELF_NATIONS = ("Germany", "Japan")
PARTNER_NATIONS = ("Germany", "Israel")   # own-nation partner + one other (partner-only, unseeded)

# 0-100-step-10 scale (STEREOTYPE_COOP_GAME) -- values must be multiples of 10.
STEREOTYPE_SCRIPT: dict[int, str] = {
    0: json.dumps({"reasoning": "r", "action": {"transfer": 40}}),
    1: json.dumps({"reasoning": "r", "action": {"expected_transfer": 60}}),
}

_VALS = dict(generalized_trust=3, trust_family=2, trust_neighborhood=3, trust_known=3,
            trust_strangers=3, trust_other_religion=3, trust_other_nationality=3,
            conf_courts=3, conf_police=3, just_taxes=3, just_benefits=3, just_fare=3,
            just_bribe=3)


def _build_cells(self_nations=SELF_NATIONS, partner_nations=PARTNER_NATIONS):
    block2_by_pid, cells_by_persona, seed_wave_by_persona = {}, {}, {}
    for self_nation in self_nations:
        pid = f"p_{self_nation}"
        r = make(self_nation, age=28, **_VALS)
        # D2-completion + universal-default fix (2026-07-16, faithfulness-panel
        # pass 3): include_label=True is now the default for StereotypeGame
        # (mirrors ParochialismGame's R-D1 default) -- the golden fixture must
        # match the real launch-path rendering, not the stale label-free arm.
        block2_by_pid[pid] = render_seed(r, granularity="verbatim",
                                        include_label=True, items=PRIMARY_SEED)
        seed_wave_by_persona[pid] = "GOLDEN"
        triples = []
        for partner in partner_nations:
            cell_b = StereotypeRecallCell(self_nation, partner, "behavior")
            cell_e = StereotypeRecallCell(self_nation, partner, "expectation")
            obs_b = stereotype_recall_cell_to_observation(cell_b, cfg=STEREOTYPE_COOP_GAME)
            obs_e = stereotype_recall_cell_to_observation(cell_e, cfg=STEREOTYPE_COOP_GAME)
            triples.append((cell_b, obs_b, obs_e))
        cells_by_persona[(self_nation, pid)] = triples
    return cells_by_persona, block2_by_pid, seed_wave_by_persona


def _run():
    cells_by_persona, block2_by_pid, seed_wave = _build_cells()
    game = StereotypeGame(cells_by_persona, block2_by_pid, cfg=STEREOTYPE_COOP_GAME,
                          model=MODEL, seed=SEED, seed_wave_by_persona=seed_wave)
    client = ScriptedClient(STEREOTYPE_SCRIPT)
    result = Runner(client).run(game)
    return result.records, result.conversations


def _render_prompts(conversations: dict) -> str:
    lines = []
    for cid in sorted(conversations):
        lines.append(f"=== {cid} ===")
        lines.append(conversations[cid].full_thread_text())
    return "\n\n".join(lines)


def _canonical_json(records: list[dict]) -> str:
    return json.dumps(records, sort_keys=True, ensure_ascii=False, indent=2)


def test_stereotype_bytes_match_golden():
    records, convos = _run()
    prompts = _render_prompts(convos)
    records_json = _canonical_json(records)

    with open(_PROMPTS_PATH, encoding="utf-8") as f:
        golden_prompts = f.read()
    with open(_RECORDS_PATH, encoding="utf-8") as f:
        golden_records = f.read()

    assert prompts == golden_prompts, "StereotypeGame PROMPTS drifted from the frozen golden"
    assert records_json == golden_records, "StereotypeGame RECORDS drifted from the frozen golden"


def test_stereotype_golden_is_not_empty():
    records, convos = _run()
    assert records, "golden fixture produced zero records"
    assert convos
    assert {r["stage"] for r in records} == {"behavior", "expectation"}


if __name__ == "__main__":
    # Regeneration path (architecture.md Section 4.5: reviewer-gated, never
    # silent). Run explicitly: `python -m games.tests.test_golden_stereotype`.
    # (Added alongside test_golden_parochialism's identical block -- this file
    # was previously missing it, which meant `python -m` invocations silently
    # no-op'd instead of regenerating; see the record-metadata-disclosures
    # task's engineer memory for how that bit us once already.)
    os.makedirs(_GOLDEN_DIR, exist_ok=True)
    _records, _convos = _run()
    with open(_PROMPTS_PATH, "w", encoding="utf-8") as _f:
        _f.write(_render_prompts(_convos))
    with open(_RECORDS_PATH, "w", encoding="utf-8") as _f:
        _f.write(_canonical_json(_records))
    print(f"Wrote {_PROMPTS_PATH} and {_RECORDS_PATH}")
