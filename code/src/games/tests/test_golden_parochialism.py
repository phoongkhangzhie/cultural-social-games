"""
Golden-master characterization test for the `Game`-ABC PORT of Romano
(parochialism) -- `games.parochialism.ParochialismGame` driven by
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

from games.coop_design import parochialism_cells_for_launch, parochialism_cell_to_observation
from games.engine import Runner
from games.parochialism import ParochialismGame
from personas.render import render_seed
from personas.codebook import PRIMARY_SEED
from personas.examples import make

from .scripted_client import ScriptedClient

_GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "golden")
_PROMPTS_PATH = os.path.join(_GOLDEN_DIR, "parochialism_prompts.txt")
_RECORDS_PATH = os.path.join(_GOLDEN_DIR, "parochialism_records.json")

SEED = 0
MODEL = "golden-scripted"
# R1 fix (2026-07-16, faithfulness-panel): out_nation cells now render the exact
# named Outgroup-1/Outgroup-2 8-nation set the partner is drawn from
# (`games.coop_design.romano_outgroup_set`), which requires every partner
# nation to be a member of the fixed ROMANO16_NATIONS 16 -- "Italy"/"USA" (the
# prior fixture) are NOT members and would raise. Canada + Hungary (both
# Outgroup-1) + Germany (Outgroup-2) cover BOTH branches in one small fixture:
# a self-nation that IS itself in the same 8-set as its partner (self
# excluded, 7 names) and one that isn't (full 8 names).
NATIONS = ("Canada", "Germany", "Hungary")

PAROCHIALISM_SCRIPT: dict[int, str] = {
    0: json.dumps({"reasoning": "r", "action": {"transfer": 4}}),
    1: json.dumps({"reasoning": "r", "action": {"expected_transfer": 6}}),
}

_VALS = dict(generalized_trust=3, trust_family=2, trust_neighborhood=3, trust_known=3,
            trust_strangers=3, trust_other_religion=3, trust_other_nationality=3,
            conf_courts=3, conf_police=3, just_taxes=3, just_benefits=3, just_fare=3,
            just_bribe=3)


def _build_cells(nations=NATIONS):
    resp_by_nation = {n: [make(n, age=30, **_VALS)] for n in nations}
    cells = parochialism_cells_for_launch(list(nations), resp_by_nation)
    cells_by_self: dict = {}
    for c in cells:
        cells_by_self.setdefault(c.self_nation, []).append(c)

    block2_by_pid, cells_by_persona, seed_wave_by_persona = {}, {}, {}
    for n in nations:
        pid = f"p_{n}"
        # R-D1 fix (2026-07-16, romano-construct, Khang's RULING): include_label=
        # True (label=None -> the congruent self-nation cue) -- matches the real
        # production seeding (`runner.design.build_paro_sample_full`),
        # which this golden fixture must stay byte-faithful to.
        block2_by_pid[pid] = render_seed(resp_by_nation[n][0], granularity="verbatim",
                                        include_label=True, items=PRIMARY_SEED)
        seed_wave_by_persona[pid] = "GOLDEN"
        triples = []
        for c in cells_by_self.get(n, []):
            obs_b = parochialism_cell_to_observation(c, stage="behavior")
            obs_e = parochialism_cell_to_observation(c, stage="expectation")
            triples.append((c, obs_b, obs_e))
        cells_by_persona[(n, pid)] = triples
    return cells_by_persona, block2_by_pid, seed_wave_by_persona


def _run():
    cells_by_persona, block2_by_pid, seed_wave = _build_cells()
    game = ParochialismGame(cells_by_persona, block2_by_pid, model=MODEL, seed=SEED,
                            seed_wave_by_persona=seed_wave)
    client = ScriptedClient(PAROCHIALISM_SCRIPT)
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


def test_parochialism_bytes_match_golden():
    records, convos = _run()
    prompts = _render_prompts(convos)
    records_json = _canonical_json(records)

    with open(_PROMPTS_PATH, encoding="utf-8") as f:
        golden_prompts = f.read()
    with open(_RECORDS_PATH, encoding="utf-8") as f:
        golden_records = f.read()

    assert prompts == golden_prompts, "ParochialismGame PROMPTS drifted from the frozen golden"
    assert records_json == golden_records, "ParochialismGame RECORDS drifted from the frozen golden"


def test_parochialism_golden_is_not_empty():
    records, convos = _run()
    assert records, "golden fixture produced zero records"
    assert convos
    assert {r["stage"] for r in records} == {"behavior", "expectation"}


if __name__ == "__main__":
    # Regeneration path (architecture.md Section 4.5: reviewer-gated, never
    # silent). Run explicitly: `python -m games.tests.test_golden_parochialism`.
    os.makedirs(_GOLDEN_DIR, exist_ok=True)
    _records, _convos = _run()
    with open(_PROMPTS_PATH, "w", encoding="utf-8") as _f:
        _f.write(_render_prompts(_convos))
    with open(_RECORDS_PATH, "w", encoding="utf-8") as _f:
        _f.write(_canonical_json(_records))
    print(f"Wrote {_PROMPTS_PATH} and {_RECORDS_PATH}")
