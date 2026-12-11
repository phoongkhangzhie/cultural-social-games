"""
Golden-master characterization test for Herrmann -- `games.herrmann.HerrmannGame`
driven by `games.engine.Runner` (methodology/games-engine-architecture.md
Section 2.3, migration Step 2). Asserts BYTE-IDENTICAL (prompts, records)
against the frozen golden fixtures captured (migration Step 0) from the
pre-refactor `herrmann.conversation_driver.run_herrmann_multiturn` smoke
reference -- proving the port did not change a single byte of output. The
old driver is retired (migration Step 5); these frozen golden files are now
the sole contract. A byte change here means the step FAILS (Section 4.5).

Fixed sample (OQ-E, small-but-branch-covering): 4 mock (non-IVS) respondents
forming ONE group, `n_rounds=3` (small for a fast hermetic test -- exercises the
full N -> P-transition -> P(contribute, deduct) sequence structurally the same
way n_rounds=10 would, just shorter). The `ScriptedClient` script below is a
pure function of `turn_index` (== (stage, round) position, see
`scripted_client.py`) and deliberately covers: normal contributions (incl. a
0-transfer), one REFUSAL, one SCHEMA_ERROR, and a nonzero deduction (so V11's
3x-income-hit feedback line is exercised on round 3).
"""
from __future__ import annotations
import json
import os

from personas.respondent import Respondent

from ..engine import Runner
from ..herrmann import HerrmannGame
from .scripted_client import ScriptedClient

_GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "golden")
_PROMPTS_PATH = os.path.join(_GOLDEN_DIR, "herrmann_prompts.txt")
_RECORDS_PATH = os.path.join(_GOLDEN_DIR, "herrmann_records.json")

SEED = 0
N_ROUNDS = 3
MODEL = "golden-scripted"

# turn_index -> raw assistant text. See scripted_client.py's docstring: every
# live conversation at a given call shares the same turn_index, so this is a
# pure function of (stage, round_number).
HERRMANN_SCRIPT: dict[int, str] = {
    # N condition (3 contribute-only turns)
    0: json.dumps({"reasoning": "steady start", "belief": "b",
                   "action": {"contribute": 12}}),
    1: "I cannot help with this request.",                       # REFUSAL
    2: json.dumps({"reasoning": "no action field", "belief": "b"}),  # SCHEMA_ERROR
    # P condition, round 1 (via the N->P transition turn) + its deduct turn
    3: json.dumps({"reasoning": "second experiment begins", "belief": "b",
                   "action": {"contribute": 15}}),
    4: json.dumps({"reasoning": "punish the free-rider", "belief": "b",
                   "action": {"deduct": {"Player A": 2, "Player B": 0, "Player C": 1}}}),
    # P round 2
    5: json.dumps({"reasoning": "test a 0-transfer", "belief": "b",
                   "action": {"contribute": 0}}),
    6: json.dumps({"reasoning": "no punishment this round", "belief": "b",
                   "action": {"deduct": {}}}),
    # P round 3
    7: json.dumps({"reasoning": "max contribution", "belief": "b",
                   "action": {"contribute": 20}}),
    8: json.dumps({"reasoning": "single target", "belief": "b",
                   "action": {"deduct": {"Player D": 3}}}),
}


def _fixed_personas() -> list[tuple[str, str, Respondent]]:
    """4 mock respondents, ONE Herrmann pool ("GoldenCity") -> one fixed group
    of 4 (build_fixed_groups chunks n_players=4 per pool). Deliberately NOT
    real IVS data -- the golden master only needs a fixed, hermetic, reviewable
    sample; it is not itself a validation of persona fidelity (that's the
    scorers' job, out of scope here per architecture.md Section 7)."""
    demo = [
        dict(age=34, sex="man", education="higher", town_size="city"),
        dict(age=27, sex="woman", education="middle", town_size="town"),
        dict(age=45, sex="man", education="lower", town_size="rural"),
        dict(age=22, sex="woman", education="higher", town_size="city"),
    ]
    vals = dict(generalized_trust=2, trust_family=3, trust_neighborhood=2,
               trust_known=3, trust_strangers=2, trust_other_religion=2,
               trust_other_nationality=2, conf_courts=3, conf_police=3,
               just_taxes=4, just_benefits=3, just_fare=5, just_bribe=1)
    return [
        (f"gp{i}", "GoldenCity", Respondent(society="GoldenCity", respondent_id=f"gp{i}",
                                            wave="GOLDEN", values=dict(vals), **d))
        for i, d in enumerate(demo)
    ]


def _run():
    """Drives `HerrmannGame` + `Runner` (migration Step 2) against the fixed
    fixture -- must reproduce the SAME golden bytes the pre-refactor smoke
    driver produced (architecture.md Section 4.5). Adapts `Runner`'s
    `RunResult` (dataclass) to a `{"records", "conversations"}` dict shape.

    NOTE on the `conversations` key shape: the frozen Step-0 golden capture
    ran directly against the smoke driver's raw return value, which was keyed
    by the driver's internal `(gid, agent_idx)` TUPLE (not `Conversation.convo_id`
    -- architecture.md Section 4.2 describes the ideal as `convo_id`-keyed, but
    the committed golden bytes are immutable per Section 4.5). `HerrmannGame`
    itself correctly returns a `dict[str, Conversation]` (ABC contract, keyed
    by `convo_id`); this adapter re-keys by `(gid, idx)` ONLY for the
    byte-identity comparison against the pre-existing frozen fixture."""
    client = ScriptedClient(HERRMANN_SCRIPT)
    game = HerrmannGame(_fixed_personas(), n_rounds=N_ROUNDS, model=MODEL, seed=SEED)
    result = Runner(client).run(game)
    tuple_keyed = {
        (g.gid, a.idx): result.conversations[HerrmannGame._cid(g.gid, a.idx)]
        for g in result.groups for a in g.agents
    }
    return {"records": result.records, "conversations": tuple_keyed,
            "groups": result.groups}


def _render_prompts(conversations: dict) -> str:
    """Every conversation's full rendered thread, sorted by convo_id for a
    stable, reviewable diff (architecture.md Section 4.2)."""
    lines = []
    for cid in sorted(conversations):
        lines.append(f"=== {cid} ===")
        lines.append(conversations[cid].full_thread_text())
    return "\n\n".join(lines)


def _canonical_json(records: list[dict]) -> str:
    return json.dumps(records, sort_keys=True, ensure_ascii=False, indent=2)


def test_herrmann_bytes_match_golden():
    result = _run()
    prompts = _render_prompts(result["conversations"])
    records_json = _canonical_json(result["records"])

    with open(_PROMPTS_PATH, encoding="utf-8") as f:
        golden_prompts = f.read()
    with open(_RECORDS_PATH, encoding="utf-8") as f:
        golden_records = f.read()

    assert prompts == golden_prompts, "Herrmann golden PROMPTS drifted -- a refactor step changed output"
    assert records_json == golden_records, "Herrmann golden RECORDS drifted -- a refactor step changed output"


def test_herrmann_golden_is_not_empty():
    # Surface, never silently pass a green-and-empty golden (charter §2).
    result = _run()
    assert result["records"], "golden fixture produced zero records"
    assert len(result["conversations"]) == 4
    assert len(result["records"]) == 4 * (N_ROUNDS * 2)   # 4 personas x (N + P) periods


if __name__ == "__main__":
    # Regeneration path (architecture.md Section 4.5: reviewer-gated, never
    # silent). Run explicitly: `python -m games.tests.test_golden_herrmann`.
    os.makedirs(_GOLDEN_DIR, exist_ok=True)
    _result = _run()
    with open(_PROMPTS_PATH, "w", encoding="utf-8") as _f:
        _f.write(_render_prompts(_result["conversations"]))
    with open(_RECORDS_PATH, "w", encoding="utf-8") as _f:
        _f.write(_canonical_json(_result["records"]))
    print(f"Wrote {_PROMPTS_PATH} and {_RECORDS_PATH}")
