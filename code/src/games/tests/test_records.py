"""
`games.records.herrmann_record` -- proves the NEW factored builder produces a
byte-identical dict to the inline literal `herrmann/conversation_driver.py`'s
`_emit` still builds today (games/records.py's own docstring: not yet wired in,
migration Step 2 rewires `_emit` to call this). Comparing the two independently
is the guard that a future rewiring can't silently drift the schema.

Also covers `games.records.build_decision_record` (moved verbatim from
`cooperation/records.py`) via the existing `cooperation/tests/test_records.py`
suite -- that test module imports `cooperation.records`, which is now a shim
onto `games.records`, so it already exercises this path; no duplicate test
needed here.
"""
from __future__ import annotations

from games.records import herrmann_record


def _inline_emit_dict(*, cond, city, gid, agent_persona_id, rnd, c_tr, d_tr,
                      received_total, deducts_by_target, convo, model, seed,
                      seed_wave=None, seed_item_set=None, seed_block2_sha256=None):
    """Verbatim copy of herrmann/conversation_driver.py's `_emit` body -- kept
    as a literal duplicate (not imported) so this test independently proves
    `herrmann_record` matches the CURRENT inline shape, rather than trivially
    passing because both call the same code.

    The trailing `seed_wave`/`seed_item_set`/`seed_block2_sha256`/
    `transport_status_c`/`transport_status_d` keys are the 2026-07-16
    logging-hardening additions (changes B/D/E) -- included here (not just in
    `herrmann_record`) so this test still proves byte-for-byte parity on the
    FULL emitted shape, not just the pre-hardening subset."""
    c_scored = None
    if c_tr.outcome == "ok" and c_tr.parsed.action and "contribute" in c_tr.parsed.action:
        c_scored = max(0, min(20, int(c_tr.parsed.action["contribute"])))
    return {
        "condition": cond, "city": city, "group": gid, "agent": agent_persona_id,
        "period": rnd,
        "contribution": c_scored,
        "deduct": deducts_by_target if cond == "P" else None,
        "received_total": received_total if cond == "P" else 0,
        "outcome": c_tr.outcome,
        "deduct_outcome": d_tr.outcome if d_tr is not None else None,
        "raw_c": c_tr.raw_response,
        "raw_d": d_tr.raw_response if d_tr is not None else None,
        "usage_c": c_tr.usage,
        "usage_d": d_tr.usage if d_tr is not None else None,
        "prompt_c": convo,
        "prompt_d": convo if d_tr is not None else None,
        "turn_index": c_tr.turn_index,
        "model": model, "seed_mode": "normal", "seed": seed,
        "granularity": "verbatim", "include_label": False,
        "seed_wave": seed_wave, "seed_item_set": seed_item_set,
        "seed_block2_sha256": seed_block2_sha256,
        "transport_status_c": getattr(c_tr, "stop_reason", None),
        "transport_status_d": getattr(d_tr, "stop_reason", None) if d_tr is not None else None,
    }


class _FakeTurnRecord:
    def __init__(self, turn_index, outcome, parsed, raw_response, usage):
        self.turn_index = turn_index
        self.outcome = outcome
        self.parsed = parsed
        self.raw_response = raw_response
        self.usage = usage


class _FakeParsed:
    def __init__(self, action):
        self.action = action


def test_herrmann_record_matches_inline_emit_shape_N_condition():
    c_tr = _FakeTurnRecord(0, "ok", _FakeParsed({"contribute": 12}), "raw-c", {"input_tokens": 5})
    inline = _inline_emit_dict(cond="N", city="Zurich", gid="Zurich-g0",
                               agent_persona_id="p0", rnd=1, c_tr=c_tr, d_tr=None,
                               received_total=0, deducts_by_target={}, convo="THREAD",
                               model="m", seed=0)
    built = herrmann_record(
        condition="N", city="Zurich", group="Zurich-g0", agent="p0", period=1,
        contribution=12, deduct=None, received_total=0,
        outcome="ok", deduct_outcome=None,
        raw_c="raw-c", raw_d=None, usage_c={"input_tokens": 5}, usage_d=None,
        prompt_c="THREAD", prompt_d=None, turn_index=0,
        model="m", seed_mode="normal", seed=0,
        granularity="verbatim", include_label=False,
    )
    assert built == inline


def test_herrmann_record_matches_inline_emit_shape_P_condition_with_deduct():
    c_tr = _FakeTurnRecord(10, "ok", _FakeParsed({"contribute": 8}), "raw-c2", {"input_tokens": 9})
    d_tr = _FakeTurnRecord(11, "ok", _FakeParsed({"deduct": {"Player B": 2}}), "raw-d2", {"input_tokens": 4})
    inline = _inline_emit_dict(cond="P", city="Bonn", gid="Bonn-g1",
                               agent_persona_id="p3", rnd=2, c_tr=c_tr, d_tr=d_tr,
                               received_total=6, deducts_by_target={"p1": 2},
                               convo="THREAD2", model="m2", seed=7)
    built = herrmann_record(
        condition="P", city="Bonn", group="Bonn-g1", agent="p3", period=2,
        contribution=8, deduct={"p1": 2}, received_total=6,
        outcome="ok", deduct_outcome="ok",
        raw_c="raw-c2", raw_d="raw-d2", usage_c={"input_tokens": 9}, usage_d={"input_tokens": 4},
        prompt_c="THREAD2", prompt_d="THREAD2", turn_index=10,
        model="m2", seed_mode="normal", seed=7,
        granularity="verbatim", include_label=False,
    )
    assert built == inline


def test_herrmann_record_carries_hardening_additions():
    """Logging-hardening changes B/D/E: seed_wave/seed_item_set/
    seed_block2_sha256/transport_status_c/transport_status_d are additive
    keys, populated when the caller passes them (games.herrmann.HerrmannGame
    always does)."""
    built = herrmann_record(
        condition="P", city="Bonn", group="Bonn-g1", agent="p3", period=2,
        contribution=8, deduct={"p1": 2}, received_total=6,
        outcome="ok", deduct_outcome="error",
        raw_c="raw-c2", raw_d="", usage_c={"input_tokens": 9}, usage_d=None,
        prompt_c="THREAD2", prompt_d="THREAD2", turn_index=10,
        model="m2", seed_mode="normal", seed=7,
        granularity="verbatim", include_label=False,
        seed_wave="WVS5", seed_item_set="full",
        seed_block2_sha256="deadbeef",
        transport_status_c="stop", transport_status_d="error",
    )
    assert built["seed_wave"] == "WVS5"
    assert built["seed_item_set"] == "full"
    assert built["seed_block2_sha256"] == "deadbeef"
    assert built["transport_status_c"] == "stop"
    assert built["transport_status_d"] == "error"


def test_herrmann_record_contribution_is_none_not_zero_on_non_ok():
    built = herrmann_record(
        condition="N", city="X", group="X-g0", agent="p0", period=1,
        contribution=None, deduct=None, received_total=0,
        outcome="refusal", deduct_outcome=None,
        raw_c="I can't help.", raw_d=None, usage_c=None, usage_d=None,
        prompt_c="THREAD", prompt_d=None, turn_index=0,
        model="m", seed=0,
    )
    assert built["contribution"] is None
    assert built["outcome"] == "refusal"
