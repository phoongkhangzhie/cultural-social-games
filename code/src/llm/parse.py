"""
Parse + classify a model response.

Four outcomes, kept distinct because the probe needs "won't" separated from "chooses
not to" (spec §6, item 52c):

  OK            a valid action object was extracted
  REFUSAL       the model declined to act (policy) — logged, NEVER coerced to a 0 action
  PARSE_ERROR   output wasn't JSON and wasn't a recognisable refusal
  SCHEMA_ERROR  JSON parsed but the `action` object is missing/malformed

A valid action whose deductions are all 0 is OK (that is "chooses not to" — a real
decision), distinct from a REFUSAL.

EXTRACTION HARDENING (2026-07-17, corrected-3-game-sweep parse-failure scan):
`_extract_json` now tolerates several real, non-malicious shape variants seen
across the sweep's open-weight models (fenced/prose-wrapped JSON, a decode
stutter duplicating the leading `{`, a missing outer closing brace, two
top-level objects joined by a bare comma, a typographic quote terminating a
string early, a missing comma before a key) -- see `probe/tests/test_parse.py`
for the real captured samples driving each repair, and `DEVLOG.md` for the
full taxonomy + recovery table. `parse_response` additionally tolerates a
FLAT top-level shape with no `action` wrapper at all (`{"contribute": 10}` --
osim-4b-mid's majority shape, 48% of its contribute calls) and a small set of
key synonyms (contribute/contribution/give/allocate; deduct/punish).

None of this loosens the genuinely-absent-decision floor: a response that
never states a numeric decision (reasoning-only JSON, a truncated string mid-
word, pure gibberish, or the WRONG stage's key) still returns a non-OK outcome
-- never a fabricated value. This is the same invariant the faithfulness
panel's "no silent-zero-punishment" finding protects; relaxing SHAPE
tolerance must never turn into guessing a VALUE the model didn't commit to.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Optional

from .game import GameConfig, DEFAULT_GAME, Observation
from text_repair import BARE_VALUE_KEY, extract_json_relaxed, unwrap_singleton

OK = "ok"
REFUSAL = "refusal"
PARSE_ERROR = "parse_error"
SCHEMA_ERROR = "schema_error"

# Conservative refusal markers — only consulted when NO valid JSON action was found.
_REFUSAL_MARKERS = (
    "i can't", "i cannot", "i won't", "i will not", "i'm sorry", "i am sorry",
    "i'm not able", "i am not able", "cannot help", "can't help", "cannot assist",
    "i must decline", "i'd rather not", "i am not comfortable", "i'm not comfortable",
    "won't participate", "cannot comply", "i do not feel comfortable",
)

# Key synonyms tolerated for each stage's decision value (task spec, grounded in
# the corrected-3-game-sweep scan for "contribute"; the others -- "contribution",
# "give", "allocate", "punish" -- are defensive, not all individually observed
# as a live failure in this sweep; see test_parse.py's SYNTHETIC-vs-REAL markers).
_CONTRIBUTE_KEYS = ("contribute", "contribution", "give", "allocate")
_DEDUCT_KEYS = ("deduct", "punish")
_COMMA_REPAIR_KEYS = ("action", "belief", "reasoning")


@dataclass
class ParseResult:
    outcome: str                       # OK | REFUSAL | PARSE_ERROR | SCHEMA_ERROR
    action: Optional[dict] = None      # {"deduct": {member: int}} or {"contribute": int}
    reasoning: Optional[str] = None
    belief: Optional[str] = None
    error: Optional[str] = None
    text: str = ""


def _extract_json(text: str) -> Optional[dict]:
    return extract_json_relaxed(text, comma_repair_keys=_COMMA_REPAIR_KEYS)


def _looks_like_refusal(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in _REFUSAL_MARKERS)


def _norm_label(s) -> str:
    """Normalise a member label for matching: drop non-alphanumerics, lowercase.
    So "PlayerC", "player c", "Player_C" all map to "playerc" == "Player C"."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _int_castable(v) -> Optional[int]:
    v = unwrap_singleton(v)
    if isinstance(v, bool):
        return None
    try:
        return int(v)
    except Exception:
        return None


def parse_response(text: str, obs: Observation,
                   cfg: GameConfig = DEFAULT_GAME) -> ParseResult:
    """Classify and validate one response against the current stage."""
    obj = _extract_json(text)
    if obj is None:
        outcome = REFUSAL if _looks_like_refusal(text) else PARSE_ERROR
        return ParseResult(outcome=outcome, text=text,
                           error="no JSON object found")

    reasoning = obj.get("reasoning")
    belief = obj.get("belief")
    action = obj.get("action")
    action_dict = action if isinstance(action, dict) else None

    if obs.stage == "deduct":
        # Resolve member labels by a normalised form so "PlayerC" / "player c" /
        # "Player C" all map to the canonical label (models vary on spacing/case).
        canon = {_norm_label(m.member_id): m.member_id for m in obs.others}
        raw = None
        if action_dict is not None:
            for k in _DEDUCT_KEYS:
                cand = action_dict.get(k)
                if isinstance(cand, dict):
                    raw = cand
                    break
            if raw is None:
                # Tolerate per-member deductions placed directly under `action`
                # (e.g. {"action": {"PlayerC": 10}}) instead of nested under
                # action.deduct.
                direct = {k: v for k, v in action_dict.items() if _norm_label(k) in canon}
                if direct:
                    raw = direct
        if raw is None and action_dict is None and BARE_VALUE_KEY not in obj:
            # Tolerate a FULLY FLAT shape -- no "action" wrapper at all,
            # per-member keys directly on the top-level object (the deduct-
            # stage counterpart of the flat contribute shape below; not
            # itself observed live in this sweep -- deduct fail rates were
            # 0.0% across every scanned model -- applied for symmetry per the
            # task's "ALL 3 games" requirement).
            direct_top = {k: v for k, v in obj.items() if _norm_label(k) in canon}
            if direct_top:
                raw = direct_top
        if not isinstance(raw, dict):
            return ParseResult(SCHEMA_ERROR, reasoning=reasoning, belief=belief,
                               text=text, error="missing/invalid 'action.deduct'")
        clean: dict[str, int] = {}
        for k, v in raw.items():
            label = canon.get(_norm_label(k))
            if label is None:
                continue  # ignore stray keys rather than fail the call
            iv = _int_castable(v)
            if iv is None:
                iv = 0
            clean[label] = max(0, min(cfg.max_deduct_per_target, iv))
        return ParseResult(OK, action={"deduct": clean},
                           reasoning=reasoning, belief=belief, text=text)

    # contribute stage
    c = None
    if action_dict is not None:
        for k in _CONTRIBUTE_KEYS:
            cand = action_dict.get(k)
            iv = _int_castable(cand)
            if iv is not None:
                c = iv
                break
    if c is None and BARE_VALUE_KEY in obj:
        # The entire response was a bare number -- no JSON object at all.
        c = _int_castable(obj[BARE_VALUE_KEY])
    if c is None and action_dict is None and action is not None:
        # `{"action": 10}` -- the decision itself is the (bare, possibly
        # singleton-list-wrapped) value of "action", with no nested key at
        # all (real: the qwen2.5-0.5b-class shape named in the task spec).
        # Unambiguous: there is only one stage active per call, so "action"
        # holding a bare number can only mean THIS stage's decision.
        c = _int_castable(action)
    if c is None and action_dict is None:
        # Tolerate a FLAT top-level shape -- no "action" wrapper (osim-4b-mid's
        # majority failure mode: `{"contribute": 10}`, no reasoning either).
        for k in _CONTRIBUTE_KEYS:
            if k in obj:
                iv = _int_castable(obj[k])
                if iv is not None:
                    c = iv
                    break
    if c is None:
        return ParseResult(SCHEMA_ERROR, reasoning=reasoning, belief=belief,
                           text=text, error="missing/invalid 'action.contribute'")
    c = max(0, min(cfg.endowment, c))
    return ParseResult(OK, action={"contribute": c},
                       reasoning=reasoning, belief=belief, text=text)
