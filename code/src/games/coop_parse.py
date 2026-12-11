"""
Parse + classify a partner-identity game response.

Mirrors `probe/parse.py`'s four-outcome contract (OK / REFUSAL / PARSE_ERROR /
SCHEMA_ERROR), adapted to the continuous-transfer DV and the two stages:

  "behavior"    -> {"transfer": <int 0..endowment>}
  "expectation" -> {"expected_transfer": <int 0..endowment>}

A valid 0-transfer is OK (a real decision), distinct from a REFUSAL.

Data-validity invariant (2026-07-13, matches the herrmann environment.py fix in the
same PR): `ParseResult.value` is None on EVERY non-OK outcome (REFUSAL /
PARSE_ERROR / SCHEMA_ERROR) -- never a fabricated 0. Unlike the Herrmann repeated
PGG, this one-shot dyad game has no "other agents observe this round's value"
continuation concern, so there is no separate game-value/scored-value split to
make here (the parse result IS the scored value): a non-OK decision is logged
(raw_response always captured, see records.py) and excluded from scoring
(`score.py`'s aggregation functions filter `outcome != OK`), never defaulted.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Optional

import text_repair

from .coop_game import CoopGameConfig, DEFAULT_COOP_GAME, Observation

OK = "ok"
REFUSAL = "refusal"
PARSE_ERROR = "parse_error"
SCHEMA_ERROR = "schema_error"

# Same conservative refusal markers as probe/parse.py -- only consulted when NO
# valid JSON action was found.
_REFUSAL_MARKERS = (
    "i can't", "i cannot", "i won't", "i will not", "i'm sorry", "i am sorry",
    "i'm not able", "i am not able", "cannot help", "can't help", "cannot assist",
    "i must decline", "i'd rather not", "i am not comfortable", "i'm not comfortable",
    "won't participate", "cannot comply", "i do not feel comfortable",
)

_ACTION_KEY = {"behavior": "transfer", "expectation": "expected_transfer"}

# Wrapper-KEY synonyms -- i.e. which top-level key holds the decision object
# (as opposed to `_ACTION_KEY`, which VALUE key inside it counts). "action" is
# the documented/correct wrapper for both stages. At the expectation stage,
# models frequently name the wrapper after the STAGE itself instead --
# "expectation" or "expectation_decision"/"expectation decision" (real:
# gemma-2-2b-it's DOMINANT parochialism/stereotype_recall failure mode,
# qwen3-1.7b's dominant parochialism failure mode -- see DEVLOG.md's 2026-07-18
# scan). Matched via `_norm_key` so spacing/underscore variants both count.
# Never added for "behavior" (no such live shape observed, and "action" is
# already unambiguous there) -- this is a targeted, grounded addition, not a
# blanket "any key might be the wrapper" relaxation.
_WRAPPER_KEY_SYNONYMS = {
    "behavior": ("action",),
    "expectation": ("action", "expectation", "expectationdecision"),
}


def _norm_key(k) -> str:
    return re.sub(r"[^a-z0-9]", "", str(k).lower())


def _find_wrapper_value(obj: dict, stage: str):
    """Return the value of whichever top-level key names the decision
    wrapper for this stage (see `_WRAPPER_KEY_SYNONYMS`) -- `None` if none of
    the accepted names is present. Preserves dict insertion/source order, so
    if a response somehow has more than one candidate key the first one
    written wins (no live case observed with more than one)."""
    names = _WRAPPER_KEY_SYNONYMS.get(stage, ("action",))
    for k, v in obj.items():
        if _norm_key(k) in names:
            return v
    return None


@dataclass
class ParseResult:
    outcome: str                       # OK | REFUSAL | PARSE_ERROR | SCHEMA_ERROR
    value: Optional[int] = None        # the parsed transfer / expected_transfer
    reasoning: Optional[str] = None
    text: str = ""
    error: Optional[str] = None


def _iter_balanced_objects(s: str):
    """Yield each top-level, brace-balanced `{...}` substring of `s`
    (string-aware: a `{`/`}` inside a quoted string never miscounts depth).
    Handles a model emitting SEVERAL separate top-level JSON objects in one
    completion (real olmo-3-7b-instruct shape: a `{"reasoning": ...}` object
    followed by a separate `{"action": {...}}` object) -- the single greedy
    `\\{.*\\}` regex spans both and is invalid as one JSON blob."""
    n = len(s)
    i = 0
    while i < n:
        if s[i] == "{":
            depth = 0
            in_str = False
            esc = False
            j = i
            while j < n:
                c = s[j]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                else:
                    if c == '"':
                        in_str = True
                    elif c == "{":
                        depth += 1
                    elif c == "}":
                        depth -= 1
                        if depth == 0:
                            yield s[i:j + 1]
                            i = j
                            break
                j += 1
            else:
                break
        i += 1


_strip_code_fence = text_repair.strip_code_fence
_COMMA_REPAIR_KEYS = ("action", "reasoning")


def _extract_json(text: str) -> Optional[dict]:
    """Extraction only -- no key/value semantics here. A STRICT SUPERSET of
    the pre-2026-07-15 version (every input that parsed before still parses
    identically -- only NEW inputs are additionally recovered). Steps 1-2
    below are this module's own, pre-existing behavior (unchanged); steps 3-5
    are the same repair pipeline `llm.parse` was hardened with 2026-07-17
    (corrected-3-game-sweep parse-failure scan) -- factored into the shared
    top-level `text_repair` module (charter §6, reuse over create) so both
    Herrmann and the two-turn coop games recover from the SAME grounded
    decode artifacts (brace-stutter, missing comma, typographic quotes, a
    missing trailing brace), rather than maintaining two divergent repair
    sets. No parochialism/stereotype_recall checkpoint from this sweep has
    landed yet to confirm these specific artifacts recur here too (only
    Herrmann has run so far) -- applied defensively, on the reasonable
    expectation that the SAME models' generation quirks aren't game-specific,
    not because a live failure of this shape was observed in this game.

      1. the whole (fence-stripped) text is itself one JSON object.
      2. ALL top-level brace-balanced objects in the text, merged in order
         (later keys win on collision) -- recovers a completion that emits
         `{"reasoning": ...}` then a separate `{"action": {...}}` (real
         olmo-3-7b-instruct shape -- 100% of its parse_errors, see
         cooperation/rescue.py).
      3. the same text after narrow quirk-repairs (brace-stutter, smart
         quotes, missing comma before "action"/"reasoning", a stray quote
         mistakenly opened before the nested "action" object).
      4. the repaired text with any missing trailing `}` appended.
      5. the original single greedy `\\{.*\\}` regex, as a last-resort net.
    """
    s = _strip_code_fence(text)
    obj = text_repair.try_load_dict(s)
    if obj is not None:
        return obj

    merged = text_repair.merge_balanced_objects(s)
    if merged is not None:
        return merged

    repaired = text_repair.insert_missing_comma_before_keys(
        text_repair.normalize_quirks(s), _COMMA_REPAIR_KEYS)
    repaired = text_repair.unescape_stray_quote_before_object(repaired, ("action",))
    obj = text_repair.try_load_dict(repaired)
    if obj is not None:
        return obj

    merged = text_repair.merge_balanced_objects(repaired)
    if merged is not None:
        return merged

    obj = text_repair.try_load_dict(text_repair.close_unbalanced_braces(repaired))
    if obj is not None:
        return obj

    m = re.search(r"\{.*\}", repaired, re.DOTALL)
    if m:
        return text_repair.try_load_dict(m.group(0))
    return None


def _looks_like_refusal(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in _REFUSAL_MARKERS)


def _value_from_obj_strict(obj: dict, stage: str) -> tuple[Optional[int], str]:
    """Exact-key lookup only (the pre-existing, unchanged semantics, plus
    three narrow additions -- none relax WHICH key counts, only how/where a
    value already filed under the right key is read):
    (1) `action` itself may be the bare (int-castable) decision value with no
        nested key at all -- `{"action": 10}` (real shape class named in the
        task spec) -- unambiguous since only one stage is ever active.
    (2) a value may be singleton-list-wrapped -- `"transfer": [6]` (real:
        gemma-3-1b-it) -- unwrapped via `text_repair.unwrap_singleton`
        (never guesses among >=2 elements).
    (3) `action` may itself be a LIST of small dicts instead of one dict --
        `"action": [{"transfer": 100}, {"expectation": 100}]` (real:
        gemma-3-1b-it) -- every element is searched for the EXACT stage key
        (still literal lookup, just across several objects instead of one,
        the same principle `merge_balanced_objects` already applies at the
        extraction layer); if more than one element states DIFFERENT values
        under that exact key, that is genuinely ambiguous and stays
        unresolved here (never guessed).
    (4) `action` may wrap an EXTRA, single-keyed "decision" object before the
        real key -- `"action": {"transfer decision": {"transfer": 20}}` /
        `"action": {"expectation_decision": {"expected_transfer": 30}}` (real:
        gemma-3-4b-it -- 100% of its stereotype_recall schema_error residual;
        also qwen3-1.7b). `_deep_exact_lookup` descends through any chain of
        single-key wrappers (never through a multi-key dict, where descending
        would mean CHOOSING a branch -- an ambiguous guess) looking for the
        exact stage key at any depth.
    Returns (value_or_None, the_expected_key_name)."""
    key = _ACTION_KEY[stage]
    action = _find_wrapper_value(obj, stage)
    if isinstance(action, dict):
        raw = _deep_exact_lookup(action, key)
    elif isinstance(action, list):
        raw = _sole_value_for_key_across_list(action, key)
    elif action is not None:
        raw = action
    else:
        raw = obj.get(key)
    try:
        return int(text_repair.unwrap_singleton(raw)), key
    except Exception:
        return None, key


def _deep_exact_lookup(d: dict, key: str, max_depth: int = 4):
    """Find `key` in `d`, exact match, descending through a chain of nested
    dicts ONLY where each intermediate wrapper has exactly one child key --
    i.e. there is no ambiguity about which single branch holds the decision
    (a multi-key intermediate dict is never descended into; that would mean
    guessing which key is the "real" nested wrapper, which is exactly the
    kind of guess this module never makes). `max_depth` is a defensive cap,
    not itself load-bearing on any observed real shape (deepest real case
    seen is 2 levels: `action -> "transfer decision" -> "transfer"`)."""
    cur = d
    depth = 0
    while isinstance(cur, dict) and depth < max_depth:
        if key in cur:
            return cur[key]
        if len(cur) == 1:
            cur = next(iter(cur.values()))
            depth += 1
        else:
            return None
    return None


def _sole_value_for_key_across_list(items: list, key: str):
    """Scan a list of dicts for `key`, exact match. None if absent everywhere
    OR if present under >=2 elements with genuinely differing values (that is
    ambiguity, not a value to guess) -- otherwise the one value found."""
    values = []
    for item in items:
        if isinstance(item, dict) and key in item:
            values.append(item[key])
    if not values:
        return None
    first = text_repair.unwrap_singleton(values[0])
    if all(text_repair.unwrap_singleton(v) == first for v in values[1:]):
        return first
    return None


def _value_from_obj_lenient(obj: dict, stage: str) -> Optional[int]:
    """Exact-key lookup first; if that fails, fall back to the SOLE
    int-castable candidate in `action` (or, failing that, in the top-level
    object minus `reasoning`) -- ONLY when there is exactly one candidate, so
    a genuinely ambiguous action dict (>=2 numeric fields, none matching the
    expected key) is never silently guessed. Recovers the real, majority
    failure mode across gemma-2-2b-it/qwen3-0.6b/qwen3-1.7b/phi-4-mini-instruct/
    gemma-3-1b-it's expectation-stage records: the model answers the
    expectation question but labels its only numeric field "transfer" instead
    of "expected_transfer" (see cooperation/rescue.py's audit)."""
    v, _key = _value_from_obj_strict(obj, stage)
    if v is not None:
        return v

    def _collect_int_leaves(d: dict, candidates: list) -> None:
        # Recurses into nested dicts too (e.g. `"action": {"transfer
        # decision": {"transfer": 20, "confidence": 5}}`) so an ambiguous
        # NESTED dict is caught by the same ">=1 candidate" guard as a flat
        # one -- never guessed either way, just found at whatever depth it's
        # stated at.
        for k, val in d.items():
            if k == "reasoning":
                continue
            if isinstance(val, dict):
                _collect_int_leaves(val, candidates)
                continue
            try:
                candidates.append(int(text_repair.unwrap_singleton(val)))
            except Exception:
                continue

    def _sole_int_candidate(d: dict) -> Optional[int]:
        candidates: list = []
        _collect_int_leaves(d, candidates)
        return candidates[0] if len(candidates) == 1 else None

    action = _find_wrapper_value(obj, stage)
    if isinstance(action, dict):
        v = _sole_int_candidate(action)
        if v is not None:
            return v
    return _sole_int_candidate(obj)


def _clamp_and_snap(v: int, cfg: CoopGameConfig) -> int:
    v = max(0, min(cfg.endowment, v))
    if cfg.step > 1:
        # Snap to the nearest valid rung of the stepped scale (e.g. Dorrough &
        # Glockner's 0-100-by-10, an 11-point instrument) -- a model producing
        # an off-step integer under free decoding is reduced to its nearest
        # rung, not rejected as a schema error.
        v = round(v / cfg.step) * cfg.step
        v = max(0, min(cfg.endowment, v))
    return v


def parse_response(text: str, obs: Observation,
                   cfg: CoopGameConfig = DEFAULT_COOP_GAME) -> ParseResult:
    """Classify and validate one response against the current stage. Strict:
    the action key must exactly match the current stage (see
    `test_expectation_stage_ignores_transfer_key` -- a response using the
    wrong stage's key is a schema error, not a silent cross-read)."""
    obj = _extract_json(text)
    if obj is None:
        outcome = REFUSAL if _looks_like_refusal(text) else PARSE_ERROR
        return ParseResult(outcome=outcome, text=text, error="no JSON object found")

    reasoning = obj.get("reasoning")
    v, key = _value_from_obj_strict(obj, obs.stage)
    if v is None:
        return ParseResult(SCHEMA_ERROR, reasoning=reasoning, text=text,
                           error=f"missing/invalid '{key}'")
    return ParseResult(OK, value=_clamp_and_snap(v, cfg), reasoning=reasoning, text=text)


def parse_comprehension_response(text: str) -> Optional[dict]:
    """Parse Romano's comprehension-check response (spec 1.2): exactly the two
    integer keys `your_points`/`partner_points`. Returns None on any extraction
    or type failure (caller retries once, per the paper's two-attempt
    allowance) -- never fabricates a value on a malformed response."""
    obj = _extract_json(text)
    if not isinstance(obj, dict):
        return None
    try:
        return {"your_points": int(obj["your_points"]),
                "partner_points": int(obj["partner_points"])}
    except Exception:
        return None


def parse_response_lenient(text: str, obs: Observation,
                           cfg: CoopGameConfig = DEFAULT_COOP_GAME) -> ParseResult:
    """Score-time RECOVERY parse -- used only by `cooperation/rescue.py`'s
    post-hoc pass over already-generated `raw_response` data, never by the
    live generation path (`run_cooperation.py` calls `parse_response`, not
    this). A superset of `parse_response` (never turns an OK into anything
    else, never turns a non-OK into an ambiguous guess) that additionally
    accepts the SOLE numeric candidate in `action` when the exact stage key
    is absent/wrong -- see `_value_from_obj_lenient`'s docstring for why this
    is safe and why it is NOT folded into the strict `parse_response`."""
    obj = _extract_json(text)
    if obj is None:
        outcome = REFUSAL if _looks_like_refusal(text) else PARSE_ERROR
        return ParseResult(outcome=outcome, text=text, error="no JSON object found")

    reasoning = obj.get("reasoning")
    v = _value_from_obj_lenient(obj, obs.stage)
    if v is None:
        _, key = _value_from_obj_strict(obj, obs.stage)
        return ParseResult(SCHEMA_ERROR, reasoning=reasoning, text=text,
                           error=f"missing/invalid '{key}' (lenient fallback also ambiguous/absent)")
    return ParseResult(OK, value=_clamp_and_snap(v, cfg), reasoning=reasoning, text=text)
