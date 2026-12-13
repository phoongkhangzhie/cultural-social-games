"""Text-level repairs for almost-JSON model output.

Pure string functions with no game or stage semantics: unwrap a fenced block,
insert a missing comma, unescape a stray quote. Both parsers use these.

A repair only ever makes a malformed response parseable; none of them can
change what a well-formed response says.
"""
from __future__ import annotations
import json
import re
from typing import Optional


def strip_code_fence(text: str) -> str:
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def try_load_dict(s: str) -> Optional[dict]:
    try:
        obj = json.loads(s)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def try_load_bare_number(s: str):
    """None unless `s` (in its entirety) is a bare JSON int/float -- e.g. a
    response that is literally just `"14"` with no wrapping object at all."""
    try:
        v = json.loads(s)
    except Exception:
        return None
    if isinstance(v, bool):
        return None
    return v if isinstance(v, (int, float)) else None


def iter_balanced_objects(s: str):
    """Yield each top-level, brace-balanced `{...}` substring of `s`
    (string-aware: a `{`/`}` inside a quoted string never miscounts depth).
    Handles SEVERAL separate top-level JSON objects in one completion (e.g. a
    `{"reasoning": ...}` object followed by a separate `{"action": {...}}`
    object, joined by nothing or a bare comma). Also tolerant of trailing
    garbage AFTER the first balanced object closes: the scan stops at the
    first balanced close and ignores what follows."""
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


def merge_balanced_objects(s: str) -> Optional[dict]:
    merged: dict = {}
    found = False
    for block in iter_balanced_objects(s):
        obj = try_load_dict(block)
        if obj is not None:
            found = True
            merged.update(obj)
    return merged if found else None


def normalize_quirks(s: str) -> str:
    """Narrow textual repairs applied only as a fallback (never on the happy
    path where `s` already parses) -- each targets ONE decode artifact, not a
    blanket rewrite:

      - a doubled leading `{{` brace stutter collapsed to a single `{`.
      - typographic double quotes (a JSON string closed with a curly
        U+201C/U+201D instead of straight `"`) mapped to ASCII `"`.
    """
    s = re.sub(r"^\{\s*\{", "{", s)
    s = s.replace("“", '"').replace("”", '"')
    return s


def insert_missing_comma_before_keys(s: str, keys: tuple[str, ...]) -> str:
    """Insert the comma a model dropped between a string value and the next
    key (shape: `"...balance."\\n  "action": {...`), narrowly: only where a
    `"` is directly followed by whitespace/newline then another `"<key>":`
    with no comma between. Anchored to the caller-supplied key set, so it can
    never rewrite content inside an already-valid string value."""
    alt = "|".join(re.escape(k) for k in keys)
    return re.sub(rf'"(\s*\n\s*)"({alt})"\s*:', r'",\1"\2":', s)


def unescape_stray_quote_before_object(s: str, keys: tuple[str, ...]) -> str:
    """Remove the stray, unescaped `"` a model prefixes to a nested action
    object: the right shape (`"action": {"transfer": 20}`) but written as
    `"action": "{"transfer": 20}`. The stray quote terminates the JSON string
    one character in, corrupting the rest of the document for a strict
    parser. Narrowly anchored to the caller-supplied key set (mirrors
    `insert_missing_comma_before_keys`) so it can never rewrite a legitimate
    string value that happens to start with `{` under some OTHER key (e.g.
    `"reasoning": "{well...}"`) -- only `"<key>": "{` is touched, and only
    the ONE spurious quote character is removed, nothing else."""
    alt = "|".join(re.escape(k) for k in keys)
    return re.sub(rf'("(?:{alt})":\s*)"(\{{)', r"\1\2", s)


def unwrap_singleton(v):
    """Unwrap a single numeric decision a model wrapped in a one-element
    list -- `"transfer": [6]` instead of `"transfer": 6`. A list with zero or
    >=2 elements is never unwrapped, so this can only ever resolve a
    singleton, never guess among several stated candidates."""
    if isinstance(v, (list, tuple)) and len(v) == 1:
        return v[0]
    return v


def close_unbalanced_braces(s: str) -> str:
    """If `s` has strictly more `{` than `}` outside of quoted strings (and
    isn't left mid-string), append the missing closers. Recovers a `stop`-
    terminated (not truncated) generation that is one closing brace short of
    a complete, otherwise-valid object. Does NOT touch a response left
    mid-string (an unterminated `"`, e.g. a max-tokens truncation cut
    mid-word): that is a real missing decision and must stay unrecovered."""
    depth = 0
    in_str = False
    esc = False
    for c in s:
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
    if in_str or depth <= 0:
        return s
    return s + ("}" * depth)


def extract_json_relaxed(text: str, *, comma_repair_keys: tuple[str, ...],
                          stray_quote_keys: tuple[str, ...] = ("action",)) -> Optional[dict]:
    """Full best-effort extraction pipeline, in order of preference:

      1. the whole (fence-stripped) text is itself one JSON object.
      2. a bare integer/float (the entire text, nothing else) -- returned
         under the sentinel key `BARE_VALUE_KEY` for the caller to interpret
         per-stage.
      3. the same text after narrow quirk-repairs (brace-stutter, smart
         quotes, missing comma, stray quote before a nested action object).
      4. ALL top-level brace-balanced objects in the repaired text, merged
         in order (later keys win on collision).
      5. the repaired text with any missing trailing `}` appended.
      6. a single greedy `\\{.*\\}` regex match, as a last-resort net.
    """
    s = strip_code_fence(text)

    obj = try_load_dict(s)
    if obj is not None:
        return obj

    bare = try_load_bare_number(s)
    if bare is not None:
        return {BARE_VALUE_KEY: bare}

    repaired = insert_missing_comma_before_keys(normalize_quirks(s), comma_repair_keys)
    repaired = unescape_stray_quote_before_object(repaired, stray_quote_keys)
    obj = try_load_dict(repaired)
    if obj is not None:
        return obj

    obj = merge_balanced_objects(repaired)
    if obj is not None:
        return obj

    obj = try_load_dict(close_unbalanced_braces(repaired))
    if obj is not None:
        return obj

    m = re.search(r"\{.*\}", repaired, re.DOTALL)
    if m:
        obj = try_load_dict(m.group(0))
        if obj is not None:
            return obj
    return None


# Sentinel key a caller checks for after `extract_json_relaxed` to recognise
# "the whole response was just a bare number, no JSON object at all".
BARE_VALUE_KEY = "__bare_value__"
