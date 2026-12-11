"""The wire format: one prompt bundle, and the two message shapes it sends as.

`PromptBundle` holds a call's three blocks with their cache scope recorded,
`to_openai_messages` turns it into the message array every OpenAI-compatible
surface takes (the static blocks merge into one system message, since these
servers prefix-cache automatically), and `ModelResponse` is what comes back.

Each game builds its own blocks -- see `games/pgg_prompt.py` and
`games/coop_prompt.py` -- and both this package and `games/` share these three
types, which is why they live here and depend on nothing.
"""
from __future__ import annotations
from dataclasses import dataclass



# --------------------------------------------------------------------------- #
# BLOCK 1 — global static prefix (cached run-wide)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# BLOCK 3 — dynamic suffix (never cached)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Assembly + cache breakpoints
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PromptBundle:
    """The three blocks for one call, with their cache scope recorded."""
    block1: str   # cached run-wide
    block2: str   # cached per agent (the persona)
    block3: str   # never cached

    def full_text(self) -> str:
        """Plain concatenation — what a non-caching sender would transmit."""
        return f"{self.block1}\n\n{self.block2}\n\n{self.block3}"






def to_openai_messages(bundle: PromptBundle) -> list[dict]:
    """Map the bundle to OpenAI Chat-Completions messages.

    OpenAI caches prompt prefixes **automatically** (no `cache_control` markers), so the
    two static blocks are merged into one system message — Block 1 first (run-wide) then
    Block 2 (persona), preserving the static→specific order so the cached prefix is
    Block 1 (+ Block 2 per agent). Block 3 is the user turn. The system text contains
    the word "JSON", which `response_format={"type":"json_object"}` requires.
    """
    return [
        {"role": "system", "content": f"{bundle.block1}\n\n{bundle.block2}"},
        {"role": "user", "content": bundle.block3},
    ]


@dataclass
class ModelResponse:
    text: str                       # concatenated assistant text (the JSON, ideally)
    stop_reason: Optional[str] = None
    usage: Optional[dict] = None    # token usage incl. cache_read/cache_write if available
    raw: Any = None                 # provider-native response object, for debugging
