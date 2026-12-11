"""The wire format: one prompt bundle, and the two message shapes it sends as.

`PromptBundle` holds the three blocks with their cache scope recorded; the
converters turn it into an Anthropic request (explicit `cache_control`
breakpoints) or an OpenAI-compatible message array (automatic prefix caching, so
the static blocks merge into one system message).

Each game builds its own blocks -- see `games/pgg_prompt.py` and
`games/coop_prompt.py` -- and they all send through this.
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




def to_anthropic_messages(bundle: PromptBundle) -> dict:
    """Map the bundle to an Anthropic Messages payload with cache breakpoints.

    Block 1 and Block 2 go in `system` as separate text blocks, each marked
    cache_control=ephemeral (breakpoint after each); Block 3 is the user turn and is
    never cached. The two system blocks are ordered global-then-persona so the
    run-wide prefix is the outermost cache key.
    """
    return {
        "system": [
            {"type": "text", "text": bundle.block1,
             "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": bundle.block2,
             "cache_control": {"type": "ephemeral"}},
        ],
        "messages": [
            {"role": "user", "content": bundle.block3},
        ],
    }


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
