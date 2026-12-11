"""personas -- turn a real survey respondent into a first-person persona seed.

The seed encodes ONLY upstream value constructs and demographics. It never
encodes behaviour, and never a country label unless explicitly asked for.

Import the submodule you need:

    from personas.respondent import Respondent, normalize_from_row
    from personas.render import render_seed
    from personas.codebook import PRIMARY_SEED, simulated_pools
    from personas.sampling import sample_personas

Reading order for a newcomer:

    codebook.py       item metadata and survey variable codes (the foundation)
    respondent.py     one respondent's normalised value profile
    render.py         Respondent -> persona text (deterministic, no LLM)
    sampling.py       which respondents to draw, per game
    load_ivs.py       read the IVS trend file into Respondents
    value_distance.py distance BETWEEN agents in value space

Design invariants, enforced by tests:
  * anti-circularity: no behavioural field exists, and no outcome term appears
    in any seed;
  * the persona states its own nationality (2026-07-20 change): `include_label`
    selects WHICH nationality is shown, true or swapped, never whether it shows.
    The swapped-label arm is a mechanism control, not the headline condition.
    This concerns the persona's OWN nationality; suppressing the *partner's*
    label is a separate knob owned by the game layer;
  * granularity is an explicit factor ("verbatim" default, "graded" comparison).

Design rationale lives in the note directories, not here: see
`methodology/persona-redesign/` for the persona construction and `methodology/`
for the pre-registration notes.
"""
