# wvs_persona

Value-grounded persona pipeline for the cross-cultural cooperation study. Turns a real
WVS/EVS respondent into a first-person seed encoding **only upstream values + demographics** —
never behaviour, never a country label by default.

Supersedes the `persona_pipeline.py` prototype.

## Install / run

Pure standard library (Python ≥3.10). No dependencies, no network, no API calls.

```bash
python -m wvs_persona.demo                  # render example seeds in every mode
python -m wvs_persona.tests.test_pipeline   # run invariant tests (or: pytest)
```

## API

```python
from wvs_persona import (
    Respondent, normalize_from_row,     # data model + raw-row -> Respondent
    render_seed,                        # Respondent -> first-person seed
    ValueSpace, group_distance,         # standardised cultural-distance metric
    sample_personas, student_like, national,   # sampling frames
)

seed = render_seed(resp)                                  # verbatim, true nationality (default)
seed = render_seed(resp, granularity="graded")            # coarse-bin comparison arm
seed = render_seed(resp, include_label=True, label="Denmark")  # swapped nationality (mechanism control)
seed = render_seed(resp, include_label=True, label="Denmark")   # swapped label
```

## Design invariants (enforced by tests)

| Invariant | Where | Why |
|---|---|---|
| **Anti-circularity** | `Respondent` has no behaviour field; seeds screened against `FORBIDDEN_OUTCOME_TERMS` | the game behaviour must *emerge* from values, not be seeded |
| **Label-free default** | `render_seed(..., include_label=False)` | the strong validation condition — no country cue to retrieve a stereotype/known result from |
| **Granularity as a Phase-0 factor** (item 16) | `granularity="verbatim"` default vs `"graded"` | the dose–response test needs the fine value signal; `verbatim` transmits the raw scale value, `graded` bins it |
| **Two sampling frames** (item 13) | `student_like` (personas) vs `national` (predictor) | matches Herrmann: student participants, national-sample predictor — never alter both sides at once |

## Data source: the Integrated Values Surveys (IVS)

Acquire the **IVS** — the harmonized WVS+EVS trend file (1981–2022) — not the single
waves, so one variable map (`IVS_VARS`) covers every pool. Build it by downloading the
WVS Trend File (JDS Madrid) and the EVS Trend File 1981–2017 (GESIS) and running their
merge syntax. `POOL_SOURCES` maps each Herrmann pool to its country, ISO code, and source
wave (WVS5 for 11 pools; EVS2008 for Athens/Copenhagen/Minsk; WVS4 for Riyadh; Oman has
no contemporaneous microdata). Subset the merged file by `IVS_KEYS["wave"]`/`["country"]`.

## Status / TODO before real data

- **[VERIFY] IVS codes.** `IVS_VARS` holds best-known harmonized variable names; confirm
  every code against the IVS 1981–2022 variable report, and confirm each item is
  *populated* for WVS5 / EVS2008 / WVS4 (the trust battery in particular varies by wave).
  `SINGLE_WAVE_VARS` keeps WVS5/WVS7 codes for non-IVS workflows. Run `codebook_status()`.
- **Oman / Saudi.** Muscat (highest-AP pool) has no WVS/EVS microdata — kept as a
  human-side anchor, excluded from the sim unless a proxy is found (project_state item 55).
  Riyadh is WVS4 (2003) pending the data-quality audit (item 18).
- **Education mapping.** `normalize_from_row` passes `education` through raw; add the
  IVS `X025` code→{lower,middle,higher} map in the real loader.
- **Verbatim verbosity.** The default seed repeats each scale's anchor text per item; a
  refinement is to state the scale once and list items compactly. Left explicit so the
  wording is a deliberate Phase-0 choice, not an accident.
- **Held-out items** (`HELDOUT_ITEMS`) feed the input-fidelity pre-gate; they are never
  rendered into a seed. Expand the set once codebooks are confirmed.

See `research_plan.md` Part I and `project_state.md` (items 4, 13, 16) for the design
rationale — in the vault at `culture-social-sim/_project/docs/`.
