# Cultural social simulation: code

Implementation for the study of whether LLMs seeded with real survey respondents'
values reproduce human cross-cultural behaviour in economic games. The code covers
three things and nothing else: **generating cultural personas**, **running the games**,
and **scoring the results**.

Three games, each rebuilt from a published human experiment that supplies the ground
truth:

| game | source experiment | what an agent does |
|---|---|---|
| PGG | Herrmann, Thöni & Gächter (2008) | repeated public-goods game, 10 rounds, fixed partners, anonymous punishment |
| PCG | Romano et al. parochialism | cooperate with a co-national or a foreigner |
| CSG | Dorrough & Glöckner | one partner from each of six nations, including own |

## Setup

Python via [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml` / `uv.lock`).

```bash
cd code && uv sync
```

API keys go in `code/.env` (git-ignored) as `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`.
Open-weight models run in-process through vLLM and need no key.

Source datasets are **not** in this repo (large, and separately licensed). Each
loader looks under `data/<dataset>/` at the repository root, and each can be
redirected with an environment variable:

| variable | dataset |
|---|---|
| `CSB_IVS_DIR` | Integrated Values Survey (WVS + EVS) |
| `CSB_HERRMANN_DIR` | Herrmann, Thöni & Gächter (2008) |
| `ROMANO_DATA_DIR` | Romano et al. (2021) |
| `CSB_DORROUGH_DIR` | Dorrough & Glöckner (2016) |
| `CSB_ENGEL_DIR` | Engel (2011) dictator meta-analysis |
| `CSB_SWEEP_DIR` | banked run records (default `results/`) |
| `CSB_METRICS_DIR` | metric CSVs, read and written (default `metrics/`) |

Tests that need a dataset skip cleanly when it is absent, so a fresh clone runs
green; point the variables at your copies to enable them.

Run modules from `code/src/`, since `-m` only adds the working directory to the path:

```bash
cd code/src && python -m <package>.<module>
```

## 1. Generate personas

Personas are drawn from Integrated Values Survey respondents and rendered into
prompt text. The roster is frozen to a file so that every model sees a byte-identical
persona set.

```bash
cd code/src
python -m runner.freeze \
    --wvs <path to WVS .dta> --evs <path to EVS .dta> \
    --seed 0 --out ../../data/personas-frozen.jsonl
```

Produces 19,600 personas spanning 44 countries. Renderer and sampling live in
`personas/`; the frozen file is re-read at run time and byte-identity checked, so
regenerating it with a changed renderer invalidates prior runs by design.

The canonical roster is the repo-root `data/personas-frozen.jsonl`. Note that `--out`
defaults to the **cwd-relative** `data/personas-frozen.jsonl`, so a bare invocation
from `code/src/` writes a second copy at `code/src/data/` instead of updating the
canonical one. Pass the explicit path above, and pass the same path to `run_full`'s
`--personas-frozen`, so that only one frozen roster ever exists.

## 2. Run the games

`games/` holds everything needed to play a game: the shared engine plus the
per-game modules, prefixed `pgg_*` (Herrmann) and `coop_*` (Romano and Dorrough).
`llm/` holds the inference backend the games call into: the wire types, the
in-process vLLM runtime, the server launcher, and the per-model run-config
registry. Every evaluated model is open-weight, so there is no hosted-API
client; `--backend server` will talk to any OpenAI-compatible endpoint, which is
the seam to use for a hosted model.

Single model:

```bash
cd code/src
python -m runner.run \
    --model-name <name> --model-path <hf id or local path> \
    --backend offline --tp 1 --seeds 0 \
    --personas-frozen ../../data/personas-frozen.jsonl \
    --wvs <path to WVS .dta> --evs <path to EVS .dta>
```

`--games` restricts which of the three run; omitting `--seeds` uses the frozen
default set rather than seed 0 alone.

Two backends serve open-weight models, and both need vLLM installed, which is
not a declared dependency here because it pins CUDA:

```bash
uv pip install vllm
```

`--backend offline` builds the engine in this process (vLLM's `LLM` class), one
model at a time on the local GPU. Nothing to launch, and `--port`/`--skip-launch`
are ignored. This is what produced the paper's open-weight numbers.

`--backend server` (the default) launches `vllm serve` itself, waits for
readiness, and shuts it down at the end; pass `--skip-launch` to point `--port`
at a server you brought up yourself, or at any other OpenAI-compatible endpoint.
The two backends apply the same run-config transforms and are tested for output
parity.

`runner.run` is the only entry point and depends on no particular compute
environment. It runs one model end to end and writes records to
`<out-dir>/<model>/seed_0/records.jsonl.gz`; a complete bank is 454,196 records per
model. Whatever subset of games `--games` selects, a seed directory holds one
`records.jsonl` and one `run_manifest.json` naming the games that produced it.

Long runs checkpoint and resume: re-invoking the same command picks up where it
stopped, replaying only the groups or cells that did not finish.
`CSB_OFFLINE_CHUNK` sets checkpoint granularity (default 1000).

Each run ends with a parse-recovery audit. Every decision record stores its raw
text whatever the parse outcome, so a run-time parse failure can be re-read
afterwards -- but what that buys differs by game. PCG and CSG decisions are
one-shot calls no other agent observes, so re-parsing repairs them completely,
and that repair is applied automatically at score time. PGGP feeds each period
forward to the next, so a failure at period `k` means the rest of the group
acted on a fallback screen at `k+1..n`; recovering the value cannot undo that.
The audit therefore reports PGGP contamination rather than repairing it, and a
flagged group needs the run repeated. `python -m runner.reparse --runs-dir <dir>`
runs the same audit over existing records.

Invariants the runners hold, which tests enforce:

- Prompt blocks are byte-stable (cache-safe) and neutral. They never name the outcome
  terms being measured.
- The persona states its own nationality. `include_label` selects which nationality is
  shown, true or swapped; the swapped-label arm is a mechanism control.
- Reasoning is off throughout, and decoding is deterministic (`temperature=0` for
  Anthropic, which has no seed; a fixed seed for OpenAI).
- Refusals are recorded as `outcome="refusal"` and never coerced to a zero action.

The defaults are right for most models. Reach for a flag when a specific symptom
shows up: high parse-failure that is chain-of-thought rather than garbled JSON →
`--no-think`; a base (non-instruct) checkpoint echoing the prompt → `--raw
--guided-json`; genuinely garbled JSON the parser cannot recover → `--guided-json`
(off by default, since it would coerce a schema-valid action and so hide refusals,
which are a finding); a model that will not fit on one card → `--tp N`, then
`--quant` or `--max-model-len`. `python -m runner.run --help` lists them all.

## 3. Score the results

One command scores every banked model. Pure post-hoc over the records: no API
calls, no GPU, and safe to re-run.

```bash
cd code/src && python -m scoring
```

It runs five steps in dependency order (the extractors read the observables the
first step builds, and the final scorer reads all of them) and writes the three
fidelity scores the paper's headline table reports.

The paper reports more than those scores, and `--analysis` continues into the
rest: the uniform-random baseline and which models clear it, split-half
reliability and bootstrap confidence intervals, the Glass's Delta and lnVR
comparison against the human within-population distribution, and the WEIRD
gradient of fidelity against cultural distance from the US.

```bash
cd code/src && python -m scoring --analysis
```

`python -m scoring --list` shows every step; `--only <step>` runs one step when
iterating on a single metric.

### Regenerating the human-side anchors

Three modules rebuild the human anchors the scorers carry as frozen constants.
They read a published dataset or the frozen persona roster rather than the banked
records, so they sit outside both phases above and run on their own:

```bash
cd code/src
python -m scoring.weird_axis        # the CFst cultural-distance axis, diffed against the frozen table
python -m scoring.romano_audit      # the Romano in-group premium per country
python -m scoring.human.dorrough_audit   # the Dorrough expectation and behaviour anchors
```

Each takes `--help`. `weird_axis` reads the roster named by `--personas-frozen`
(or `CSB_PERSONAS_FROZEN`, default `data/personas-frozen.jsonl`), writes the
regenerated table with `--out` and exits non-zero under `--check` if any value
differs from `scoring/human/data/weird_axis_frozen.csv`. The two audits take
`--data-dir` (or the dataset variables above), run their guards against the
published values, and write their table with `--out`. They are also reachable as
`python -m scoring --only <step>`.

Paths resolve from the repo root, so a clone works from any directory and under
any name. Override either root when the data lives elsewhere:

```bash
CSB_SWEEP_DIR=/scratch/records CSB_METRICS_DIR=/tmp/out python -m scoring
```

Fidelity scores come from the audited scorers, which run the **identical** metric
code over simulated and human data (`scoring/human/herrmann_audit.py`,
`scoring/observables/herrmann_validate.py`). Metric definitions and
the rationale for each gate live in the note directories (`methodology/`,
`experiments/`), not here.

Beyond the headline table, the same package holds the supporting results the paper
reports: `null_defense.py` (bootstrap CIs and split-half reliability),
`random_baseline.py` (expected chance floor over generation seeds),
`beats_chance.py`, the ceiling derivations `ceilings_{herrmann,romano,dorrough}.py`,
and the WEIRD-gradient and variance-ratio analyses.

## The published prompts

`data/prompts/` holds the exact prompt text and response records for one scripted
run of each game: `herrmann_*`, `parochialism_*`, `stereotype_*`. These are the
prompts the evaluated models saw, and they correspond to Appendix B of the paper.

```bash
cd code && uv run python -m pytest -q
```

Replays each game through `Runner` with a scripted client and asserts the result
is byte-identical to those files. Hermetic: no API key, no GPU, no dataset. A
failure means the prompt text has moved, which is the one thing that must not
change silently.

To regenerate them after an intended prompt change:

```bash
cd code/src && python -m games.tests.test_golden_herrmann
```

## How a game is put together

Every game implements one interface, `Game` in `games/base.py`, with four methods:
`build_conversations()`, `plan()`, `records()`, and `seed_manifest()`. The runner
drives that interface and never needs to know which game it is running.

Underneath, each game separates its *mechanics* from its *adapter*:

| game | mechanics | adapter |
|---|---|---|
| PGGP | `pgg_design.py` — fixed groups, 10 periods, N and P conditions, per-round relabelling | `herrmann.py` |
| PCG | `coop_design.py` — the game's types, payoff configs and design cells | `two_turn.py` (`ParochialismGame`) |
| CSG | the same, different payoff config | `two_turn.py` (`StereotypeGame`) |

PCG and CSG share one engine because both are two-turn games. Each adapter binds
only a game name and a transfer scale, so both live beside the engine in
`two_turn.py`; everything else is inherited.

## Layout

```
src/
  personas/    1. generate cultural personas from IVS respondents
                  load_ivs.py, sampling.py   draw respondents
                  render.py, codebook.py     render them into prompt text
                  build.py                   assemble the per-pool persona sets
  games/       2. define and play the three games
                  base.py, engine.py, client.py, records.py   shared contract + transport
                  pgg_design.py, herrmann.py                  PGGP design + adapter
                  coop_design.py                              PCG/CSG types + design cells
                  coop_prompt.py, coop_parse.py               their prompts + responses
                  two_turn.py                                 the shared engine + both games
  scoring/     3. score fidelity against the human experiments
                  __main__.py       the three pipelines, in order
                  transforms.py     the fidelity transforms every scorer shares
                  observables/      banked records -> per-model observables
                  scores/           observables -> the three scores
                                      herrmann_hds.py  S_pgg
                                      romano_rdh.py    S_par
                                      dorrough_score.py S_ste
                                      build_scores.py  assembles the deliverables
                  human/            human-side targets, ceilings, anchors + data/
                  analysis/         the eight analyses the paper reports
  runner/      the compute-agnostic harness that drives stages 1 and 2
                  run.py      THE entry point
                  freeze.py   persona freezing
                  design.py, reparse.py
  llm/         inference backend: wire types, vLLM runtime + launcher, decode config
  text_repair.py
```
