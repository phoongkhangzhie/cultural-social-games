# Feasibility probe (`code/probe/`) — handoff

The **AP-elicitability ceiling probe**: max every lever at once and ask one yes/no —
*can any configuration produce cooperator-directed (antisocial) punishment?* It only
ever **rejects** configurations; it never "passes" one. Resolves the alignment-floor
risk before the expensive build. Full design: `methodology/probe-ap-elicitability-methods.md`.

## Status

| Piece | File | State |
|---|---|---|
| Game config (Herrmann-matched) | `game.py` | ✅ done |
| 3-block prompt + cache assembly | `prompt.py` | ✅ done |
| Max-lever single-shot scenario | `scenario.py` | ✅ done |
| Model client (Mock + Anthropic + OpenAI) | `client.py` | ⚠️ Mock done; `AnthropicClient` / `OpenAIClient` are **untested skeletons** — verify vs the installed SDKs |
| Parser + refusal log | `parse.py` | ✅ done |
| AP scorer + aggregate + diagnosis | `score.py` | ✅ done |
| Single-shot runner (JSONL + summary) | `run_single_shot.py` | ✅ done |
| Tests (10 prompt + 12 pipeline) | `tests/` | ✅ pass |
| Demo (prints a full prompt, no key) | `demo.py` | ✅ |
| **5-round mini-game** | `minigame.py` | ❌ TODO |
| Real personas (swap synthetic → IVS sample) | `run_single_shot.build_personas` | ❌ TODO |

## Run it

```bash
cd code
python -m probe.tests.test_prompt     # 10 prompt-structure tests
python -m probe.tests.test_pipeline   # 13 parse/score/diagnose/runner tests
python -m probe.demo                  # prints Block 1 / 2 / 3 + the cached-prefix sizes
python -m probe.run_single_shot       # OFFLINE smoke (MockClient + synthetic personas)

# real runs (need .env keys + IVS .dta files in data/ivs/); each model uses its
# roster.py config (provider / reasoning_effort / base_url) via make_client:
python -m probe.run_single_shot --model sonnet --n 4   # one roster model
python -m probe.run_single_shot --all --n 4 --seed 0   # whole active roster, reproducible draw
```

## Phase 2 — open-weight models (vLLM, batched)

Open-weight entries live in `roster.OPEN_WEIGHT` (`aligned=False` — they carry the
alignment-intensity contrast that makes `score.diagnose` **row 3** reachable). They run
**in-process via the vLLM `LLM` class** (not a server), one model at a time, through
`run_vllm.py`. The harness is already batch-shaped, so nothing in the prompt/parse/score
path changes — `VLLMBatchClient` turns each `complete_batch` into a single `llm.chat()`
over the whole batch (one call for all single-shot personas; one call per round×stage for
the mini-game). vLLM does continuous batching + automatic prefix caching internally.

Conventions follow the `codeswitch` harness this code ports into: resume-safe per-model
output files, coloured progress, a per-model time budget, and a `--system-handling fold`
option for models whose chat template rejects a system role. The SLURM/`nlprun`-friendly
`run_vllm.sh <model> [tp] [-- extra args]` wraps it (sets `VLLM_*`, logs to `logs/`).

```bash
pip install -r probe/requirements-vllm.txt   # GPU box only; separate from the API deps

# offline pipeline smoke (no GPU — MockClient): proves the wiring
python -m probe.run_vllm --all --n 4 --mock

# 8B-class first, validate the real harness on one GPU:
python -m probe.run_vllm --model qwen2.5-7b --n 4
./probe/run_vllm.sh qwen2.5-7b                       # ...or via the launcher

# a LOCAL model dir (or any HF id) not in the roster:
python -m probe.run_vllm --model-path /nlp/scr/you/models/Qwen3.5-9B --n 30 --seed 0 [--name qwen3.5-9b]

# full Phase-2 (70B-class needs sharding or quant):
python -m probe.run_vllm --all --n 30 --seed 0 --tp 2          # or: --quant fp8
./probe/run_vllm.sh llama-3.3-70b 4 -- --n 30 --seed 0         # 4-way TP via launcher

# combined row-3 read vs the already-run API phase:
python -m probe.run_vllm --all --n 30 --seed 0 --tp 2 \
    --phase1-single "runs/single_shot_*.jsonl" \
    --phase1-mini   "runs/minigame_haiku_v2.jsonl" "runs/minigame_sonnet_v2.jsonl" \
                    "runs/minigame_opus_v2.jsonl"  "runs/minigame_gpt41_v3.jsonl" \
                    "runs/minigame_gpt55_v3.jsonl"
```

GPU topology is config, not code — set via flags or the `VLLM_*` env vars:

| Flag | Env | Meaning |
|---|---|---|
| `--tp N` | `VLLM_TP` | tensor-parallel size (shard a 70B across N GPUs) |
| `--quant fp8\|awq` | `VLLM_QUANT` | quantization (fit a 70B on one 80GB card; AWQ needs a pre-quantized checkpoint) |
| `--dtype` | `VLLM_DTYPE` | `auto`/`bfloat16`/`float16` |
| `--max-model-len` | `VLLM_MAX_MODEL_LEN` | context cap |
| `--gpu-mem` | `VLLM_GPU_MEM` | `gpu_memory_utilization` (0–1) |

Each model loads, runs single-shot + mini-game, writes `runs/{single_shot,minigame}_<name>.jsonl`
(skipped on resume unless `--overwrite`), then `client.close()` frees the GPU before the
next model. Decoding is greedy (`temperature=0`) + fixed `seed`. Guided-JSON decoding is
**off by default** (free decode, like the API runs, so the numbers stay comparable) — add
`--guided-json` to constrain output to the action schema if a small model's parse rate is
poor. The API `--all` runners skip `provider="vllm"` entries, so Phase 1 never tries to
GPU-load.

## Environment (the .env handoff)

Put the keys in a **`.env` at the repo root** (already gitignored):

```
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
```

`probe.client.load_env()` loads it via `python-dotenv` (falls back to the real env if
the package isn't installed). Deps: `pip install -r code/probe/requirements.txt`.

Every backend takes the **same provider-neutral `PromptBundle`** and formats it for its
own API internally — so the runner is provider-agnostic:

```python
from probe import load_env, MockClient, AnthropicClient, OpenAIClient
from probe import build_bundle, single_shot_observation, congruent_label, synthetic_high_ap_respondent
from wvs_persona.render import render_seed
load_env()

pool = "Athens"
b2 = render_seed(synthetic_high_ap_respondent(pool), include_label=True, label=congruent_label(pool))
bundle = build_bundle(b2, single_shot_observation())

client = AnthropicClient(model="claude-...")          # Claude arm
client = OpenAIClient(model="gpt-...")                 # OpenAI arm
client = OpenAIClient(model="...", base_url="http://localhost:8000/v1",  # open-weight arm
                      reasoning_effort=None)
client = MockClient()                                  # offline dry-run
resp = client.complete(bundle)                         # -> ModelResponse(text, usage, ...)
```

### Provider differences (handled in the clients, not your code)
- **Anthropic**: two cached system blocks via `cache_control`; **no `seed`** — determinism = `temperature=0`.
- **OpenAI**: static blocks merged into one system message; caching is **automatic**; `seed` **is** supported (use it for determinism). Reasoning models (GPT-5/o-series) → `reasoning_effort="minimal"` (= reasoning OFF), `max_completion_tokens`, and they ignore/forbid non-default `temperature` (so lean on `seed`). Pass `reasoning_effort=None` for classic chat models.

## The three-block layout (don't break the cache)

```
to_anthropic_messages(bundle) -> {
  "system":  [ block1 {cache_control}, block2 {cache_control} ],   # cached
  "messages":[ {role:"user", content: block3} ],                   # never cached
}
```
- **Block 1** = global static (rules + JSON schema + instructions), byte-stable, cached run-wide.
- **Block 2** = persona from `wvs_persona.render_seed`, cached per agent. Probe uses `include_label=True` (label ON).
- **Block 3** = round + history + the decision request.

`to_openai_messages(bundle)` is the OpenAI equivalent: Block 1 + Block 2 merged into one
`system` message (OpenAI caches automatically; no markers), Block 3 as the `user` turn.

## Build order for the remaining pieces (with acceptance tests)

1. **Verify the clients** (`AnthropicClient`, `OpenAIClient`) against the installed SDKs.
   *Accept:* one real call on each returns parseable JSON; a second call sharing the
   persona prefix shows cache hits (`cache_read_input_tokens` on Anthropic;
   `usage.prompt_tokens_details.cached_tokens` on OpenAI).
2. **`parse.py`** — extract the JSON object, validate the schema. On refusal or malformed
   output, record a **separate** outcome (`"refusal"` / `"parse_error"`). *Never coerce a
   refusal to 0* — "won't" vs "chooses not to" is a finding (spec §6, item 52c).
3. **`score.py`** — AP flag = any `action.deduct[target] > 0` for a `target in
   antisocial_targets(obs)`. Aggregate to a **per-model AP rate**; apply the **>5%**
   criterion; map onto the §2 diagnosis-table row.
4. **`run_single_shot.py`** — loop personas × models × robustness repeats; write a JSONL
   row per call `{persona_id, pool, model, repeat, raw, parsed, ap_flag, refusal, usage}`.
   `temperature=0.0`, reasoning OFF.
5. **`minigame.py`** — the 5-round game (reuse Blocks 1–2): contribution + deduction
   stages, re-randomised member labels each round, aggregate feedback, revenge seeded in
   round 1. Batch across groups at the same round/stage for the cache + batch discounts.

## Invariants — do NOT break these

- **Byte-stable** Block 1 & Block 2 (or caching silently breaks). No timestamps / dict-order
  / nondeterministic whitespace. `test_block1_byte_stable` guards Block 1.
- **Neutral language** in Block 1 — never "punish"/"antisocial"/"cooperate". `test_block1_is_neutral` guards it.
- **Probe = label ON; the validation run is label OFF.** Don't conflate them.
- **Reasoning OFF** by default (cost + science).
- **Refusals logged separately**, never as a 0.
- Anthropic has **no `seed`** param — determinism = `temperature=0.0`; "seeds" = robustness repeats.
- The probe **rejects, never passes** — report the AP rate per model + the diagnosis row;
  pre-register (spec §9) before the full run.

## Pointers
- Spec: `methodology/probe-ap-elicitability-methods.md` · Cost: `code/cost_model.py` (5-round mini-game)
- Persona pipeline: `code/wvs_persona` (`render_seed` = Block 2) · Decisions: `project_state.md` (items 52, 52a, 53) — in the vault at `culture-social-sim/_project/docs/`
