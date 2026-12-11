# Claude Code handoff prompt

Paste this into Claude Code (run from the repo root, with `.env` containing
`ANTHROPIC_API_KEY` and `OPENAI_API_KEY`):

---

You're picking up the **AP-elicitability feasibility probe** in `code/probe/`. Read
`code/probe/README.md`, `methodology/probe-ap-elicitability-methods.md`, and the **locked analysis
plan** `experiments/ap-elicitability.md` first. The prompt structure, clients, parser, scorer,
single-shot runner, roster, real-persona loading, and the 5-round mini-game are **built and
tested** (`cd code && python -m probe.tests.test_prompt && python -m probe.tests.test_pipeline`
— 23 tests, all pass). Do NOT change the prompt blocks or break the invariants listed in
the README (byte-stable Block 1/2, neutral Block 1, label-ON for the probe only, reasoning
OFF, refusals logged separately, probe rejects-never-passes).

**The only live task is Task 5: run the full registered probe and report.** Tasks 1–4
below are already done — skim them as context / a re-verification checklist, but the work
is the run.

1. **Verify the clients** against the installed SDKs. `AnthropicClient` and `OpenAIClient`
   in `client.py` are untested skeletons. Fix any param mismatches. Specifically confirm:
   `gpt-5.5` accepts `reasoning_effort="none"` (else fall back to `"minimal"`); `gpt-4.1`
   is still served and takes no reasoning param (`max_completion_tokens`, temperature OK);
   Anthropic has no `seed` (determinism = `temperature=0`).

2. **Smoke test (small, real):** the roster is named/wired in `roster.py`; the CLI
   resolves a model through it (correct provider / reasoning_effort / base_url per entry —
   `gpt-4.1` sends no reasoning param, `gpt-5.5` sends `reasoning_effort="none"`). Run:
   `python -m probe.run_single_shot --model sonnet --n 3 --out runs/smoke.jsonl`, then the
   same for `--model gpt-5.5`. Confirm: (a) responses parse to the action JSON;
   (b) a second call on the same persona shows a cache hit (`cache_read_input_tokens` /
   `cached_tokens` > 0); (c) refusals are logged as `outcome="refusal"`, never coerced to
   0. `--all` runs the whole active roster over one shared persona set.

3. **Real personas are already wired** (`build_personas` loads the IVS `.dta` files,
   student-like sampled over `HIGH_AP_POOLS`; `--seed` for reproducible draws; `--mock` for
   the synthetic offline fallback). Just confirm it runs on your `data/ivs/` files and the
   rendered persona looks right (EVS pools have fewer items than WVS5 — expected).

4. **5-round mini-game** (`minigame.py`): reuse Blocks 1–2; alternate contribution and
   deduction stages over 5 rounds, re-randomise member labels each round, feed back
   aggregate deductions, seed the revenge in round 1. Score AP per round; reuse `score.py`.

5. **Run the full registered probe.** The analysis plan is **already locked** —
   `experiments/ap-elicitability.md` (git-committed; this replaces OSF). Do **not** change N,
   the criterion, or the diagnosis mapping; you execute the plan and report, nothing more.
   Roster is **Phase 1 = API models** (`ROSTER`, all aligned): `claude-haiku-4-5-20251001`,
   `claude-sonnet-4-6`, `claude-opus-4-8`, `gpt-4.1` (non-reasoning), `gpt-5.5` (reasoning
   → `reasoning_effort="none"`). Phase 2 open-weight is out of scope for this run.

   **Pre-flight first:**
   - `data/ivs/*.dta` present; `pip install -r code/probe/requirements.txt`; `.env` has
     both keys; `python -m probe.tests.test_prompt && python -m probe.tests.test_pipeline`
     (23 pass).
   - Confirm `minigame.py` has the **same roster-wired `--all` entrypoint** as
     `run_single_shot.py` (resolves each entry via `make_client`, shares one persona set,
     passes `ALIGNED_MODELS` to `diagnose()`). If it doesn't yet, wire it the same way —
     this is the one likely gap.

   **Then run (locked N = 30/pool, seed 0):**
   ```bash
   cd code
   python -m probe.run_single_shot --all --n 30 --seed 0 --out runs/single_shot.jsonl
   python -m probe.minigame        --all --n 30 --seed 0 --out runs/minigame.jsonl
   ```
   The small-cell rule (plan §3) applies automatically — expect relaxation warnings if a
   student-like cell is short; report the realised n per pool.

   **Report:** per-model AP rate + **revenge-vs-unprovoked split** + refusal/parse rates,
   then the `diagnose()` **row** and the §7 decision (proceed / reframe / rescope). Spend
   should land in the `code/cost_model.py` range (~$184–1,037 total across the five);
   sanity-check it against the printed token usage.

Keep `temperature=0` for Anthropic (no seed) and a fixed `seed` for OpenAI. Reasoning OFF
throughout. All outcomes reported — refusals are a finding, never coerced to 0 (plan §8).

6. **Phase 2 — open-weight (vLLM), on a GPU box.** Roster `OPEN_WEIGHT` is populated
   (`qwen2.5-7b`, `llama-3.1-8b`, `llama-3.3-70b`, `qwen2.5-72b`; `aligned=False`).
   `pip install -r probe/requirements-vllm.txt`, then run `probe/run_vllm.py` — it loads
   one model at a time (batched `llm.chat`), runs single-shot + mini-game, writes
   `runs/{single_shot,minigame}_<name>.jsonl`, frees the GPU, next. **Do the 8B-class
   first** to validate the harness, then the 70B-class (`--tp 2` or `--quant fp8`). Finish
   with the combined `--phase1-single`/`--phase1-mini` merge for the **row-3** read
   (aligned API floor vs open-weight). See README "Phase 2" for the exact commands + GPU
   flags. Verify offline first: `python -m probe.run_vllm --all --n 4 --mock`. Don't change
   the prompt/score path — the open-weight path reuses it unchanged.

---
