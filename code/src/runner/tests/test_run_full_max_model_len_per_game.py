"""
2026-07-19 per-game max_model_len task: `runner.run.resolve_max_model_len`
+ `clamp_max_model_len_to_native` -- herrmann needs a large context window
(measured max ~13.1K tokens under the THIN persona), parochialism/
stereotype_recall need far less (measured max 967/972 tokens over the full
record set) -- running them at the old uniform 16384 wasted ~94% of the KV
budget and throttled concurrency ~8x.

2026-07-20 update: herrmann's default raised 16384 -> 28672 to fix the rich-
persona context-overflow regression (the much longer rich frozen-persona
system prompt + herrmann's genuine multi-turn accumulation pushed period-3+
punishment-condition prompts past 16384, leaving no room to generate --
empty output, transport error, ~40% of herrmann records). See
`run_full.py`'s `GAME_MAX_MODEL_LEN_DEFAULTS` comment for the full
measurement + KV-feasibility writeup.

2026-07-20 update #2: parochialism/stereotype_recall's default ALSO raised,
2048 -> 4096 (the herrmann fix above didn't touch these two games -- same
rich persona overflowed their unchanged 2048 default, ~49%/53%
schema_error on gemma-3-1b-it). Unlike herrmann, these two games are
2-turn/bounded (no multi-round accumulation), so the new default is sized
from a closed-form worst case (assistant1 saturating the harness's own
1024-token generation cap), not an empirical tail -- see the
`GAME_MAX_MODEL_LEN_DEFAULTS` comment for the full measurement.

2026-07-20 update #3 (round 2, same day): 4096 was deployed + validated on
the cluster but was STILL insufficient for gemma-3-1b-it (~48%
schema_error persisted at the confirmed-deployed 4096 window, real ERR
`prompt` reaching 7,187 chars) even though llama-3.2-3b-instruct hit 100%
ok at the same 4096. Re-measured with the CORRECTED production persona
(`items=PRIMARY_SEED`, shorter than round 1's `items=None`) across the
FULL rich-re-run roster's tokenizers -- the closed-form worst-case model
converges to ~2,900-2,973 tokens for EVERY tokenizer (cannot distinguish
gemma-3-1b-it's real failure from llama-3.2-3b's real success), an
unresolved gap between the model and reality. Raised to 16384 -- reusing
herrmann's own already-production-validated value (28672 is bigger, so
16384's KV/throughput profile needs no new analysis) rather than another
tight, possibly-wrong number -- see the `GAME_MAX_MODEL_LEN_DEFAULTS`
comment's ROUND 2 section for the full writeup.

Resolution order (highest priority first), per game:
  1. an explicit --max-model-len-<game> flag
  2. the global --max-model-len override (back-compat -- wins for every game
     if set)
  3. the per-game default (GAME_MAX_MODEL_LEN_DEFAULTS)
...then clamp to the model's native context (config.json's
max_position_embeddings, nesting-aware -- mirrors run_full_model.sbatch's own
NATIVE probe).

Mirrors the `resolve_n_tables` / test_run_full_n_resolution.py convention in
this same directory: a pure function of `(games, args)` (an
argparse.Namespace) so it's unit-testable without invoking the GPU-launch
path.
"""
from __future__ import annotations
import argparse
import json
import os

from runner.run import (
    GAME_MAX_MODEL_LEN_DEFAULTS,
    resolve_max_model_len,
    _read_native_max_position_embeddings,
    _clamp_to_native,
    clamp_max_model_len_to_native,
)


def _args(**overrides):
    base = dict(max_model_len=None, max_model_len_herrmann=None,
               max_model_len_parochialism=None, max_model_len_stereotype=None)
    base.update(overrides)
    return argparse.Namespace(**base)


# --------------------------------------------------------------------------- #
# resolve_max_model_len
# --------------------------------------------------------------------------- #

def test_bare_invocation_defaults_to_the_per_game_defaults():
    """No flags at all -- every game resolves to its own measured default:
    herrmann's 28672, and parochialism/stereotype_recall's 16384 (never the
    pre-rich-persona-fix 2048, nor round 1's insufficient 4096)."""
    effective, per_game = resolve_max_model_len(
        ("herrmann", "parochialism", "stereotype_recall"), _args())
    assert per_game == {"herrmann": 28672, "parochialism": 16384,
                        "stereotype_recall": 16384}
    assert effective == 28672   # max across the requested games


def test_herrmann_default_is_28672_and_not_below_16384_for_the_others():
    """herrmann raised 16384 -> 28672, 2026-07-20 (rich-persona context-
    overflow regression fix); parochialism/stereotype_recall raised
    2048 -> 4096 -> 16384, same date (2nd rich-persona overflow, the coop
    games -- 4096 was deployed + validated insufficient for gemma-3-1b-it in
    round 2 -- see run_full.py's GAME_MAX_MODEL_LEN_DEFAULTS comment)."""
    assert GAME_MAX_MODEL_LEN_DEFAULTS["herrmann"] == 28672
    # Guard against a future accidental regression without re-measuring AND
    # without a real cluster-validated re-run (round 1's tighter 4096 bound
    # was already falsified in the field once).
    assert GAME_MAX_MODEL_LEN_DEFAULTS["parochialism"] >= 16384
    assert GAME_MAX_MODEL_LEN_DEFAULTS["stereotype_recall"] >= 16384


def test_single_game_job_effective_equals_that_games_default():
    effective, per_game = resolve_max_model_len(("parochialism",), _args())
    assert per_game == {"parochialism": 16384}
    assert effective == 16384


def test_global_override_wins_over_every_per_game_default():
    effective, per_game = resolve_max_model_len(
        ("herrmann", "parochialism", "stereotype_recall"),
        _args(max_model_len=9999))
    assert per_game == {"herrmann": 9999, "parochialism": 9999,
                        "stereotype_recall": 9999}
    assert effective == 9999


def test_per_game_flag_wins_over_global_override():
    """The most specific override (a per-game flag) beats the global
    override, which in turn beats the per-game default."""
    effective, per_game = resolve_max_model_len(
        ("herrmann", "parochialism"),
        _args(max_model_len=9999, max_model_len_parochialism=1234))
    assert per_game == {"herrmann": 9999, "parochialism": 1234}
    assert effective == 9999


def test_per_game_flags_resolve_independently_when_only_one_is_set():
    effective, per_game = resolve_max_model_len(
        ("herrmann", "parochialism", "stereotype_recall"),
        _args(max_model_len_stereotype=5000))
    assert per_game == {"herrmann": 28672, "parochialism": 16384,
                        "stereotype_recall": 5000}
    assert effective == 28672


def test_effective_is_the_max_across_requested_games_never_truncates():
    """A job running more than one game (e.g. the unsharded all-3-games
    default) must build its ONE engine at the biggest requested game's
    context, never truncate a bigger game down to a smaller one's."""
    effective, _ = resolve_max_model_len(
        ("parochialism", "stereotype_recall"), _args(max_model_len_stereotype=20000))
    assert effective == 20000


# --------------------------------------------------------------------------- #
# native-context clamp
# --------------------------------------------------------------------------- #

def test_read_native_max_position_embeddings_flat(tmp_path):
    cfg = {"max_position_embeddings": 4096}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert _read_native_max_position_embeddings(str(tmp_path)) == 4096


def test_read_native_max_position_embeddings_nested_text_config(tmp_path):
    """gemma-3-style configs nest the field under text_config."""
    cfg = {"text_config": {"max_position_embeddings": 8192}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert _read_native_max_position_embeddings(str(tmp_path)) == 8192


def test_read_native_max_position_embeddings_missing_file_returns_zero(tmp_path):
    assert _read_native_max_position_embeddings(str(tmp_path)) == 0


def test_read_native_max_position_embeddings_malformed_json_returns_zero(tmp_path):
    (tmp_path / "config.json").write_text("not valid json{{{")
    assert _read_native_max_position_embeddings(str(tmp_path)) == 0


def test_clamp_to_native_reduces_when_over():
    assert _clamp_to_native(16384, 4096) == 4096


def test_clamp_to_native_noop_when_under_or_equal():
    assert _clamp_to_native(2048, 4096) == 2048
    assert _clamp_to_native(4096, 4096) == 4096


def test_clamp_to_native_noop_when_native_unknown():
    assert _clamp_to_native(16384, 0) == 16384


def test_clamp_max_model_len_to_native_clamps_herrmann_and_coop_on_small_native_model(tmp_path):
    """With the round-2 16384 coop default, an 8192-native model
    (gemma-2-class) now clamps ALL THREE games -- herrmann's 28672 AND the
    coop games' 16384 both exceed 8192 (unlike round 1's 4096, which stayed
    under 8192 unclamped)."""
    (tmp_path / "config.json").write_text(json.dumps({"max_position_embeddings": 8192}))
    per_game = {"herrmann": 28672, "parochialism": 16384, "stereotype_recall": 16384}
    effective, clamped = clamp_max_model_len_to_native(per_game, str(tmp_path))
    assert clamped == {"herrmann": 8192, "parochialism": 8192, "stereotype_recall": 8192}
    assert effective == 8192


def test_clamp_max_model_len_to_native_clamps_parochialism_on_2048_native_model(tmp_path):
    """A hypothetical model with a native context BELOW the new 16384 coop
    default must still clamp the coop games down too, same as herrmann --
    the per-game defaults are not exempt from the native-context guard just
    because they were raised."""
    (tmp_path / "config.json").write_text(json.dumps({"max_position_embeddings": 2048}))
    per_game = {"parochialism": 16384, "stereotype_recall": 16384}
    effective, clamped = clamp_max_model_len_to_native(per_game, str(tmp_path))
    assert clamped == {"parochialism": 2048, "stereotype_recall": 2048}
    assert effective == 2048


def test_clamp_max_model_len_to_native_is_noop_when_config_missing(tmp_path):
    per_game = {"herrmann": 28672, "parochialism": 2048}
    effective, clamped = clamp_max_model_len_to_native(per_game, str(tmp_path))
    assert clamped == per_game
    assert effective == 28672
