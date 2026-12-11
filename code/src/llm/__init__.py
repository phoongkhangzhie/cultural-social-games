"""
Feasibility probe harness — prompt structure for the AP-elicitability ceiling probe.

Persona (Block 2) comes from `personas.render_seed`; this package adds the game
rules + JSON schema (Block 1), the dynamic state (Block 3), the byte-stable assembly
with prefix-cache breakpoints, and the max-lever single-shot scenario.

See `methodology/probe-ap-elicitability-methods.md`.
"""
from .game import (
    GameConfig, DEFAULT_GAME, Observation, MemberView, antisocial_targets,
)
from .prompt import (
    build_block1, build_block3, build_bundle, PromptBundle,
    to_anthropic_messages, to_openai_messages,
)
from .scenario import (
    HIGH_AP_POOLS, congruent_label, synthetic_high_ap_respondent,
    single_shot_observation,
)
from .client import (
    ModelClient, ModelResponse, MockClient, AnthropicClient, OpenAIClient, load_env,
)
from .parse import parse_response, ParseResult, OK, REFUSAL, PARSE_ERROR, SCHEMA_ERROR
from .score import score_call, aggregate, diagnose, THRESHOLD
from .run_single_shot import run_single_shot, build_personas, model_name
from .roster import (
    RosterEntry, ROSTER, OPEN_WEIGHT, active_roster, ALIGNED_MODELS, make_client,
)

__all__ = [
    "GameConfig", "DEFAULT_GAME", "Observation", "MemberView", "antisocial_targets",
    "build_block1", "build_block3", "build_bundle", "PromptBundle",
    "to_anthropic_messages", "to_openai_messages",
    "HIGH_AP_POOLS", "congruent_label", "synthetic_high_ap_respondent",
    "single_shot_observation",
    "ModelClient", "ModelResponse", "MockClient", "AnthropicClient", "OpenAIClient",
    "load_env",
    "parse_response", "ParseResult", "OK", "REFUSAL", "PARSE_ERROR", "SCHEMA_ERROR",
    "score_call", "aggregate", "diagnose", "THRESHOLD",
    "run_single_shot", "build_personas", "model_name",
    "RosterEntry", "ROSTER", "OPEN_WEIGHT", "active_roster", "ALIGNED_MODELS",
    "make_client",
]
