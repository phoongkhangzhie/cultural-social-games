"""Model interface: prompt assembly, response parsing, and the clients that run them.

The game modules build an `Observation` (the state a deciding agent sees), hand it to
`build_bundle` for byte-stable prompt assembly with prefix-cache breakpoints, send it
through a `ModelClient`, and parse the reply back into an action with `parse_response`.

Backends live alongside: `vllm_backend` for in-process open-weight inference,
`vllm_server_launch` for the served variant, and `run_config` for the per-family
decode settings.
"""
from .game import (
    GameConfig, DEFAULT_GAME, Observation, MemberView, antisocial_targets,
)
from .prompt import (
    build_block1, build_block3, build_bundle, PromptBundle,
    to_anthropic_messages, to_openai_messages,
)
from .client import (
    ModelClient, ModelResponse, MockClient, AnthropicClient, OpenAIClient, load_env,
)
from .parse import parse_response, ParseResult, OK, REFUSAL, PARSE_ERROR, SCHEMA_ERROR

__all__ = [
    "GameConfig", "DEFAULT_GAME", "Observation", "MemberView", "antisocial_targets",
    "build_block1", "build_block3", "build_bundle", "PromptBundle",
    "to_anthropic_messages", "to_openai_messages",
    "ModelClient", "ModelResponse", "MockClient", "AnthropicClient", "OpenAIClient",
    "load_env",
    "parse_response", "ParseResult", "OK", "REFUSAL", "PARSE_ERROR", "SCHEMA_ERROR",
]
