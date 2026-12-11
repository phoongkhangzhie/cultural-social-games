"""The model interface: the wire format, the clients, and the backends.

A game builds its three prompt blocks, wraps them in a `PromptBundle`
(`llm.messages`), and sends them through a client. `client.py` covers the hosted
APIs (Anthropic, OpenAI, and their batch endpoints); `vllm_backend.py` runs
open-weight models in-process; `vllm_server_launch.py` starts a vLLM server for
the served variant; `run_config.py` holds the per-family decode settings.

Nothing here knows about any particular game. The game logic lives in `games/`.
"""
from __future__ import annotations

from .messages import PromptBundle, to_anthropic_messages, to_openai_messages
from .client import (
    ModelClient, ModelResponse, MockClient, AnthropicClient, OpenAIClient, load_env,
)

__all__ = [
    "PromptBundle", "to_anthropic_messages", "to_openai_messages",
    "ModelClient", "ModelResponse", "MockClient", "AnthropicClient", "OpenAIClient",
    "load_env",
]
