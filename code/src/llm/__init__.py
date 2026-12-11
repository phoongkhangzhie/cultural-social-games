"""The inference backend: the wire types, the vLLM runtimes, and the decode config.

A game builds its three prompt blocks, wraps them in a `PromptBundle`
(`messages.py`), and sends them through one of the clients in
`games/client.py`. Those run on `vllm_backend.py` (in-process, one model at a
time) or against a server started by `vllm_server_launch.py`.
`run_config.py` holds the per-family decode settings.

The evaluated models are all open-weight, so there is no hosted-API client here.

Nothing in this package knows about any particular game.
"""
from __future__ import annotations

from .messages import PromptBundle, ModelResponse, to_openai_messages

__all__ = ["PromptBundle", "ModelResponse", "to_openai_messages"]
