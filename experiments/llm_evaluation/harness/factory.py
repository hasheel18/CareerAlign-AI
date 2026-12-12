"""Simple provider dispatch for building evaluation adapters."""

from __future__ import annotations

from .adapters.base import ModelAdapter
from .adapters.google import GoogleModelAdapter
from .adapters.groq import GroqModelAdapter
from .config import ModelConfig, Provider


def create_adapter(config: ModelConfig, api_key: str) -> ModelAdapter:
    """Build the adapter matching ``config.provider`` with the given key."""
    if config.provider is Provider.GOOGLE:
        return GoogleModelAdapter(config, api_key)
    if config.provider is Provider.GROQ:
        return GroqModelAdapter(config, api_key)
    raise ValueError(f"Unsupported provider: {config.provider}")
