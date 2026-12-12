"""Provider-neutral adapter contract and its concrete implementations."""

from typing import Any

from .base import ModelAdapter, ToolDefinition

__all__ = [
    "GoogleModelAdapter",
    "GroqModelAdapter",
    "ModelAdapter",
    "ToolDefinition",
]


def __getattr__(name: str) -> Any:
    """Load concrete adapters on demand.

    Eager imports here would form a cycle: ``invocation`` imports the base
    contract, while the adapters import ``invocation``.
    """
    if name == "GoogleModelAdapter":
        from .google import GoogleModelAdapter

        return GoogleModelAdapter
    if name == "GroqModelAdapter":
        from .groq import GroqModelAdapter

        return GroqModelAdapter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
