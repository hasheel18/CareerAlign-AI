"""Configuration limits applied by the common tool execution boundary."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["DEFAULT_TOOL_LIMITS", "ToolLimits"]


def _require_positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


@dataclass(frozen=True)
class ToolLimits:
    """Tool-independent envelope limits protecting LLM-facing serialization.

    ``max_args_chars`` bounds the serialized LLM-supplied arguments before
    validation; ``max_content_chars`` bounds the LLM-visible observation.
    Domain-specific limits (query length, top-k, fetch size) belong to the
    individual tools. Exceeding either limit fails closed instead of
    truncating evidence or arguments.
    """

    max_args_chars: int = 8_000
    max_content_chars: int = 32_000

    def __post_init__(self) -> None:
        _require_positive_int(self.max_args_chars, "max_args_chars")
        _require_positive_int(self.max_content_chars, "max_content_chars")


DEFAULT_TOOL_LIMITS = ToolLimits()
