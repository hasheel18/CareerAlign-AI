"""Provider-neutral contract for LLM evaluation adapters."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, TypedDict, runtime_checkable

from langchain_core.messages import BaseMessage

from ..config import ModelConfig
from ..response import AdapterResponse


class ToolDefinition(TypedDict):
    """Neutral tool declaration: name, description, and JSON-schema input."""

    name: str
    description: str
    parameters: dict[str, Any]


@runtime_checkable
class ModelAdapter(Protocol):
    """Minimal interface implemented by each provider adapter.

    Tools are plain dictionaries, not provider SDK or LangChain tool objects,
    so callers remain independent of a provider's tool representation.
    Structured-output invocation is intentionally not part of this contract.
    """

    @property
    def config(self) -> ModelConfig:
        """Immutable configuration used to build the underlying model."""
        ...

    def invoke(
        self,
        messages: Sequence[BaseMessage],
        *,
        tools: Sequence[ToolDefinition] | None = None,
    ) -> AdapterResponse:
        """Invoke the model once and return a normalized response."""
        ...
