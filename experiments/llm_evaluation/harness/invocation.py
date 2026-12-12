"""Shared model invocation path used by all provider adapters."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from .adapters.base import ToolDefinition
from .config import ModelConfig
from .errors import ModelInvocationError
from .response import AdapterResponse, normalize_response
from .retry import run_with_retries_detailed


def to_langchain_tools(tools: Sequence[ToolDefinition]) -> list[dict[str, Any]]:
    """Translate neutral tool dictionaries to LangChain's function-tool format.

    Both installed integrations accept this format through ``bind_tools``,
    so no provider-specific tool conversion lives in the adapters.
    """
    return [
        convert_to_openai_tool(
            {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            }
        )
        for tool in tools
    ]


def invoke_model(
    model: BaseChatModel,
    *,
    config: ModelConfig,
    messages: Sequence[BaseMessage],
    tools: Sequence[ToolDefinition] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> AdapterResponse:
    """Invoke one model with the shared retry policy and normalize its output.

    Tool binding happens inside the retried operation so every failure passes
    through the sanitized error path. ``sleep`` is optional and allows tests to
    avoid real delays.
    """

    def operation() -> Any:
        runnable = model.bind_tools(to_langchain_tools(tools)) if tools else model
        return runnable.invoke(messages)

    started = time.perf_counter()
    try:
        outcome = run_with_retries_detailed(
            operation,
            sleep=sleep if sleep is not None else time.sleep,
        )
    except ModelInvocationError as exc:
        exc.latency_seconds = round(time.perf_counter() - started, 3)
        raise

    latency_seconds = round(time.perf_counter() - started, 3)
    return normalize_response(
        outcome.value,
        provider=config.provider,
        model_id=config.model_id,
        latency_seconds=latency_seconds,
        attempts=outcome.attempts,
    )
