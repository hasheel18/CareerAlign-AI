"""Google Gemini adapter for the LLM evaluation harness."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from ..config import ModelConfig, Provider
from ..invocation import invoke_model
from ..response import AdapterResponse
from .base import ToolDefinition


class GoogleModelAdapter:
    """Adapter backed by the installed LangChain Google GenAI integration."""

    def __init__(self, config: ModelConfig, api_key: str) -> None:
        if config.provider is not Provider.GOOGLE:
            raise ValueError(
                f"GoogleModelAdapter requires a Google config, got {config.provider.value}"
            )

        self._config = config
        options: dict[str, Any] = {
            "model": config.model_id,
            "api_key": api_key,
            "vertexai": False,
            "request_timeout": config.timeout_seconds,
            # The shared retry policy is authoritative; disable SDK retries.
            "retries": 0,
        }
        if config.temperature is not None:
            options["temperature"] = config.temperature
        self._model = ChatGoogleGenerativeAI(**options)

    @property
    def config(self) -> ModelConfig:
        """Immutable configuration used to build the underlying model."""
        return self._config

    def invoke(
        self,
        messages: Sequence[BaseMessage],
        *,
        tools: Sequence[ToolDefinition] | None = None,
    ) -> AdapterResponse:
        """Invoke Gemini once and return a normalized response."""
        return invoke_model(
            self._model,
            config=self._config,
            messages=messages,
            tools=tools,
        )
