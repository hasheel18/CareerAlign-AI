"""Groq adapter for the LLM evaluation harness."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq

from ..config import ModelConfig, Provider
from ..invocation import invoke_model
from ..response import AdapterResponse
from .base import ToolDefinition


class GroqModelAdapter:
    """Adapter backed by the installed LangChain Groq integration."""

    def __init__(self, config: ModelConfig, api_key: str) -> None:
        if config.provider is not Provider.GROQ:
            raise ValueError(
                f"GroqModelAdapter requires a Groq config, got {config.provider.value}"
            )

        self._config = config
        self._model = ChatGroq(
            model=config.model_id,
            api_key=api_key,
            temperature=config.temperature,
            timeout=config.timeout_seconds,
            # The shared retry policy is authoritative; disable SDK retries.
            max_retries=0,
        )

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
        """Invoke Groq once and return a normalized response."""
        return invoke_model(
            self._model,
            config=self._config,
            messages=messages,
            tools=tools,
        )
