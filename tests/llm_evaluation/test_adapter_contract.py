"""Offline tests for the provider-neutral adapter contract."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_type_hints

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness.adapters import (  # noqa: E402
    ModelAdapter,
    ToolDefinition,
)
from experiments.llm_evaluation.harness.config import (  # noqa: E402
    CANDIDATE_MODELS,
    ModelConfig,
)
from experiments.llm_evaluation.harness.response import AdapterResponse  # noqa: E402


class _CompliantAdapter:
    """Minimal implementation using only neutral tool dictionaries."""

    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        self.received_tools: Sequence[ToolDefinition] | None = None

    @property
    def config(self) -> ModelConfig:
        return self._config

    def invoke(self, messages: Any, *, tools: Any = None) -> AdapterResponse:
        self.received_tools = tools
        return AdapterResponse(
            provider=self._config.provider,
            model_id=self._config.model_id,
            content="ok",
        )


class _IncompleteAdapter:
    """Has configuration only; must not satisfy the protocol."""

    @property
    def config(self) -> ModelConfig:
        return CANDIDATE_MODELS[0]


def test_compliant_adapter_satisfies_protocol() -> None:
    assert isinstance(_CompliantAdapter(CANDIDATE_MODELS[0]), ModelAdapter)


def test_incomplete_adapter_does_not_satisfy_protocol() -> None:
    assert not isinstance(_IncompleteAdapter(), ModelAdapter)


def test_tool_definition_is_a_plain_dictionary() -> None:
    tool: ToolDefinition = {
        "name": "lookup",
        "description": "Look up a term.",
        "parameters": {
            "type": "object",
            "properties": {"term": {"type": "string"}},
        },
    }

    assert isinstance(tool, dict)
    assert tool["name"] == "lookup"
    assert tool["parameters"]["type"] == "object"


def test_invoke_accepts_neutral_tool_definitions() -> None:
    adapter = _CompliantAdapter(CANDIDATE_MODELS[0])
    tools: list[ToolDefinition] = [
        {
            "name": "lookup",
            "description": "Look up a term.",
            "parameters": {"type": "object"},
        }
    ]

    response = adapter.invoke([], tools=tools)

    assert adapter.received_tools == tools
    assert isinstance(response, AdapterResponse)


def test_invoke_allows_omitted_tools() -> None:
    adapter = _CompliantAdapter(CANDIDATE_MODELS[0])
    adapter.invoke([])
    assert adapter.received_tools is None


def test_contract_has_no_structured_output_invocation() -> None:
    assert not hasattr(ModelAdapter, "invoke_structured")


def test_tools_annotation_does_not_reference_langchain_types() -> None:
    hints = get_type_hints(ModelAdapter.invoke)
    assert "langchain" not in str(hints["tools"]).lower()


def test_protocol_rejects_unrelated_object() -> None:
    assert not isinstance(object(), ModelAdapter)
