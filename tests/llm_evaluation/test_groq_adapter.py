"""Offline tests for the Groq adapter."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness import invocation  # noqa: E402
from experiments.llm_evaluation.harness.adapters import groq as groq_adapter  # noqa: E402
from experiments.llm_evaluation.harness.adapters.base import (  # noqa: E402
    ModelAdapter,
    ToolDefinition,
)
from experiments.llm_evaluation.harness.adapters.groq import (  # noqa: E402
    GroqModelAdapter,
)
from experiments.llm_evaluation.harness.config import CANDIDATE_MODELS  # noqa: E402
from experiments.llm_evaluation.harness.errors import (  # noqa: E402
    ErrorCategory,
    ModelInvocationError,
)
from experiments.llm_evaluation.harness.invocation import to_langchain_tools  # noqa: E402
from experiments.llm_evaluation.harness.response import ToolCallRecord  # noqa: E402

GOOGLE_CONFIG, GROQ_120B, GROQ_20B = CANDIDATE_MODELS
API_KEY = "synthetic-groq-key"
TOOLS: list[ToolDefinition] = [
    {
        "name": "lookup",
        "description": "Look up a term.",
        "parameters": {"type": "object"},
    }
]


class HttpError(Exception):
    def __init__(self, status_code: int, message: str = "raw api_key=SECRET") -> None:
        super().__init__(message)
        self.status_code = status_code


class FakeBoundModel:
    def __init__(self, parent: FakeGroqModel) -> None:
        self.parent = parent

    def invoke(self, messages: Any) -> AIMessage:
        return self.parent.invoke(messages)


class FakeGroqModel:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.responder: Any = None
        self.bind_calls: list[Any] = []
        self.invoke_calls: list[Any] = []

    def bind_tools(self, tools: Any) -> FakeBoundModel:
        self.bind_calls.append(tools)
        return FakeBoundModel(self)

    def invoke(self, messages: Any) -> AIMessage:
        self.invoke_calls.append(messages)
        if self.responder is not None:
            return self.responder(len(self.invoke_calls))
        return AIMessage(content="ok")


def _install_fake_model(
    monkeypatch: pytest.MonkeyPatch,
) -> list[FakeGroqModel]:
    created: list[FakeGroqModel] = []

    def factory(**kwargs: Any) -> FakeGroqModel:
        model = FakeGroqModel(**kwargs)
        created.append(model)
        return model

    monkeypatch.setattr(groq_adapter, "ChatGroq", factory)
    return created


@pytest.mark.parametrize("config", [GROQ_120B, GROQ_20B])
def test_construction_uses_approved_groq_configuration(
    monkeypatch: pytest.MonkeyPatch, config: Any
) -> None:
    created = _install_fake_model(monkeypatch)

    adapter = GroqModelAdapter(config, API_KEY)

    assert created[0].kwargs == {
        "model": config.model_id,
        "api_key": API_KEY,
        "temperature": 0,
        "timeout": 30.0,
        "max_retries": 0,
    }
    assert adapter.config is config


def test_construction_rejects_non_groq_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_model(monkeypatch)

    with pytest.raises(ValueError, match="Groq"):
        GroqModelAdapter(GOOGLE_CONFIG, API_KEY)


def test_adapter_satisfies_model_adapter_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_model(monkeypatch)
    assert isinstance(GroqModelAdapter(GROQ_120B, API_KEY), ModelAdapter)


@pytest.mark.parametrize("config", [GROQ_120B, GROQ_20B])
def test_invoke_normalizes_successful_response(
    monkeypatch: pytest.MonkeyPatch, config: Any
) -> None:
    created = _install_fake_model(monkeypatch)
    adapter = GroqModelAdapter(config, API_KEY)
    created[0].responder = lambda _: AIMessage(
        content="  hello  ",
        usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
        response_metadata={"finish_reason": "stop"},
    )
    messages = [HumanMessage(content="hi")]

    response = adapter.invoke(messages)

    assert response.content == "hello"
    assert response.provider is config.provider
    assert response.model_id == config.model_id
    assert response.usage == {
        "input_tokens": 5,
        "output_tokens": 2,
        "total_tokens": 7,
    }
    assert response.metadata == {"finish_reason": "stop"}
    assert response.latency_seconds is not None
    assert created[0].invoke_calls == [messages]


def test_invoke_translates_tools_and_normalizes_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install_fake_model(monkeypatch)
    adapter = GroqModelAdapter(GROQ_20B, API_KEY)
    created[0].responder = lambda _: AIMessage(
        content="",
        tool_calls=[{"name": "lookup", "args": {"term": "x"}, "id": "call-1"}],
        invalid_tool_calls=[{"args": "{bad", "error": "bad JSON"}],
    )

    response = adapter.invoke([HumanMessage(content="hi")], tools=TOOLS)

    assert created[0].bind_calls == [to_langchain_tools(TOOLS)]
    assert response.tool_calls == (
        ToolCallRecord(name="lookup", args={"term": "x"}, id="call-1"),
    )
    assert len(response.invalid_tool_calls) == 1
    assert response.invalid_tool_calls[0].error == "bad JSON"


def test_invoke_retries_transient_errors_without_real_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install_fake_model(monkeypatch)
    adapter = GroqModelAdapter(GROQ_120B, API_KEY)
    sleeps: list[float] = []
    monkeypatch.setattr(invocation.time, "sleep", sleeps.append)

    def responder(attempt: int) -> AIMessage:
        if attempt < 3:
            raise ConnectionError("network")
        return AIMessage(content="recovered")

    created[0].responder = responder

    response = adapter.invoke([HumanMessage(content="hi")])

    assert response.content == "recovered"
    assert len(created[0].invoke_calls) == 3
    assert sleeps == [0.5, 1.0]


def test_invoke_does_not_retry_and_sanitizes_auth_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install_fake_model(monkeypatch)
    adapter = GroqModelAdapter(GROQ_120B, API_KEY)
    sleeps: list[float] = []
    monkeypatch.setattr(invocation.time, "sleep", sleeps.append)

    def raise_auth(_: Any) -> AIMessage:
        raise HttpError(401)

    created[0].responder = raise_auth

    with pytest.raises(ModelInvocationError) as exc_info:
        adapter.invoke([HumanMessage(content="hi")])

    assert exc_info.value.info.category is ErrorCategory.AUTHENTICATION
    assert exc_info.value.attempts == 1
    assert sleeps == []
    assert "SECRET" not in str(exc_info.value)
