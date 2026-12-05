"""Offline tests for the shared model invocation core."""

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
from experiments.llm_evaluation.harness.adapters.base import ToolDefinition  # noqa: E402
from experiments.llm_evaluation.harness.config import CANDIDATE_MODELS  # noqa: E402
from experiments.llm_evaluation.harness.errors import (  # noqa: E402
    ErrorCategory,
    ModelInvocationError,
)
from experiments.llm_evaluation.harness.invocation import (  # noqa: E402
    invoke_model,
    to_langchain_tools,
)
from experiments.llm_evaluation.harness.response import ToolCallRecord  # noqa: E402

CONFIG = CANDIDATE_MODELS[0]
TOOLS: list[ToolDefinition] = [
    {
        "name": "lookup",
        "description": "Look up a term.",
        "parameters": {"type": "object", "properties": {"term": {"type": "string"}}},
    }
]


class HttpError(Exception):
    def __init__(self, status_code: int, message: str = "raw api_key=SECRET") -> None:
        super().__init__(message)
        self.status_code = status_code


class FakeBoundModel:
    """Runnable returned by ``bind_tools``."""

    def __init__(self, parent: FakeModel) -> None:
        self.parent = parent

    def invoke(self, messages: Any) -> AIMessage:
        return self.parent.invoke(messages)


class FakeModel:
    def __init__(self, responder: Any = None) -> None:
        self.responder = responder
        self.bind_calls: list[Any] = []
        self.invoke_calls: list[Any] = []
        self.bind_error: Exception | None = None

    def bind_tools(self, tools: Any) -> FakeBoundModel:
        self.bind_calls.append(tools)
        if self.bind_error is not None:
            raise self.bind_error
        return FakeBoundModel(self)

    def invoke(self, messages: Any) -> AIMessage:
        self.invoke_calls.append(messages)
        if self.responder is not None:
            return self.responder(len(self.invoke_calls))
        return AIMessage(content="ok")


def _fixed_clock(monkeypatch: pytest.MonkeyPatch, start: float, end: float) -> None:
    values = iter([start, end])

    def counter() -> float:
        try:
            return next(values)
        except StopIteration:
            return end

    monkeypatch.setattr(invocation.time, "perf_counter", counter)


def test_to_langchain_tools_translates_neutral_definitions() -> None:
    assert to_langchain_tools(TOOLS) == [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a term.",
                "parameters": {
                    "type": "object",
                    "properties": {"term": {"type": "string"}},
                },
            },
        }
    ]


def test_to_langchain_tools_handles_empty_and_multiple_tools() -> None:
    assert to_langchain_tools([]) == []
    assert len(to_langchain_tools(TOOLS + TOOLS)) == 2


def test_invoke_model_without_tools_normalizes_response_and_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fixed_clock(monkeypatch, 10.0, 11.234)
    message = AIMessage(
        content=["Hello", {"type": "text", "text": "world"}],
        usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
        response_metadata={"finish_reason": "stop"},
    )
    fake = FakeModel(responder=lambda _: message)
    messages = [HumanMessage(content="hi")]

    response = invoke_model(
        fake,
        config=CONFIG,
        messages=messages,
        sleep=lambda _: None,
    )

    assert response.content == "Hello world"
    assert response.provider is CONFIG.provider
    assert response.model_id == CONFIG.model_id
    assert response.usage == {
        "input_tokens": 5,
        "output_tokens": 2,
        "total_tokens": 7,
    }
    assert response.metadata == {"finish_reason": "stop"}
    assert response.latency_seconds == 1.234
    assert fake.bind_calls == []
    assert fake.invoke_calls == [messages]


def test_invoke_model_binds_translated_tools_and_normalizes_calls() -> None:
    fake = FakeModel(
        responder=lambda _: AIMessage(
            content="",
            tool_calls=[{"name": "lookup", "args": {"term": "x"}, "id": "call-1"}],
            invalid_tool_calls=[{"args": "{bad", "error": "bad JSON"}],
        )
    )

    response = invoke_model(
        fake,
        config=CONFIG,
        messages=[HumanMessage(content="hi")],
        tools=TOOLS,
        sleep=lambda _: None,
    )

    assert fake.bind_calls == [to_langchain_tools(TOOLS)]
    assert response.tool_calls == (
        ToolCallRecord(name="lookup", args={"term": "x"}, id="call-1"),
    )
    assert len(response.invalid_tool_calls) == 1
    assert response.invalid_tool_calls[0].error == "bad JSON"


def test_invoke_model_retries_transient_errors() -> None:
    sleeps: list[float] = []

    def responder(attempt: int) -> AIMessage:
        if attempt < 3:
            raise ConnectionError("network")
        return AIMessage(content="recovered")

    fake = FakeModel(responder=responder)

    response = invoke_model(
        fake,
        config=CONFIG,
        messages=[HumanMessage(content="hi")],
        sleep=sleeps.append,
    )

    assert response.content == "recovered"
    assert len(fake.invoke_calls) == 3
    assert sleeps == [0.5, 1.0]


def test_invoke_model_sanitizes_non_retryable_errors() -> None:
    sleeps: list[float] = []

    def raise_auth(_: Any) -> AIMessage:
        raise HttpError(401)

    fake = FakeModel(responder=raise_auth)

    with pytest.raises(ModelInvocationError) as exc_info:
        invoke_model(
            fake,
            config=CONFIG,
            messages=[HumanMessage(content="hi")],
            sleep=sleeps.append,
        )

    error = exc_info.value
    assert error.info.category is ErrorCategory.AUTHENTICATION
    assert error.attempts == 1
    assert sleeps == []
    assert "SECRET" not in str(error)


def test_bind_tools_failure_also_uses_sanitized_path() -> None:
    fake = FakeModel()
    fake.bind_error = HttpError(400)

    with pytest.raises(ModelInvocationError) as exc_info:
        invoke_model(
            fake,
            config=CONFIG,
            messages=[HumanMessage(content="hi")],
            tools=TOOLS,
            sleep=lambda _: None,
        )

    assert exc_info.value.info.category is ErrorCategory.INVALID_REQUEST
    assert fake.invoke_calls == []
