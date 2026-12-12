"""Offline tests for provider-neutral response normalization."""

from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness.config import CANDIDATE_MODELS  # noqa: E402
from experiments.llm_evaluation.harness.response import (  # noqa: E402
    AdapterResponse,
    ToolCallRecord,
    normalize_content,
    normalize_metadata,
    normalize_response,
    normalize_tool_calls,
    normalize_usage,
)

CONFIG = CANDIDATE_MODELS[0]


def _normalized(message: Any) -> AdapterResponse:
    return normalize_response(
        message,
        provider=CONFIG.provider,
        model_id=CONFIG.model_id,
    )


def test_normalize_content_from_string_strips_whitespace() -> None:
    assert normalize_content("  hello  ") == "hello"


def test_normalize_content_from_mixed_blocks() -> None:
    content: list[Any] = [
        "Hello",
        {"type": "text", "text": " world "},
        SimpleNamespace(text="again"),
        {"type": "image", "url": "ignored"},
    ]
    assert normalize_content(content) == "Hello world again"


def test_normalize_content_handles_empty_and_unsupported_values() -> None:
    assert normalize_content(["", {"type": "image"}, None]) == ""
    assert normalize_content(123) == "123"


def test_normalize_usage_copies_mapping_and_handles_missing() -> None:
    usage = {"input_tokens": 3, "total_tokens": 8}
    copied = normalize_usage(usage)

    assert copied == usage
    assert copied is not usage
    assert normalize_usage(None) is None
    assert normalize_usage("unavailable") is None


def test_normalize_metadata_defaults_to_empty_dict() -> None:
    assert normalize_metadata(None) == {}
    assert normalize_metadata("unavailable") == {}
    assert normalize_metadata({"finish_reason": "stop"}) == {"finish_reason": "stop"}


def test_normalize_response_captures_all_available_information() -> None:
    message = AIMessage(
        content=["Hello ", {"type": "text", "text": "world"}],
        tool_calls=[{"name": "lookup", "args": {"term": "x"}, "id": "call-1"}],
        invalid_tool_calls=[
            {
                "name": "broken",
                "args": "{oops",
                "id": "call-2",
                "error": "invalid JSON",
            }
        ],
        usage_metadata={"input_tokens": 3, "output_tokens": 5, "total_tokens": 8},
        response_metadata={"finish_reason": "stop", "model_name": CONFIG.model_id},
    )

    response = normalize_response(
        message,
        provider=CONFIG.provider,
        model_id=CONFIG.model_id,
        latency_seconds=1.5,
    )

    assert response.content == "Hello world"
    assert response.raw_content == message.content
    assert response.tool_calls == (
        ToolCallRecord(name="lookup", args={"term": "x"}, id="call-1"),
    )
    assert response.invalid_tool_calls == (
        ToolCallRecord(
            name="broken", args="{oops", id="call-2", error="invalid JSON"
        ),
    )
    assert response.usage == {
        "input_tokens": 3,
        "output_tokens": 5,
        "total_tokens": 8,
    }
    assert response.metadata["finish_reason"] == "stop"
    assert response.latency_seconds == 1.5
    assert response.provider is CONFIG.provider
    assert response.model_id == CONFIG.model_id


def test_no_tool_calls_is_distinct_from_invalid_tool_calls() -> None:
    empty = _normalized(SimpleNamespace(content="ok"))
    invalid = _normalized(
        SimpleNamespace(
            content="ok",
            invalid_tool_calls=[{"args": "{oops", "error": "bad JSON"}],
        )
    )

    assert empty.tool_calls == ()
    assert empty.invalid_tool_calls == ()
    assert invalid.tool_calls == ()
    assert len(invalid.invalid_tool_calls) == 1
    assert invalid.invalid_tool_calls[0].name is None
    assert invalid.invalid_tool_calls[0].args == "{oops"
    assert invalid.invalid_tool_calls[0].error == "bad JSON"


def test_malformed_valid_tool_call_is_preserved_as_invalid() -> None:
    message = SimpleNamespace(
        content="",
        tool_calls=[{"name": "x", "args": "{bad", "id": "call-3"}],
    )

    response = _normalized(message)

    assert response.tool_calls == ()
    assert len(response.invalid_tool_calls) == 1
    record = response.invalid_tool_calls[0]
    assert record.name == "x"
    assert record.args == "{bad"
    assert record.id == "call-3"
    assert "malformed" in str(record.error)


def test_invalid_tool_call_with_missing_fields_is_safe() -> None:
    valid, invalid = normalize_tool_calls(
        SimpleNamespace(invalid_tool_calls=[{"args": None}])
    )

    assert valid == ()
    assert invalid == (
        ToolCallRecord(name=None, args=None, error="invalid tool call"),
    )


def test_unexpected_tool_call_metadata_is_not_discarded() -> None:
    valid, invalid = normalize_tool_calls(
        SimpleNamespace(tool_calls="unexpected", invalid_tool_calls="unexpected")
    )

    assert valid == ()
    assert len(invalid) == 2
    assert all(record.error for record in invalid)


def test_missing_provider_metadata_is_handled_safely() -> None:
    response = _normalized(SimpleNamespace(content="plain"))

    assert response.usage is None
    assert response.metadata == {}
    assert response.tool_calls == ()
    assert response.invalid_tool_calls == ()
    assert response.latency_seconds is None


def test_structured_content_is_preserved_without_loss() -> None:
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": "hi"},
        {"type": "tool_use", "name": "x", "input": {"a": 1}},
    ]

    response = _normalized(SimpleNamespace(content=blocks))

    assert response.content == "hi"
    assert response.raw_content == blocks


def test_adapter_response_is_immutable() -> None:
    response = _normalized(SimpleNamespace(content="ok"))
    with pytest.raises(FrozenInstanceError):
        response.content = "changed"  # type: ignore[misc]


def test_normalize_response_defaults_attempts_to_one() -> None:
    response = _normalized(SimpleNamespace(content="ok"))
    assert response.attempts == 1


def test_normalize_response_accepts_explicit_attempts() -> None:
    response = normalize_response(
        SimpleNamespace(content="ok"),
        provider=CONFIG.provider,
        model_id=CONFIG.model_id,
        attempts=3,
    )
    assert response.attempts == 3
