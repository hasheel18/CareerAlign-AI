"""Unit and LangChain-boundary tests for the common tool execution boundary."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator, Mapping
from typing import Annotated, Any

import pytest
from langchain_core.tools import InjectedToolArg, StructuredTool, ToolException
from pydantic import BaseModel, ConfigDict, ValidationError

from backend.ingestion.errors import ErrorCode as IngestionErrorCode
from backend.ingestion.errors import IngestionError, IngestionStage
from backend.rag.errors import InvalidScopeError, RetrievalFailedError
from backend.schemas.tools import (
    TOOL_ERROR_MESSAGES,
    ToolErrorCode,
    ToolPayload,
    ToolResult,
    ToolStatus,
)
from backend.tools.config import ToolLimits
from backend.tools.execution import build_structured_tool, execute_tool, tool_result_from_message

from .conftest import (
    INTERNAL_MARKER,
    SCOPE_TOKEN,
    SENSITIVE_MARKER,
    TOOL_NAME,
    EchoArgs,
    EchoPayload,
    LargePayload,
    echo_invoke,
    make_tool,
)
from .tool_contract import (
    AsyncRecordingCallback,
    RecordingCallback,
    invoke_async_tool_call,
    invoke_tool_call,
)


def test_execute_tool_returns_success_content_and_artifact() -> None:
    """Executor returns compact sanitized JSON plus the full local artifact."""
    content, result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args={"query": "synthetic query"},
        args_schema=EchoArgs,
        invoke=echo_invoke,
    )
    assert result.status is ToolStatus.SUCCESS
    assert result.error is None
    assert isinstance(result.data, EchoPayload)
    assert result.data.text == "local:synthetic query"
    assert json.loads(content) == {
        "tool_name": TOOL_NAME,
        "status": "success",
        "data": {"length": len("local:synthetic query")},
    }


def test_execute_tool_accepts_string_tool_input() -> None:
    """String tool input is validated against the first schema field."""
    content, result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args="synthetic query",
        args_schema=EchoArgs,
        invoke=echo_invoke,
    )
    assert result.status is ToolStatus.SUCCESS
    assert json.loads(content)["data"] == {"length": len("local:synthetic query")}


@pytest.mark.parametrize(
    ("raw_args", "expected_code"),
    [
        ({"query": {"sensitive": SENSITIVE_MARKER}}, ToolErrorCode.INVALID_ARGUMENTS),
        ({"query": 123}, ToolErrorCode.INVALID_ARGUMENTS),
        ({"query": "ok", "candidate_scope": SCOPE_TOKEN}, ToolErrorCode.INVALID_ARGUMENTS),
        ({"query": object()}, ToolErrorCode.INVALID_ARGUMENTS),
        ("x" * 8_001, ToolErrorCode.LIMIT_EXCEEDED),
    ],
)
def test_execute_tool_sanitizes_invalid_or_oversized_arguments(
    raw_args: Any, expected_code: ToolErrorCode
) -> None:
    """Argument validation and limits fail closed with fixed safe messages."""
    content, result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args=raw_args,
        args_schema=EchoArgs,
        invoke=echo_invoke,
    )
    assert result.status is ToolStatus.ERROR
    assert result.data is None
    assert result.error is not None
    assert result.error.code is expected_code
    assert result.error.message == TOOL_ERROR_MESSAGES[expected_code]
    assert "document_id" not in result.error.as_dict()
    assert SENSITIVE_MARKER not in content
    assert SCOPE_TOKEN not in content


@pytest.mark.parametrize(
    ("exc", "expected_code"),
    [
        (
            IngestionError(IngestionErrorCode.EMBEDDING_NOT_CONFIGURED, IngestionStage.EMBEDDING),
            ToolErrorCode.NOT_CONFIGURED,
        ),
        (
            IngestionError(IngestionErrorCode.FILE_TOO_LARGE, IngestionStage.VALIDATION),
            ToolErrorCode.LIMIT_EXCEEDED,
        ),
        (InvalidScopeError(), ToolErrorCode.DEPENDENCY_FAILED),
        (RetrievalFailedError(), ToolErrorCode.DEPENDENCY_FAILED),
        (RuntimeError(f"{SENSITIVE_MARKER} {SCOPE_TOKEN}"), ToolErrorCode.INTERNAL_ERROR),
    ],
)
def test_execute_tool_translates_dependency_and_unexpected_errors(
    exc: Exception, expected_code: ToolErrorCode
) -> None:
    """Upstream sanitized errors and raw exceptions produce one safe envelope."""

    def _failing(args: EchoArgs) -> EchoPayload:
        raise exc

    content, result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args={"query": "ok"},
        args_schema=EchoArgs,
        invoke=_failing,
    )
    assert result.status is ToolStatus.ERROR
    assert result.error is not None
    assert result.error.code is expected_code
    assert result.error.message == TOOL_ERROR_MESSAGES[expected_code]
    assert SENSITIVE_MARKER not in content
    assert SCOPE_TOKEN not in content
    assert result._cause is not None
    assert result._cause.__cause__ is exc
    assert SENSITIVE_MARKER not in repr(result)
    assert SENSITIVE_MARKER not in result.as_llm_content()


def test_execute_tool_fails_closed_on_invalid_payload_or_serialization() -> None:
    """Non-conforming payloads and non-JSON serialization map to INTERNAL_ERROR."""

    def _bad_type(args: EchoArgs) -> ToolPayload:  # type: ignore[return-value]
        return {"query": args.query}  # type: ignore[return-value]

    def _nan_payload(args: EchoArgs) -> ToolPayload:
        class _Nan(ToolPayload):
            def as_llm_dict(self) -> dict[str, Any]:
                return {"value": float("nan")}

        return _Nan()

    for bad_invoke in (_bad_type, _nan_payload):
        content, result = execute_tool(
            tool_name=TOOL_NAME,
            raw_args={"query": "ok"},
            args_schema=EchoArgs,
            invoke=bad_invoke,
        )
        assert result.status is ToolStatus.ERROR
        assert result.error is not None
        assert result.error.code is ToolErrorCode.INTERNAL_ERROR
        assert json.loads(content)["error"]["message"] == (
            TOOL_ERROR_MESSAGES[ToolErrorCode.INTERNAL_ERROR]
        )


def test_execute_tool_content_limit_fails_without_truncation() -> None:
    """Oversized LLM content fails closed instead of emitting partial data."""
    limits = ToolLimits(max_args_chars=8_000, max_content_chars=256)
    content, result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args={"query": "ok"},
        args_schema=EchoArgs,
        invoke=lambda args: LargePayload(text="x" * 40_000),
        limits=limits,
    )
    assert result.status is ToolStatus.ERROR
    assert result.error is not None
    assert result.error.code is ToolErrorCode.LIMIT_EXCEEDED
    assert len(content) <= limits.max_content_chars
    assert "x" * 40_000 not in content


def test_invalid_static_tool_names_are_rejected() -> None:
    """Invalid static tool names fail fast instead of collapsing to 'tool'."""
    with pytest.raises(ValueError):
        execute_tool(
            tool_name="bad\nname",
            raw_args={"query": "ok"},
            args_schema=EchoArgs,
            invoke=echo_invoke,
        )
    with pytest.raises(ValueError):
        build_structured_tool(
            name="Bad Name",
            description="Invalid name",
            args_schema=EchoArgs,
            invoke=echo_invoke,
        )


def test_exact_argument_and_content_limits_are_allowed() -> None:
    """Values exactly at the configured limits succeed; one char over fails."""
    query = "q" * 300
    arg_size = len(json.dumps({"query": query}, ensure_ascii=False, separators=(",", ":")))
    limits = ToolLimits(max_args_chars=arg_size, max_content_chars=32_000)
    content, result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args={"query": query},
        args_schema=EchoArgs,
        invoke=echo_invoke,
        limits=limits,
    )
    assert result.status is ToolStatus.SUCCESS
    assert len(json.dumps({"query": query}, ensure_ascii=False, separators=(",", ":"))) == (
        limits.max_args_chars
    )

    over_args, over_result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args={"query": query + "x"},
        args_schema=EchoArgs,
        invoke=echo_invoke,
        limits=limits,
    )
    assert over_result.error.code is ToolErrorCode.LIMIT_EXCEEDED
    assert json.loads(over_args)["error"]["code"] == "limit_exceeded"

    def _variable_payload(args: EchoArgs) -> LargePayload:
        return LargePayload(text=args.query)

    exact_content, exact_result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args={"query": query},
        args_schema=EchoArgs,
        invoke=_variable_payload,
        limits=ToolLimits(max_args_chars=8_000, max_content_chars=32_000),
    )
    assert exact_result.status is ToolStatus.SUCCESS
    exact_len = len(exact_content)
    assert exact_len > 250

    content_limits = ToolLimits(max_args_chars=8_000, max_content_chars=exact_len)
    at_limit_content, at_limit_result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args={"query": query},
        args_schema=EchoArgs,
        invoke=_variable_payload,
        limits=content_limits,
    )
    assert at_limit_result.status is ToolStatus.SUCCESS
    assert at_limit_content == exact_content

    tight_content = ToolLimits(max_args_chars=8_000, max_content_chars=exact_len - 1)
    over_content, over_content_result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args={"query": query},
        args_schema=EchoArgs,
        invoke=_variable_payload,
        limits=tight_content,
    )
    assert over_content_result.error.code is ToolErrorCode.LIMIT_EXCEEDED
    assert len(over_content) <= tight_content.max_content_chars


def test_execute_tool_stops_before_serializing_oversized_arguments() -> None:
    """An oversized mapping aborts size measurement without reading all items."""

    class _ExplodingMapping(Mapping[str, Any]):
        def __iter__(self) -> Iterator[str]:
            yield "query"
            raise AssertionError("limit check read beyond the first item")

        def __len__(self) -> int:
            return 1_000_000

        def __getitem__(self, key: str) -> Any:
            return "x" * 100_000

    content, result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args=_ExplodingMapping(),
        args_schema=EchoArgs,
        invoke=echo_invoke,
        limits=ToolLimits(max_args_chars=20, max_content_chars=32_000),
    )
    assert result.status is ToolStatus.ERROR
    assert json.loads(content)["error"]["code"] == ToolErrorCode.LIMIT_EXCEEDED.value


def test_structured_tool_langchain_validation_error_is_sanitized() -> None:
    """Pre-executor LangChain ValidationError never reaches callbacks or model."""
    callback = RecordingCallback()
    tool = make_tool()
    # Invalid arg type fails inside BaseTool._parse_input before execute_tool;
    # Pydantic's raw error text would otherwise echo the sensitive payload.
    message = invoke_tool_call(
        tool,
        {"query": {"sensitive": f"{SENSITIVE_MARKER} {SCOPE_TOKEN} {INTERNAL_MARKER}"}},
        callback,
    )
    assert message.status == "error"
    assert SENSITIVE_MARKER not in message.content
    assert SCOPE_TOKEN not in message.content
    assert INTERNAL_MARKER not in message.content
    assert callback.errors == []
    assert callback.start_inputs == [{}]
    assert callback.start_input_strs == ["{}"]
    content = json.loads(message.content)
    assert content["error"]["code"] == ToolErrorCode.INVALID_ARGUMENTS.value
    assert content["error"]["message"] == TOOL_ERROR_MESSAGES[ToolErrorCode.INVALID_ARGUMENTS]
    assert "document_id" not in content["error"]


def test_structured_tool_callbacks_and_schema_exclude_injected_scope() -> None:
    """Injected server-owned scope is absent from LLM schema, callbacks, and content."""

    class ScopedArgs(BaseModel):
        model_config = ConfigDict(frozen=True, extra="forbid")

        query: str
        scope: Annotated[str, InjectedToolArg()]

    def _scoped_invoke(args: ScopedArgs) -> EchoPayload:
        assert args.scope == SCOPE_TOKEN
        return EchoPayload(text=f"local:{args.query}")

    tool = build_structured_tool(
        name=TOOL_NAME,
        description="Synthetic scoped lookup tool.",
        args_schema=ScopedArgs,
        invoke=_scoped_invoke,
    )
    assert "scope" not in tool.args
    assert "scope" in tool.get_input_schema().model_fields

    callback = RecordingCallback()
    message = invoke_tool_call(
        tool,
        {"query": "synthetic query", "scope": SCOPE_TOKEN},
        callback,
    )
    assert message.status == "success"
    assert SCOPE_TOKEN not in message.content
    assert callback.errors == []
    assert callback.start_inputs == [{}]
    assert callback.start_input_strs == ["{}"]


def test_structured_tool_executor_failure_does_not_emit_callback_error() -> None:
    """Executor failures are handled before LangChain's on_tool_error hook."""
    callback = RecordingCallback()

    def _failing(args: EchoArgs) -> EchoPayload:
        raise ValidationError.from_exception_data(
            "EchoArgs",
            [
                {
                    "type": "value_error",
                    "loc": ("query",),
                    "input": args.query,
                    "ctx": {"error": ValueError(f"secret {SENSITIVE_MARKER}")},
                }
            ],
        )

    tool = make_tool(invoke=_failing)
    message = invoke_tool_call(tool, {"query": "ok"}, callback)
    assert json.loads(message.content)["error"]["code"] == (
        ToolErrorCode.INVALID_ARGUMENTS.value
    )
    assert SENSITIVE_MARKER not in message.content
    assert callback.errors == []
    assert callback.start_inputs == [{}]
    assert callback.start_input_strs == ["{}"]


def test_structured_tool_callbacks_hide_sensitive_arguments_and_allow_execution() -> None:
    """Raw arguments stay out of callbacks while legitimate execution proceeds."""
    observed: list[str] = []
    sensitive = f"{SENSITIVE_MARKER} {SCOPE_TOKEN} {INTERNAL_MARKER}"

    def _recording_invoke(args: EchoArgs) -> EchoPayload:
        observed.append(args.query)
        return EchoPayload(text=f"local:{args.query}")

    tool = make_tool(invoke=_recording_invoke)
    callback = RecordingCallback()
    message = invoke_tool_call(tool, {"query": sensitive}, callback)
    assert message.status == "success"
    assert observed == [sensitive]
    assert callback.errors == []
    assert callback.start_inputs == [{}]
    assert callback.start_input_strs == ["{}"]
    for text in (message.content, str(callback.start_inputs), str(callback.start_input_strs)):
        assert SENSITIVE_MARKER not in text
        assert SCOPE_TOKEN not in text
        assert INTERNAL_MARKER not in text

    # Raw string input is normalized before BaseTool.run's on_tool_start call.
    callback_str = RecordingCallback()
    string_message = tool.run(sensitive, callbacks=[callback_str])
    assert observed[-1] == sensitive
    assert callback_str.start_inputs == [{}]
    assert callback_str.start_input_strs == ["{}"]
    assert SENSITIVE_MARKER not in string_message
    assert SCOPE_TOKEN not in string_message

    # Execution failures also keep arguments out of callbacks.
    callback_failure = RecordingCallback()

    def _failing(args: EchoArgs) -> EchoPayload:
        raise RuntimeError(sensitive)

    failing_tool = make_tool(invoke=_failing)
    failure_message = invoke_tool_call(failing_tool, {"query": sensitive}, callback_failure)
    assert callback_failure.errors == []
    assert callback_failure.start_inputs == [{}]
    assert callback_failure.start_input_strs == ["{}"]
    assert SENSITIVE_MARKER not in failure_message.content


def test_tool_result_from_message_normalizes_langchain_status_inconsistency() -> None:
    """Downstream callers get one typed outcome across all failure paths."""
    tool = make_tool()
    callback = RecordingCallback()
    invalid = invoke_tool_call(
        tool,
        {"query": {"secret": f"{SENSITIVE_MARKER} {SCOPE_TOKEN}"}},
        callback,
    )
    assert invalid.status == "error"
    assert invalid.artifact is None
    invalid_outcome = tool_result_from_message(invalid)
    assert invalid_outcome.status is ToolStatus.ERROR
    assert invalid_outcome.error.code is ToolErrorCode.INVALID_ARGUMENTS
    assert invalid_outcome.error.tool_name == TOOL_NAME

    def _failing(args: EchoArgs) -> EchoPayload:
        raise RuntimeError(f"{SENSITIVE_MARKER} {SCOPE_TOKEN}")

    failing_tool = make_tool(invoke=_failing)
    executed = invoke_tool_call(failing_tool, {"query": "ok"})
    assert executed.status == "success"
    assert isinstance(executed.artifact, ToolResult)
    executed_outcome = tool_result_from_message(executed)
    assert executed_outcome is executed.artifact
    assert executed_outcome.status is ToolStatus.ERROR
    assert executed_outcome.error.code is ToolErrorCode.INTERNAL_ERROR
    assert SENSITIVE_MARKER not in executed_outcome.as_llm_content()


def test_handle_tool_error_backstop_returns_fixed_safe_envelope() -> None:
    """LangChain's ToolException handler produces the same sanitized envelope."""
    base = make_tool()
    sensitive = f"{SENSITIVE_MARKER} {SCOPE_TOKEN}"

    def _raise_tool_exception(**raw_args: Any) -> tuple[str, ToolResult]:
        raise ToolException(sensitive)

    backstop = StructuredTool.from_function(
        func=_raise_tool_exception,
        name=TOOL_NAME,
        description="Synthetic backstop tool.",
        args_schema=EchoArgs,
        response_format="content_and_artifact",
        handle_validation_error=base.handle_validation_error,
        handle_tool_error=base.handle_tool_error,
    )
    callback = RecordingCallback()
    message = invoke_tool_call(backstop, {"query": "ok"}, callback)
    assert message.status == "error"
    assert callback.errors == []
    assert SENSITIVE_MARKER not in message.content
    assert SCOPE_TOKEN not in message.content
    outcome = tool_result_from_message(message)
    assert outcome.status is ToolStatus.ERROR
    assert outcome.error.code is ToolErrorCode.INTERNAL_ERROR
    assert outcome.error.message == TOOL_ERROR_MESSAGES[ToolErrorCode.INTERNAL_ERROR]
    assert "document_id" not in outcome.error.as_dict()


@pytest.mark.parametrize(
    "invalid_schema",
    [
        None,
        {"type": "object", "properties": {}},
        int,
        EchoArgs(query="ok"),
        123,
    ],
)
def test_build_structured_tool_rejects_invalid_args_schema(invalid_schema: Any) -> None:
    """Invalid args_schema fails fast before any StructuredTool is constructed."""
    with pytest.raises(TypeError, match="args_schema must be a Pydantic BaseModel subclass"):
        build_structured_tool(
            name=TOOL_NAME,
            description="Synthetic tool with invalid schema.",
            args_schema=invalid_schema,
            invoke=echo_invoke,
        )


def test_async_callbacks_hide_sensitive_arguments_and_injected_scope() -> None:
    """arun/ainvoke redact callbacks on success, failure, string inputs, and scope."""
    observed: list[str] = []
    sensitive = f"{SENSITIVE_MARKER} {SCOPE_TOKEN} {INTERNAL_MARKER}"

    class ScopedArgs(BaseModel):
        model_config = ConfigDict(frozen=True, extra="forbid")

        query: str
        scope: Annotated[str, InjectedToolArg()]

    def _recording_invoke(args: EchoArgs) -> EchoPayload:
        observed.append(args.query)
        return EchoPayload(text=f"local:{args.query}")

    def _scoped_invoke(args: ScopedArgs) -> EchoPayload:
        observed.append(args.query)
        assert args.scope == SCOPE_TOKEN
        return EchoPayload(text=f"local:{args.query}")

    tool = build_structured_tool(
        name=TOOL_NAME,
        description="Synthetic async lookup tool.",
        args_schema=EchoArgs,
        invoke=_recording_invoke,
    )
    scoped_tool = build_structured_tool(
        name=TOOL_NAME,
        description="Synthetic scoped async lookup tool.",
        args_schema=ScopedArgs,
        invoke=_scoped_invoke,
    )

    async def _scenario() -> None:
        callback = AsyncRecordingCallback()
        message = await invoke_async_tool_call(tool, {"query": sensitive}, callback)
        assert message.status == "success"
        assert observed[-1] == sensitive
        assert callback.start_inputs == [{}]
        assert callback.start_input_strs == ["{}"]
        assert callback.errors == []
        assert SENSITIVE_MARKER not in message.content
        assert SCOPE_TOKEN not in message.content
        assert INTERNAL_MARKER not in message.content
        assert tool_result_from_message(message).status is ToolStatus.SUCCESS

        invalid_callback = AsyncRecordingCallback()
        invalid = await invoke_async_tool_call(
            tool, {"query": {"secret": sensitive}}, invalid_callback
        )
        assert invalid.status == "error"
        assert invalid_callback.start_inputs == [{}]
        assert invalid_callback.start_input_strs == ["{}"]
        assert invalid_callback.errors == []
        assert SENSITIVE_MARKER not in invalid.content
        assert SCOPE_TOKEN not in invalid.content
        assert INTERNAL_MARKER not in invalid.content
        assert tool_result_from_message(invalid).error.code is ToolErrorCode.INVALID_ARGUMENTS

        def _failing(args: EchoArgs) -> EchoPayload:
            raise RuntimeError(sensitive)

        failing_tool = make_tool(invoke=_failing)
        failure_callback = AsyncRecordingCallback()
        failure = await invoke_async_tool_call(
            failing_tool, {"query": sensitive}, failure_callback
        )
        assert failure_callback.start_inputs == [{}]
        assert failure_callback.start_input_strs == ["{}"]
        assert failure_callback.errors == []
        assert SENSITIVE_MARKER not in failure.content
        assert tool_result_from_message(failure).error.code is ToolErrorCode.INTERNAL_ERROR

        arun_callback = AsyncRecordingCallback()
        arun_message = await tool.arun(sensitive, callbacks=[arun_callback])
        assert observed[-1] == sensitive
        assert arun_callback.start_inputs == [{}]
        assert arun_callback.start_input_strs == ["{}"]
        assert arun_callback.errors == []
        assert SENSITIVE_MARKER not in arun_message
        assert SCOPE_TOKEN not in arun_message
        assert INTERNAL_MARKER not in arun_message

        str_callback = AsyncRecordingCallback()
        str_message = await tool.ainvoke(sensitive, config={"callbacks": [str_callback]})
        assert observed[-1] == sensitive
        assert str_callback.start_inputs == [{}]
        assert str_callback.start_input_strs == ["{}"]
        assert str_callback.errors == []
        assert SENSITIVE_MARKER not in str_message
        assert SCOPE_TOKEN not in str_message

        assert "scope" not in scoped_tool.args
        assert "scope" in scoped_tool.get_input_schema().model_fields
        scope_callback = AsyncRecordingCallback()
        scoped_message = await invoke_async_tool_call(
            scoped_tool,
            {"query": "legitimate query", "scope": SCOPE_TOKEN},
            scope_callback,
        )
        assert scoped_message.status == "success"
        assert scope_callback.start_inputs == [{}]
        assert scope_callback.start_input_strs == ["{}"]
        assert scope_callback.errors == []
        assert SCOPE_TOKEN not in scoped_message.content

    asyncio.run(_scenario())


def test_bounded_serialization_fails_closed_on_cyclic_and_nested_structures() -> None:
    """Cyclic and excessively nested inputs/outputs fail closed without recursion."""
    cyclic_args: dict[str, Any] = {}
    cyclic_args["self"] = cyclic_args
    deep_args: Any = "leaf"
    for _ in range(100):
        deep_args = {"x": deep_args}

    for bad_args in (cyclic_args, deep_args):
        content, result = execute_tool(
            tool_name=TOOL_NAME,
            raw_args=bad_args,
            args_schema=EchoArgs,
            invoke=echo_invoke,
        )
        assert result.status is ToolStatus.ERROR
        assert result.error.code is ToolErrorCode.INVALID_ARGUMENTS
        assert json.loads(content)["error"]["message"] == (
            TOOL_ERROR_MESSAGES[ToolErrorCode.INVALID_ARGUMENTS]
        )

    class _CyclicPayload(ToolPayload):
        def as_llm_dict(self) -> dict[str, Any]:
            cyclic: dict[str, Any] = {}
            cyclic["self"] = cyclic
            return cyclic

    content, result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args={"query": "ok"},
        args_schema=EchoArgs,
        invoke=lambda args: _CyclicPayload(),
    )
    assert result.status is ToolStatus.ERROR
    assert result.error.code is ToolErrorCode.INTERNAL_ERROR
    assert json.loads(content)["error"]["message"] == (
        TOOL_ERROR_MESSAGES[ToolErrorCode.INTERNAL_ERROR]
    )


def test_bounded_serialization_short_circuits_very_large_strings_and_content() -> None:
    """Oversized strings and lazy payloads fail closed without full serialization."""
    huge = "x" * 5_000_000
    limits = ToolLimits(max_args_chars=100, max_content_chars=32_000)
    args_content, args_result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args={"query": huge},
        args_schema=EchoArgs,
        invoke=echo_invoke,
        limits=limits,
    )
    assert args_result.error.code is ToolErrorCode.LIMIT_EXCEEDED
    assert len(args_content) <= limits.max_content_chars
    assert huge not in args_content

    class _LargeContentPayload(ToolPayload):
        def as_llm_dict(self) -> dict[str, Any]:
            return {"data": huge}

    large_content, large_result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args={"query": "ok"},
        args_schema=EchoArgs,
        invoke=lambda args: _LargeContentPayload(),
        limits=limits,
    )
    assert large_result.error.code is ToolErrorCode.LIMIT_EXCEEDED
    assert len(large_content) <= limits.max_content_chars
    assert huge not in large_content

    class _LazyExplodingMapping(Mapping[str, Any]):
        def __iter__(self) -> Iterator[str]:
            yield "data"
            raise AssertionError("content limit read beyond the first item")

        def __len__(self) -> int:
            return 1_000_000

        def __getitem__(self, key: str) -> Any:
            return huge

    class _LazyPayload(ToolPayload):
        def as_llm_dict(self) -> dict[str, Any]:
            return _LazyExplodingMapping()

    lazy_content, lazy_result = execute_tool(
        tool_name=TOOL_NAME,
        raw_args={"query": "ok"},
        args_schema=EchoArgs,
        invoke=lambda args: _LazyPayload(),
        limits=limits,
    )
    assert lazy_result.error.code is ToolErrorCode.LIMIT_EXCEEDED
    assert len(lazy_content) <= limits.max_content_chars
    assert huge not in lazy_content
