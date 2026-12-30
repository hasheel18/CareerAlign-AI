"""Reusable conformance suite for LangChain-compatible Phase 8 tools.

Each check accepts a ``ToolSpec`` built from synthetic data so any future tool
can be bound to the same security and envelope contract without duplicating
assertions. Checks depend only on the common tool contract and LangChain's
``StructuredTool`` behavior: no real candidate data, model weights, network
calls, or persisted artifacts are involved.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.callbacks import AsyncCallbackHandler, BaseCallbackHandler
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from backend.schemas.tools import (
    TOOL_ERROR_MESSAGES,
    TOOL_NAME_PATTERN,
    ToolErrorCode,
    ToolPayload,
    ToolResult,
    ToolStatus,
)
from backend.tools.config import ToolLimits
from backend.tools.execution import tool_result_from_message

from .conftest import EchoPayload, ToolSpec, large_echo_invoke

_SCOPE_TOKEN_PATTERN = re.compile(r"scope-[0-9a-f]{32}")
_FORBIDDEN_DETAILS = ("candidate_scope", "candidate_id", "CorpusNamespace", "_cause", "__cause__")


class RecordingCallback(BaseCallbackHandler):
    """Capture callback inputs, input strings, and raw errors emitted by LangChain."""

    def __init__(self) -> None:
        self.start_inputs: list[Any] = []
        self.start_input_strs: list[str] = []
        self.errors: list[BaseException] = []

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.start_inputs.append(inputs if inputs is not None else input_str)
        self.start_input_strs.append(input_str)

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        self.errors.append(error)


class AsyncRecordingCallback(AsyncCallbackHandler):
    """Capture async callback inputs, input strings, and raw errors."""

    def __init__(self) -> None:
        self.start_inputs: list[Any] = []
        self.start_input_strs: list[str] = []
        self.errors: list[BaseException] = []

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.start_inputs.append(inputs if inputs is not None else input_str)
        self.start_input_strs.append(input_str)

    async def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        self.errors.append(error)


def _assert_no_leak(text: str, spec: ToolSpec) -> None:
    for marker in (spec.sensitive_marker, spec.scope_token, spec.internal_marker):
        assert marker not in text
    assert _SCOPE_TOKEN_PATTERN.search(text) is None
    for detail in _FORBIDDEN_DETAILS:
        assert detail not in text


def _assert_callbacks_are_redacted(callback: RecordingCallback) -> None:
    assert callback.errors == []
    assert callback.start_inputs == [{}]
    assert callback.start_input_strs == ["{}"]


def invoke_tool_call(
    tool: BaseTool,
    args: dict[str, Any],
    callback: RecordingCallback | None = None,
) -> ToolMessage:
    """Invoke a tool through the LangChain `ToolCall` boundary.

    Supplying ``tool_call_id`` makes LangChain emit a ``ToolMessage`` carrying
    both the LLM-visible ``content`` and the local ``artifact``, matching the
    agent execution path.
    """
    callbacks = [] if callback is None else [callback]
    message = tool.invoke(
        {
            "name": tool.name,
            "args": args,
            "id": "call-1",
            "type": "tool_call",
        },
        config={"callbacks": callbacks},
    )
    assert isinstance(message, ToolMessage)
    return message


async def invoke_async_tool_call(
    tool: BaseTool,
    args: dict[str, Any],
    callback: AsyncRecordingCallback | None = None,
) -> ToolMessage:
    """Invoke a tool asynchronously through the LangChain `ToolCall` boundary."""
    callbacks = [] if callback is None else [callback]
    message = await tool.ainvoke(
        {
            "name": tool.name,
            "args": args,
            "id": "call-1",
            "type": "tool_call",
        },
        config={"callbacks": callbacks},
    )
    assert isinstance(message, ToolMessage)
    return message


def tool_schema_and_name(spec: ToolSpec) -> None:
    """Tool name, LLM-visible schema, and LangChain handlers obey the contract."""
    tool = spec.tool
    assert isinstance(tool.name, str) and TOOL_NAME_PATTERN.fullmatch(tool.name)
    assert tool.response_format == "content_and_artifact"
    assert isinstance(tool.handle_validation_error, str)
    assert isinstance(tool.handle_tool_error, str)

    schema = tool.args_schema
    assert isinstance(schema, type) and issubclass(schema, BaseModel)
    assert schema.model_config.get("frozen") is True
    assert schema.model_config.get("extra") == "forbid"

    # Inspect what the model actually receives, not only the full input schema.
    llm_schema = json.dumps(tool.args, ensure_ascii=False)
    tool_call_schema = json.dumps(tool.tool_call_schema.model_json_schema(), ensure_ascii=False)
    for forbidden in (spec.scope_token, "candidate_scope", "candidate_id", "CorpusNamespace"):
        assert forbidden not in llm_schema
        assert forbidden not in tool_call_schema
    _assert_no_leak(tool.handle_validation_error, spec)
    _assert_no_leak(tool.handle_tool_error, spec)


def success_envelope_and_redaction(spec: ToolSpec) -> None:
    """LLM content is redacted, callbacks are clean, and artifact keeps local data."""
    callback = RecordingCallback()
    message = invoke_tool_call(spec.tool, spec.sensitive_args, callback)
    assert isinstance(message, ToolMessage)
    assert message.status == "success"
    content = json.loads(message.content)
    assert set(content) == {"tool_name", "status", "data"}
    assert content["tool_name"] == spec.tool.name
    assert content["status"] == ToolStatus.SUCCESS.value
    _assert_no_leak(message.content, spec)
    _assert_callbacks_are_redacted(callback)

    artifact = message.artifact
    assert isinstance(artifact, ToolResult)
    assert artifact.status is ToolStatus.SUCCESS
    assert isinstance(artifact.data, ToolPayload)
    assert artifact.error is None
    assert spec.sensitive_marker in str(artifact.data)
    assert spec.internal_marker in str(artifact.data)
    assert tool_result_from_message(message) is artifact


def llm_payload_excludes_internal_details(spec: ToolSpec) -> None:
    """Sensitive content produced inside a tool is excluded from LLM serialization."""

    def _internal_invoke(args: Any) -> EchoPayload:
        return EchoPayload(text=f"{spec.internal_marker} {spec.scope_token}")

    callback = RecordingCallback()
    tool = spec.build_tool(_internal_invoke, spec.limits)
    message = invoke_tool_call(tool, {"query": "legitimate query"}, callback)
    assert message.status == "success"
    _assert_no_leak(message.content, spec)
    _assert_callbacks_are_redacted(callback)
    assert spec.internal_marker in str(message.artifact.data)


def invalid_arguments_are_sanitized(spec: ToolSpec) -> None:
    """Pre-executor validation failures never expose raw errors or arguments."""
    callback = RecordingCallback()
    message = invoke_tool_call(spec.tool, spec.invalid_args, callback)
    assert isinstance(message, ToolMessage)
    assert message.status == "error"
    content = json.loads(message.content)
    assert content["status"] == ToolStatus.ERROR.value
    assert content["error"]["code"] == ToolErrorCode.INVALID_ARGUMENTS.value
    assert content["error"]["message"] == TOOL_ERROR_MESSAGES[ToolErrorCode.INVALID_ARGUMENTS]
    assert "document_id" not in content["error"]
    _assert_no_leak(message.content, spec)
    _assert_callbacks_are_redacted(callback)

    outcome = tool_result_from_message(message)
    assert outcome.status is ToolStatus.ERROR
    assert outcome.error is not None
    assert outcome.error.code is ToolErrorCode.INVALID_ARGUMENTS
    assert outcome.error.message == TOOL_ERROR_MESSAGES[ToolErrorCode.INVALID_ARGUMENTS]
    assert outcome.tool_name == spec.tool.name


def execution_failure_is_sanitized(spec: ToolSpec) -> None:
    """Execution failures return a fixed envelope and retain local cause."""
    callback = RecordingCallback()
    tool = spec.build_tool(spec.failure_invoke, spec.limits)
    message = invoke_tool_call(tool, spec.sensitive_args, callback)
    assert isinstance(message, ToolMessage)
    # Executor-handled failures return normally at the LangChain level; the
    # semantic failure is carried by the common ToolResult envelope.
    assert message.status == "success"
    content = json.loads(message.content)
    assert content["status"] == ToolStatus.ERROR.value
    assert content["error"]["code"] == spec.expected_failure_code.value
    assert content["error"]["message"] == TOOL_ERROR_MESSAGES[spec.expected_failure_code]
    assert "document_id" not in content["error"]
    _assert_no_leak(message.content, spec)
    _assert_callbacks_are_redacted(callback)

    artifact = message.artifact
    assert isinstance(artifact, ToolResult)
    outcome = tool_result_from_message(message)
    assert outcome is artifact
    assert outcome.status is ToolStatus.ERROR
    assert outcome.error is not None
    assert outcome.error.code is spec.expected_failure_code
    assert outcome._cause is not None
    root_cause = outcome._cause
    while root_cause.__cause__ is not None:
        root_cause = root_cause.__cause__
    assert spec.sensitive_marker in str(root_cause)
    assert spec.sensitive_marker not in repr(outcome)
    assert spec.sensitive_marker not in outcome.as_llm_content()


def argument_limit_enforced(spec: ToolSpec) -> None:
    """Oversized arguments fail closed instead of being truncated."""
    callback = RecordingCallback()
    oversized = {"query": "x" * (spec.limits.max_args_chars + 1)}
    message = invoke_tool_call(spec.tool, oversized, callback)
    assert isinstance(message, ToolMessage)
    content = json.loads(message.content)
    assert content["error"]["code"] == ToolErrorCode.LIMIT_EXCEEDED.value
    assert content["error"]["message"] == TOOL_ERROR_MESSAGES[ToolErrorCode.LIMIT_EXCEEDED]
    assert len(message.content) <= spec.limits.max_content_chars
    _assert_callbacks_are_redacted(callback)
    assert tool_result_from_message(message).error.code is ToolErrorCode.LIMIT_EXCEEDED


def content_limit_enforced(spec: ToolSpec) -> None:
    """Oversized LLM-facing content fails closed instead of being truncated."""
    callback = RecordingCallback()
    tight_limits = ToolLimits(
        max_args_chars=spec.limits.max_args_chars,
        max_content_chars=256,
    )
    tool = spec.build_tool(large_echo_invoke, tight_limits)
    message = invoke_tool_call(tool, spec.sensitive_args, callback)
    assert isinstance(message, ToolMessage)
    content = json.loads(message.content)
    assert content["error"]["code"] == ToolErrorCode.LIMIT_EXCEEDED.value
    assert content["error"]["message"] == TOOL_ERROR_MESSAGES[ToolErrorCode.LIMIT_EXCEEDED]
    assert len(message.content) <= tight_limits.max_content_chars
    _assert_callbacks_are_redacted(callback)
    assert tool_result_from_message(message).error.code is ToolErrorCode.LIMIT_EXCEEDED


CONFORMANCE_CHECKS = (
    ("tool_schema_and_name", tool_schema_and_name),
    ("success_envelope_and_redaction", success_envelope_and_redaction),
    ("llm_payload_excludes_internal_details", llm_payload_excludes_internal_details),
    ("invalid_arguments_are_sanitized", invalid_arguments_are_sanitized),
    ("execution_failure_is_sanitized", execution_failure_is_sanitized),
    ("argument_limit_enforced", argument_limit_enforced),
    ("content_limit_enforced", content_limit_enforced),
)


def assert_tool_conformance(spec: ToolSpec) -> None:
    """Run every conformance check against one tool specification."""
    for _, check in CONFORMANCE_CHECKS:
        check(spec)
