"""Common execution boundary for LangChain-compatible tools.

The executor validates LLM-supplied arguments against a tool's Pydantic
``args_schema``, applies tool-independent envelope limits, delegates to a tool
function that receives only validated arguments, and translates every failure
into the common ``ToolResult`` envelope. Server-owned dependencies (such as a
candidate scope) are bound by the caller's closure and never enter this
argument path.

``build_structured_tool`` returns a ``SanitizedStructuredTool`` that keeps raw
arguments out of LangChain callbacks/tracing and configures fixed safe
pre-executor validation and tool-error handlers. ``tool_result_from_message``
is the public contract downstream agents use to obtain a consistent semantic
``ToolResult`` regardless of how LangChain reported the tool call.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ValidationError

from backend.schemas.tools import (
    ToolErrorCode,
    ToolErrorInfo,
    ToolPayload,
    ToolResult,
    ToolStatus,
    require_tool_name,
)

from .config import DEFAULT_TOOL_LIMITS, ToolLimits
from .errors import ToolError, translate_tool_error

__all__ = [
    "SanitizedStructuredTool",
    "build_structured_tool",
    "execute_tool",
    "tool_result_from_message",
]

_MAX_JSON_DEPTH = 32


def _bounded_json_chars(
    value: Any,
    max_chars: int,
    *,
    _depth: int = 0,
    _seen: frozenset[int] = frozenset(),
) -> int | None:
    """Return compact JSON length, or ``None`` for unsafe/non-JSON values.

    Stops as soon as ``max_chars`` is exceeded so extremely large arguments or
    payloads are never serialized in full. A number greater than ``max_chars``
    signals overflow; ``None`` signals a value that cannot be serialized to
    finite JSON.
    """
    if _depth > _MAX_JSON_DEPTH:
        return None
    if isinstance(value, str):
        if len(value) > max_chars:
            return len(value) + 1
        try:
            return len(json.dumps(value, ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError):
            return None
    if value is None or isinstance(value, (bool, int, float)):
        try:
            return len(json.dumps(value, ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError):
            return None
    if isinstance(value, Mapping):
        if id(value) in _seen:
            return None
        seen = _seen | {id(value)}
        total = 2  # "{}"
        for index, (key, item) in enumerate(value.items()):
            if not isinstance(key, (str, int, float, bool)) and key is not None:
                return None
            key_size = _bounded_json_chars(
                str(key), max_chars, _depth=_depth + 1, _seen=seen
            )
            item_size = _bounded_json_chars(
                item, max(0, max_chars - total), _depth=_depth + 1, _seen=seen
            )
            if key_size is None or item_size is None:
                return None
            total += key_size + 1 + item_size  # "key":value
            if index:
                total += 1  # ","
            if total > max_chars:
                return total
        return total
    if isinstance(value, (list, tuple)):
        if id(value) in _seen:
            return None
        seen = _seen | {id(value)}
        total = 2  # "[]"
        for index, item in enumerate(value):
            item_size = _bounded_json_chars(
                item, max(0, max_chars - total), _depth=_depth + 1, _seen=seen
            )
            if item_size is None:
                return None
            total += item_size
            if index:
                total += 1
            if total > max_chars:
                return total
        return total
    return None


def _require_args_schema(value: Any) -> type[BaseModel]:
    """Return ``value`` after checking it is a Pydantic model class."""
    if not (isinstance(value, type) and issubclass(value, BaseModel)):
        raise TypeError("args_schema must be a Pydantic BaseModel subclass")
    return value


def _failure(code: ToolErrorCode, tool_name: str, *, retryable: bool = False) -> ToolResult:
    name = require_tool_name(tool_name)
    return ToolResult(
        tool_name=name,
        status=ToolStatus.ERROR,
        data=None,
        error=ToolErrorInfo.from_code(code, tool_name=name, retryable=retryable),
    )


def _execute(
    *,
    name: str,
    raw_args: Mapping[str, Any] | str,
    args_schema: type[BaseModel],
    invoke: Callable[[BaseModel], ToolPayload],
    limits: ToolLimits,
) -> tuple[str, ToolResult]:
    size = (
        len(raw_args)
        if isinstance(raw_args, str)
        else _bounded_json_chars(raw_args, limits.max_args_chars)
    )
    if size is None:
        raise ToolError(ToolErrorCode.INVALID_ARGUMENTS, tool_name=name)
    if size > limits.max_args_chars:
        raise ToolError(ToolErrorCode.LIMIT_EXCEEDED, tool_name=name)

    try:
        if isinstance(raw_args, str):
            first_field = next(iter(args_schema.model_fields))
            validated = args_schema.model_validate({first_field: raw_args})
        else:
            validated = args_schema.model_validate(dict(raw_args))
    except (ValidationError, TypeError, ValueError, StopIteration) as exc:
        raise ToolError(ToolErrorCode.INVALID_ARGUMENTS, tool_name=name) from exc

    try:
        payload = invoke(validated)
    except Exception as exc:
        raise translate_tool_error(exc, tool_name=name) from exc

    if not isinstance(payload, ToolPayload):
        raise ToolError(ToolErrorCode.INTERNAL_ERROR, tool_name=name)

    try:
        result = ToolResult(
            tool_name=name,
            status=ToolStatus.SUCCESS,
            data=payload,
            error=None,
        )
        llm_mapping = result.as_llm_dict()
    except (TypeError, ValueError) as exc:
        raise ToolError(ToolErrorCode.INTERNAL_ERROR, tool_name=name) from exc

    content_size = _bounded_json_chars(llm_mapping, limits.max_content_chars)
    if content_size is None:
        raise ToolError(ToolErrorCode.INTERNAL_ERROR, tool_name=name)
    if content_size > limits.max_content_chars:
        raise ToolError(ToolErrorCode.LIMIT_EXCEEDED, tool_name=name)
    return result.as_llm_content(), result


def execute_tool(
    *,
    tool_name: str,
    raw_args: Mapping[str, Any] | str,
    args_schema: type[BaseModel],
    invoke: Callable[[BaseModel], ToolPayload],
    limits: ToolLimits | None = None,
) -> tuple[str, ToolResult]:
    """Execute one tool call and return ``(llm_content, ToolResult)``.

    ``llm_content`` is the only string intended for the model. ``ToolResult``
    is the local artifact; on failure its private ``_cause`` slot retains the
    ``ToolError`` chain for debugging without entering any serialization.
    """
    name = require_tool_name(tool_name)
    effective_limits = DEFAULT_TOOL_LIMITS if limits is None else limits
    try:
        return _execute(
            name=name,
            raw_args=raw_args,
            args_schema=args_schema,
            invoke=invoke,
            limits=effective_limits,
        )
    except ToolError as error:
        result = _failure(error.code, name, retryable=error.retryable)
        result._cause = error
        return result.as_llm_content(), result
    except Exception as exc:
        result = _failure(ToolErrorCode.INTERNAL_ERROR, name)
        result._cause = exc
        return result.as_llm_content(), result


class SanitizedStructuredTool(StructuredTool):
    """``StructuredTool`` that keeps raw arguments out of callbacks and tracing.

    LangChain's ``BaseTool.run``/``arun`` pass ``_filter_injected_args(tool_input)``
    to ``on_tool_start`` as both ``inputs`` and ``input_str``. Overriding that
    hook with a fixed empty mapping keeps all LLM-supplied arguments out of
    callbacks and tracers while the original ``tool_input`` still reaches
    argument validation and execution. Raw string inputs are normalized to a
    single-field dict so they follow the same callback-safe path.
    """

    def _filter_injected_args(self, tool_input: dict[str, Any]) -> dict[str, Any]:
        return {}

    def _normalize_tool_input(self, tool_input: Any) -> Any:
        if (
            isinstance(tool_input, str)
            and isinstance(self.args_schema, type)
            and issubclass(self.args_schema, BaseModel)
        ):
            fields = self.args_schema.model_fields
            if fields:
                return {next(iter(fields)): tool_input}
        return tool_input

    def run(self, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
        """Run the tool without exposing raw inputs to callbacks."""
        return super().run(self._normalize_tool_input(tool_input), *args, **kwargs)

    async def arun(self, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
        """Run the tool asynchronously without exposing raw inputs to callbacks."""
        return await super().arun(self._normalize_tool_input(tool_input), *args, **kwargs)


def build_structured_tool(
    *,
    name: str,
    description: str,
    args_schema: type[BaseModel],
    invoke: Callable[[BaseModel], ToolPayload],
    limits: ToolLimits | None = None,
) -> SanitizedStructuredTool:
    """Build a ``SanitizedStructuredTool`` returning sanitized JSON plus artifact."""
    safe_name = require_tool_name(name)
    valid_schema = _require_args_schema(args_schema)
    effective_limits = DEFAULT_TOOL_LIMITS if limits is None else limits

    def _call(**raw_args: Any) -> tuple[str, ToolResult]:
        return execute_tool(
            tool_name=safe_name,
            raw_args=raw_args,
            args_schema=valid_schema,
            invoke=invoke,
            limits=effective_limits,
        )

    return SanitizedStructuredTool.from_function(
        func=_call,
        name=safe_name,
        description=description,
        args_schema=valid_schema,
        response_format="content_and_artifact",
        handle_validation_error=_failure(
            ToolErrorCode.INVALID_ARGUMENTS, safe_name
        ).as_llm_content(),
        handle_tool_error=_failure(ToolErrorCode.INTERNAL_ERROR, safe_name).as_llm_content(),
    )


def tool_result_from_message(message: Any) -> ToolResult:
    """Return the semantic ``ToolResult`` for a LangChain tool output.

    Downstream agents and workflows should call this instead of inspecting
    ``ToolMessage.status`` or ``ToolMessage.artifact`` directly. LangChain marks
    executor-handled failures with ``status="success"`` plus a ``ToolResult``
    artifact, but pre-executor validation failures with ``status="error"`` and
    no artifact. Both paths yield a consistent, typed ``ToolResult`` here;
    malformed or unrecognized observations fail closed with a fixed
    ``INTERNAL_ERROR`` envelope.
    """
    if isinstance(message, ToolResult):
        return message
    if not isinstance(message, ToolMessage):
        return _failure(ToolErrorCode.INTERNAL_ERROR, "tool")
    if isinstance(message.artifact, ToolResult):
        return message.artifact
    try:
        payload = json.loads(message.content)
        if not isinstance(payload, dict):
            raise ValueError("content must be an object")
        tool_name = require_tool_name(payload.get("tool_name"))
        status = payload.get("status")
        if status == ToolStatus.ERROR.value:
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.ERROR,
                data=None,
                error=ToolErrorInfo.model_validate(payload.get("error")),
            )
    except (TypeError, ValueError, ValidationError):
        pass
    return _failure(ToolErrorCode.INTERNAL_ERROR, "tool")
