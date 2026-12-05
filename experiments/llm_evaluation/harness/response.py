"""Provider-neutral response normalization for the LLM evaluation harness."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .config import Provider


@dataclass(frozen=True)
class ToolCallRecord:
    """One tool request, valid or malformed, in provider-neutral form.

    ``error`` is ``None`` for a well-formed call and non-``None`` for a call
    that the provider or the normalizer could not fully interpret. Raw string
    arguments are preserved for malformed calls so evaluation can inspect them.
    """

    name: str | None
    args: Mapping[str, Any] | str | None
    id: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class AdapterResponse:
    """Normalized model output shared by all provider adapters."""

    provider: Provider
    model_id: str
    content: str
    tool_calls: tuple[ToolCallRecord, ...] = ()
    invalid_tool_calls: tuple[ToolCallRecord, ...] = ()
    usage: dict[str, Any] | None = None
    latency_seconds: float | None = None
    raw_content: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1


def normalize_content(content: Any) -> str:
    """Flatten string or structured message content to plain text."""
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, (list, tuple)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block.strip())
                continue

            if isinstance(block, Mapping):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text.strip())
                continue

            text = getattr(block, "text", None)
            if isinstance(text, str):
                parts.append(text.strip())

        return " ".join(part for part in parts if part).strip()

    return str(content).strip()


def _read(entry: Any, key: str) -> Any:
    """Read a field from a mapping-like or attribute-like tool-call entry."""
    if isinstance(entry, Mapping):
        return entry.get(key)
    return getattr(entry, key, None)


def _string_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _args_or_none(value: Any) -> Mapping[str, Any] | str | None:
    """Copy structured arguments; keep raw strings for malformed calls."""
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        return value
    return None


def _normalize_valid_tool_call(entry: Any) -> ToolCallRecord:
    name = _string_or_none(_read(entry, "name"))
    args = _read(entry, "args")
    call_id = _string_or_none(_read(entry, "id"))

    if name is None:
        return ToolCallRecord(
            name=None,
            args=_args_or_none(args),
            id=call_id,
            error="malformed tool call: missing or invalid name",
        )

    if args is not None and not isinstance(args, Mapping):
        return ToolCallRecord(
            name=name,
            args=_args_or_none(args),
            id=call_id,
            error="malformed tool call: arguments are not an object",
        )

    return ToolCallRecord(name=name, args=_args_or_none(args), id=call_id)


def _normalize_invalid_tool_call(entry: Any) -> ToolCallRecord:
    name = _string_or_none(_read(entry, "name"))
    args = _read(entry, "args")
    call_id = _string_or_none(_read(entry, "id"))
    error = _string_or_none(_read(entry, "error"))
    return ToolCallRecord(
        name=name,
        args=_args_or_none(args),
        id=call_id,
        error=error or "invalid tool call",
    )


def normalize_tool_calls(
    message: Any,
) -> tuple[tuple[ToolCallRecord, ...], tuple[ToolCallRecord, ...]]:
    """Return ``(valid, invalid)`` tool calls without dropping malformed data.

    Provider metadata can be absent, ``None``, or of an unexpected type; all
    three cases are handled without raising.
    """
    valid: list[ToolCallRecord] = []
    invalid: list[ToolCallRecord] = []

    raw_valid = getattr(message, "tool_calls", None)
    if isinstance(raw_valid, (list, tuple)):
        for entry in raw_valid:
            record = _normalize_valid_tool_call(entry)
            if record.error is None:
                valid.append(record)
            else:
                invalid.append(record)
    elif raw_valid is not None:
        invalid.append(
            ToolCallRecord(
                name=None,
                args=None,
                error="malformed tool_call metadata: expected a sequence",
            )
        )

    raw_invalid = getattr(message, "invalid_tool_calls", None)
    if isinstance(raw_invalid, (list, tuple)):
        for entry in raw_invalid:
            invalid.append(_normalize_invalid_tool_call(entry))
    elif raw_invalid is not None:
        invalid.append(
            ToolCallRecord(
                name=None,
                args=None,
                error="malformed invalid_tool_call metadata: expected a sequence",
            )
        )

    return tuple(valid), tuple(invalid)


def normalize_usage(usage: Any) -> dict[str, Any] | None:
    """Copy token usage when supplied as a mapping; otherwise report None."""
    if isinstance(usage, Mapping):
        return dict(usage)
    return None


def normalize_metadata(response_metadata: Any) -> dict[str, Any]:
    """Copy execution metadata such as finish reason when it is available."""
    if isinstance(response_metadata, Mapping):
        return dict(response_metadata)
    return {}


def normalize_response(
    message: Any,
    *,
    provider: Provider,
    model_id: str,
    latency_seconds: float | None = None,
    attempts: int = 1,
) -> AdapterResponse:
    """Build one neutral response record from a provider chat message."""
    content = getattr(message, "content", None)
    valid, invalid = normalize_tool_calls(message)
    return AdapterResponse(
        provider=provider,
        model_id=model_id,
        content=normalize_content(content),
        tool_calls=valid,
        invalid_tool_calls=invalid,
        usage=normalize_usage(getattr(message, "usage_metadata", None)),
        latency_seconds=latency_seconds,
        raw_content=content,
        metadata=normalize_metadata(getattr(message, "response_metadata", None)),
        attempts=attempts,
    )
