"""Pydantic contracts for the common LangChain-compatible tool boundary.

These models define one sanitized response envelope shared by every Phase 8
tool. Success payloads must implement ``as_llm_dict()`` explicitly so that
internal candidate scopes, namespace tokens, and untrusted source text are
never serialized by a generic ``model_dump()`` call. Error details are limited
to fixed safe messages keyed by a stable, tool-independent code.
"""

from __future__ import annotations

import json
import re
from abc import abstractmethod
from collections.abc import Mapping
from enum import Enum
from types import MappingProxyType
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, PrivateAttr, field_validator, model_validator

TOOL_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
MAX_ERROR_MESSAGE_CHARS = 200

__all__ = [
    "MAX_ERROR_MESSAGE_CHARS",
    "TOOL_ERROR_MESSAGES",
    "TOOL_NAME_PATTERN",
    "ToolErrorCode",
    "ToolErrorInfo",
    "ToolPayload",
    "ToolResult",
    "ToolStatus",
    "require_tool_name",
    "safe_tool_name",
]


class ToolStatus(str, Enum):
    """Outcome status of one tool invocation."""

    SUCCESS = "success"
    ERROR = "error"


class ToolErrorCode(str, Enum):
    """Stable, tool-independent failure categories exposed to the model."""

    INVALID_ARGUMENTS = "invalid_arguments"
    LIMIT_EXCEEDED = "limit_exceeded"
    NOT_CONFIGURED = "not_configured"
    DEPENDENCY_FAILED = "dependency_failed"
    INTERNAL_ERROR = "internal_error"


TOOL_ERROR_MESSAGES: Mapping[ToolErrorCode, str] = MappingProxyType(
    {
        ToolErrorCode.INVALID_ARGUMENTS: "The tool arguments are invalid.",
        ToolErrorCode.LIMIT_EXCEEDED: "The tool input or output exceeds the configured limit.",
        ToolErrorCode.NOT_CONFIGURED: "The tool is not configured.",
        ToolErrorCode.DEPENDENCY_FAILED: "A tool dependency failed.",
        ToolErrorCode.INTERNAL_ERROR: "The tool execution failed.",
    }
)


def safe_tool_name(value: Any) -> str:
    """Return ``value`` when it is a valid tool name, otherwise a fixed fallback.

    Used while constructing error descriptions so a malformed tool name can
    never inject arbitrary text into an LLM-visible error envelope.
    """
    if isinstance(value, str) and TOOL_NAME_PATTERN.fullmatch(value):
        return value
    return "tool"


def require_tool_name(value: Any) -> str:
    """Return ``value`` after validating it as a safe static tool name."""
    if not isinstance(value, str) or not TOOL_NAME_PATTERN.fullmatch(value):
        raise ValueError("tool_name must match ^[a-z][a-z0-9_]{0,63}$")
    return value


class ToolErrorInfo(BaseModel):
    """Sanitized error description safe for LLM-facing tool observations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: ToolErrorCode
    message: str
    tool_name: str
    retryable: bool = False

    @classmethod
    def from_code(
        cls,
        code: ToolErrorCode,
        *,
        tool_name: Any,
        retryable: bool = False,
    ) -> Self:
        """Build an error description using the fixed safe message for ``code``."""
        return cls(
            code=code,
            message=TOOL_ERROR_MESSAGES[code],
            tool_name=safe_tool_name(tool_name),
            retryable=retryable,
        )

    @field_validator("tool_name")
    @classmethod
    def _validate_tool_name(cls, value: str) -> str:
        return require_tool_name(value)

    @model_validator(mode="after")
    def _validate_message(self) -> Self:
        if not isinstance(self.message, str) or not self.message.strip() or "\n" in self.message:
            raise ValueError("message must be a single-line non-empty string")
        if len(self.message) > MAX_ERROR_MESSAGE_CHARS:
            raise ValueError("message exceeds the safe length limit")
        if self.message != TOOL_ERROR_MESSAGES[self.code]:
            raise ValueError("message must be the fixed safe message for its code")
        return self

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable, sanitized error description."""
        return {
            "code": self.code.value,
            "message": self.message,
            "tool_name": self.tool_name,
            "retryable": self.retryable,
        }


class ToolPayload(BaseModel):
    """Base for tool-specific success payloads.

    Subclasses must implement ``as_llm_dict()``. ``arbitrary_types_allowed``
    permits wrapping existing frozen Phase 6/7 dataclass contracts without
    relying on Pydantic's generic ``model_dump()`` for LLM serialization.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    @abstractmethod
    def as_llm_dict(self) -> dict[str, Any]:
        """Return a sanitized, JSON-serializable mapping exposed to the model."""
        ...


class ToolResult(BaseModel):
    """Common immutable response envelope for one tool invocation.

    ``_cause`` is a private, local-debug-only slot for the underlying exception
    chain. It is excluded from ``repr``, ``str``, ``model_dump()``, and every
    LLM-facing serialization.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    _cause: BaseException | None = PrivateAttr(default=None)

    tool_name: str
    status: ToolStatus
    data: ToolPayload | None = None
    error: ToolErrorInfo | None = None

    @field_validator("tool_name")
    @classmethod
    def _validate_tool_name(cls, value: str) -> str:
        return require_tool_name(value)

    @model_validator(mode="after")
    def _validate_status(self) -> Self:
        if self.status is ToolStatus.SUCCESS:
            if self.data is None or self.error is not None:
                raise ValueError("SUCCESS requires data and must not contain an error")
        else:
            if self.error is None or self.data is not None:
                raise ValueError("ERROR requires an error and must not contain data")
        return self

    def as_llm_dict(self) -> dict[str, Any]:
        """Return the sanitized mapping eligible for LLM observation."""
        if self.status is ToolStatus.SUCCESS:
            if self.data is None:
                raise ValueError("SUCCESS requires data")
            return {
                "tool_name": self.tool_name,
                "status": self.status.value,
                "data": self.data.as_llm_dict(),
            }
        if self.error is None:
            raise ValueError("ERROR requires an error")
        return {
            "tool_name": self.tool_name,
            "status": self.status.value,
            "error": self.error.as_dict(),
        }

    def as_llm_content(self) -> str:
        """Return deterministic, compact JSON for the LLM-visible tool message."""
        return json.dumps(
            self.as_llm_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
