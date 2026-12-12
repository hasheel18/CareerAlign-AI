"""Provider-neutral error classification with sanitized error records."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from enum import Enum
from typing import Any

MAX_RETRY_AFTER_SECONDS = 60.0


class ErrorCategory(str, Enum):
    """Coarse, provider-independent failure categories."""

    AUTHENTICATION = "authentication"
    INVALID_REQUEST = "invalid_request"
    RATE_LIMIT = "rate_limit"
    NETWORK = "network"
    TIMEOUT = "timeout"
    SERVER = "server"
    UNKNOWN = "unknown"


# Fixed messages: raw provider text may contain credentials or request content.
_SAFE_MESSAGES = {
    ErrorCategory.AUTHENTICATION: "Authentication failed.",
    ErrorCategory.INVALID_REQUEST: "The request was rejected as invalid.",
    ErrorCategory.RATE_LIMIT: "The provider rate limit was reached.",
    ErrorCategory.NETWORK: "A network error occurred.",
    ErrorCategory.TIMEOUT: "The request timed out.",
    ErrorCategory.SERVER: "The provider returned a transient server error.",
    ErrorCategory.UNKNOWN: "An unexpected error occurred.",
}

_RETRYABLE = frozenset(
    {
        ErrorCategory.RATE_LIMIT,
        ErrorCategory.NETWORK,
        ErrorCategory.TIMEOUT,
        ErrorCategory.SERVER,
    }
)


@dataclass(frozen=True)
class ErrorInfo:
    """Sanitized description of a failure, safe to store or print."""

    category: ErrorCategory
    message: str
    exception_type: str
    status_code: int | None
    retryable: bool
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelInvocationError(Exception):
    """Raised when an invocation fails after its retry budget is exhausted."""

    def __init__(
        self,
        info: ErrorInfo,
        attempts: int = 1,
        latency_seconds: float | None = None,
    ) -> None:
        super().__init__(info.message)
        self.info = info
        self.attempts = attempts
        self.latency_seconds = latency_seconds

    @property
    def status_code(self) -> int | None:
        """Expose the numeric status without exposing raw provider text."""
        return self.info.status_code


def extract_status_code(exc: Exception) -> int | None:
    """Read a numeric status code from common exception attributes."""
    for attribute in ("status_code", "code", "status"):
        value = getattr(exc, attribute, None)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return None


def _header_mappings(exc: Exception) -> tuple[Mapping[str, Any], ...]:
    """Collect possible header sources without inspecting exception text."""
    response = getattr(exc, "response", None)
    candidates = (getattr(exc, "headers", None), getattr(response, "headers", None))
    return tuple(candidate for candidate in candidates if isinstance(candidate, Mapping))


def extract_retry_after(exc: Exception) -> float | None:
    """Parse a valid Retry-After header into bounded seconds.

    Both delta-seconds and HTTP-date forms are supported. Invalid, negative,
    and non-finite values are ignored; valid values are capped so one provider
    hint cannot stall an evaluation run indefinitely.
    """
    value = None
    for headers in _header_mappings(exc):
        for key, candidate in headers.items():
            if isinstance(key, str) and key.lower() == "retry-after":
                value = candidate
                break
        if value is not None:
            break
    if value is None:
        return None

    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        seconds = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            seconds = float(text)
        except ValueError:
            try:
                when = parsedate_to_datetime(text)
            except (TypeError, ValueError, IndexError, OverflowError):
                return None
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            seconds = (when - datetime.now(timezone.utc)).total_seconds()
    else:
        return None

    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, MAX_RETRY_AFTER_SECONDS)


def summarize_error(exc: Exception) -> ErrorInfo:
    """Classify an exception and return only sanitized, safe details."""
    status_code = extract_status_code(exc)
    exception_name = type(exc).__name__.lower()
    retry_after = extract_retry_after(exc)

    if status_code in (401, 403) or any(
        marker in exception_name
        for marker in ("auth", "unauthorized", "permission", "credential", "forbidden")
    ):
        category = ErrorCategory.AUTHENTICATION
    elif status_code == 429 or any(
        marker in exception_name
        for marker in ("ratelimit", "rate_limit", "quota", "too_many_requests")
    ):
        category = ErrorCategory.RATE_LIMIT
    elif status_code in (408, 504) or any(
        marker in exception_name for marker in ("timeout", "timedout", "deadline")
    ):
        category = ErrorCategory.TIMEOUT
    elif status_code in (400, 404, 422) or any(
        marker in exception_name
        for marker in ("notfound", "not_found", "invalidrequest", "badrequest", "validation")
    ):
        category = ErrorCategory.INVALID_REQUEST
    elif status_code in (500, 502, 503) or any(
        marker in exception_name
        for marker in ("servererror", "serviceunavailable", "internalerror", "badgateway")
    ):
        category = ErrorCategory.SERVER
    elif any(
        marker in exception_name
        for marker in ("connection", "network", "unreachable", "connecterror")
    ):
        category = ErrorCategory.NETWORK
    else:
        category = ErrorCategory.UNKNOWN

    metadata: dict[str, Any] = {}
    if retry_after is not None:
        metadata["retry_after_seconds"] = retry_after

    return ErrorInfo(
        category=category,
        message=_SAFE_MESSAGES[category],
        exception_type=type(exc).__name__,
        status_code=status_code,
        retryable=category in _RETRYABLE,
        metadata=metadata,
    )
