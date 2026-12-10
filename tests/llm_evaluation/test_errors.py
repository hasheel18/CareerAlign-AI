"""Offline tests for sanitized, provider-neutral error classification."""

from __future__ import annotations

import sys
import time
from dataclasses import FrozenInstanceError
from email.utils import formatdate
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness.errors import (  # noqa: E402
    MAX_RETRY_AFTER_SECONDS,
    ErrorCategory,
    ModelInvocationError,
    extract_retry_after,
    extract_status_code,
    summarize_error,
)


class FakeHTTPError(Exception):
    """Exception carrying only the attributes classification may inspect."""

    def __init__(
        self,
        status_code: int | None = None,
        headers: dict[str, Any] | None = None,
    ) -> None:
        super().__init__("raw provider message with api_key=SECRET_VALUE")
        self.status_code = status_code
        self.headers = headers or {}


class AuthenticationError(Exception):
    pass


class RateLimitError(Exception):
    pass


class APITimeoutError(Exception):
    pass


class NotFoundError(Exception):
    pass


class ServiceUnavailable(Exception):
    pass


def test_error_categories_are_the_approved_set() -> None:
    assert {category.value for category in ErrorCategory} == {
        "authentication",
        "invalid_request",
        "rate_limit",
        "network",
        "timeout",
        "server",
        "unknown",
    }


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, ErrorCategory.AUTHENTICATION),
        (403, ErrorCategory.AUTHENTICATION),
        (429, ErrorCategory.RATE_LIMIT),
        (408, ErrorCategory.TIMEOUT),
        (504, ErrorCategory.TIMEOUT),
        (400, ErrorCategory.INVALID_REQUEST),
        (404, ErrorCategory.INVALID_REQUEST),
        (422, ErrorCategory.INVALID_REQUEST),
        (500, ErrorCategory.SERVER),
        (502, ErrorCategory.SERVER),
        (503, ErrorCategory.SERVER),
        (418, ErrorCategory.UNKNOWN),
    ],
)
def test_status_codes_map_to_categories(
    status: int, expected: ErrorCategory
) -> None:
    assert summarize_error(FakeHTTPError(status)).category is expected


@pytest.mark.parametrize(
    ("exception", "expected"),
    [
        (AuthenticationError("x"), ErrorCategory.AUTHENTICATION),
        (RateLimitError("x"), ErrorCategory.RATE_LIMIT),
        (APITimeoutError("x"), ErrorCategory.TIMEOUT),
        (NotFoundError("x"), ErrorCategory.INVALID_REQUEST),
        (ServiceUnavailable("x"), ErrorCategory.SERVER),
        (ConnectionError("lost"), ErrorCategory.NETWORK),
        (ValueError("other"), ErrorCategory.UNKNOWN),
    ],
)
def test_exception_names_map_to_categories(
    exception: Exception, expected: ErrorCategory
) -> None:
    assert summarize_error(exception).category is expected


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, False),
        (400, False),
        (429, True),
        (ConnectionError(), True),
        (408, True),
        (503, True),
        (418, False),
    ],
)
def test_retryability_flags_match_policy(status: Any, expected: bool) -> None:
    exc = status if isinstance(status, Exception) else FakeHTTPError(status)
    assert summarize_error(exc).retryable is expected


def test_sanitized_record_never_contains_raw_provider_text() -> None:
    info = summarize_error(FakeHTTPError(401))

    assert info.category is ErrorCategory.AUTHENTICATION
    assert info.status_code == 401
    assert info.exception_type == "FakeHTTPError"
    assert info.message == "Authentication failed."
    assert "SECRET_VALUE" not in str(info)
    assert "raw provider message" not in str(info)


def test_error_info_is_immutable() -> None:
    info = summarize_error(FakeHTTPError(429))
    with pytest.raises(FrozenInstanceError):
        info.category = ErrorCategory.UNKNOWN  # type: ignore[misc]


def test_extract_status_code_variants() -> None:
    assert extract_status_code(FakeHTTPError(503)) == 503

    string_code = RuntimeError("unused")
    string_code.code = "429"  # type: ignore[attr-defined]
    assert extract_status_code(string_code) == 429

    missing = RuntimeError("unused")
    assert extract_status_code(missing) is None

    non_numeric = RuntimeError("unused")
    non_numeric.code = "not-a-code"  # type: ignore[attr-defined]
    assert extract_status_code(non_numeric) is None


@pytest.mark.parametrize(
    "value",
    ["2", 2, 2.5],
)
def test_extract_retry_after_numeric_forms(value: Any) -> None:
    assert extract_retry_after(FakeHTTPError(429, {"Retry-After": value})) == float(
        value
    )
    assert (
        extract_retry_after(FakeHTTPError(429, {"retry-after": value})) == float(value)
    )


def test_extract_retry_after_reads_response_headers() -> None:
    exc = FakeHTTPError(429)
    exc.response = SimpleNamespace(headers={"Retry-After": "3"})  # type: ignore[attr-defined]
    assert extract_retry_after(exc) == 3.0


def test_extract_retry_after_http_date_and_bounds() -> None:
    future = formatdate(time.time() + 30, usegmt=True)
    delay = extract_retry_after(FakeHTTPError(429, {"Retry-After": future}))
    assert delay is not None
    assert 20 <= delay <= MAX_RETRY_AFTER_SECONDS

    past = formatdate(time.time() - 120, usegmt=True)
    assert extract_retry_after(FakeHTTPError(429, {"Retry-After": past})) is None

    huge = extract_retry_after(
        FakeHTTPError(429, {"Retry-After": str(MAX_RETRY_AFTER_SECONDS + 100)})
    )
    assert huge == MAX_RETRY_AFTER_SECONDS


@pytest.mark.parametrize("value", ["soon", "", "nan", -5, None])
def test_extract_retry_after_ignores_invalid_values(value: Any) -> None:
    assert extract_retry_after(FakeHTTPError(429, {"Retry-After": value})) is None
    assert extract_retry_after(FakeHTTPError(429)) is None


def test_retry_after_is_exposed_only_as_safe_metadata() -> None:
    info = summarize_error(FakeHTTPError(429, {"Retry-After": "2"}))

    assert info.metadata == {"retry_after_seconds": 2.0}
    assert "SECRET_VALUE" not in str(info)


def test_model_invocation_error_keeps_sanitized_message_and_cause() -> None:
    original = FakeHTTPError(503)
    info = summarize_error(original)
    error = ModelInvocationError(info, attempts=3)

    assert str(error) == info.message
    assert error.info is info
    assert error.attempts == 3
    assert error.status_code == 503
    assert error.__cause__ is None
    assert error.latency_seconds is None
    assert "SECRET_VALUE" not in str(error)


def test_model_invocation_error_accepts_failure_latency() -> None:
    info = summarize_error(FakeHTTPError(503))
    error = ModelInvocationError(info, attempts=3, latency_seconds=1.5)

    assert error.attempts == 3
    assert error.latency_seconds == 1.5
    assert "SECRET_VALUE" not in str(error)
