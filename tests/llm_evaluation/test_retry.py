"""Offline tests for the bounded, injectable retry helper."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness.errors import (  # noqa: E402
    ErrorCategory,
    ModelInvocationError,
)
from experiments.llm_evaluation.harness.retry import (  # noqa: E402
    RATE_LIMIT_DEFAULT_DELAY_SECONDS,
    TRANSIENT_DELAYS_SECONDS,
    RetryOutcome,
    run_with_retries,
    run_with_retries_detailed,
)


class StatusError(Exception):
    """Exception carrying only a status code and response headers."""

    def __init__(
        self,
        status_code: int | None = None,
        headers: dict[str, Any] | None = None,
    ) -> None:
        super().__init__("raw message containing api_key=SECRET_VALUE")
        self.status_code = status_code
        self.headers = headers or {}


def test_success_on_first_attempt_does_not_sleep() -> None:
    calls: list[int] = []
    sleeps: list[float] = []

    def operation() -> str:
        calls.append(1)
        return "ok"

    assert run_with_retries(operation, sleep=sleeps.append) == "ok"
    assert len(calls) == 1
    assert sleeps == []


def test_network_error_is_retried_twice_at_most() -> None:
    attempts: list[int] = []
    sleeps: list[float] = []

    def operation() -> str:
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("network")
        return "ok"

    assert run_with_retries(operation, sleep=sleeps.append) == "ok"
    assert len(attempts) == 3
    assert sleeps == list(TRANSIENT_DELAYS_SECONDS)


def test_server_error_is_retried_when_transient() -> None:
    attempts: list[int] = []
    sleeps: list[float] = []

    def operation() -> str:
        attempts.append(1)
        if len(attempts) == 1:
            raise StatusError(503)
        return "ok"

    assert run_with_retries(operation, sleep=sleeps.append) == "ok"
    assert len(attempts) == 2
    assert sleeps == [TRANSIENT_DELAYS_SECONDS[0]]


def test_exhausted_retries_preserve_original_error_and_attempt_count() -> None:
    original = StatusError(504)
    sleeps: list[float] = []

    def operation() -> str:
        raise original

    with pytest.raises(ModelInvocationError) as exc_info:
        run_with_retries(operation, sleep=sleeps.append)

    error = exc_info.value
    assert error.attempts == 3
    assert error.info.category is ErrorCategory.TIMEOUT
    assert error.__cause__ is original
    assert sleeps == [TRANSIENT_DELAYS_SECONDS[0], TRANSIENT_DELAYS_SECONDS[1]]
    assert "SECRET_VALUE" not in str(error)


@pytest.mark.parametrize(
    ("exception", "category"),
    [
        (StatusError(401), ErrorCategory.AUTHENTICATION),
        (StatusError(400), ErrorCategory.INVALID_REQUEST),
        (ValueError("unexpected"), ErrorCategory.UNKNOWN),
    ],
)
def test_non_retryable_errors_are_not_retried(
    exception: Exception, category: ErrorCategory
) -> None:
    attempts: list[int] = []
    sleeps: list[float] = []

    def operation() -> str:
        attempts.append(1)
        raise exception

    with pytest.raises(ModelInvocationError) as exc_info:
        run_with_retries(operation, sleep=sleeps.append)

    assert exc_info.value.info.category is category
    assert exc_info.value.attempts == 1
    assert len(attempts) == 1
    assert sleeps == []


def test_rate_limit_respects_retry_after_header() -> None:
    sleeps: list[float] = []
    attempts: list[int] = []

    def operation() -> str:
        attempts.append(1)
        raise StatusError(429, {"Retry-After": "2"})

    with pytest.raises(ModelInvocationError) as exc_info:
        run_with_retries(operation, sleep=sleeps.append)

    assert exc_info.value.info.category is ErrorCategory.RATE_LIMIT
    assert exc_info.value.attempts == 2
    assert sleeps == [2.0]


@pytest.mark.parametrize("headers", [{}, {"Retry-After": "soon"}, {"Retry-After": "-1"}])
def test_rate_limit_without_valid_hint_waits_conservatively(
    headers: dict[str, Any],
) -> None:
    sleeps: list[float] = []
    attempts: list[int] = []

    def operation() -> str:
        attempts.append(1)
        raise StatusError(429, headers)

    with pytest.raises(ModelInvocationError):
        run_with_retries(operation, sleep=sleeps.append)

    assert len(attempts) == 2
    assert sleeps == [RATE_LIMIT_DEFAULT_DELAY_SECONDS]


def test_rate_limit_uses_smaller_budget_than_network_errors() -> None:
    sleeps: list[float] = []

    def operation() -> str:
        raise StatusError(429, {"Retry-After": "0"})

    with pytest.raises(ModelInvocationError) as exc_info:
        run_with_retries(operation, sleep=sleeps.append)

    assert exc_info.value.attempts == 2
    assert sleeps == [0.0]


def test_zero_max_retries_disables_all_retries() -> None:
    attempts: list[int] = []
    sleeps: list[float] = []

    def operation() -> str:
        attempts.append(1)
        raise ConnectionError("network")

    with pytest.raises(ModelInvocationError):
        run_with_retries(operation, sleep=sleeps.append, max_retries=0)

    assert len(attempts) == 1
    assert sleeps == []


def test_detailed_success_on_first_attempt_reports_one_attempt() -> None:
    sleeps: list[float] = []

    outcome = run_with_retries_detailed(lambda: "ok", sleep=sleeps.append)

    assert isinstance(outcome, RetryOutcome)
    assert outcome.value == "ok"
    assert outcome.attempts == 1
    assert sleeps == []


def test_detailed_success_after_transient_retries_reports_attempts() -> None:
    attempts: list[int] = []
    sleeps: list[float] = []

    def operation() -> str:
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("network")
        return "ok"

    outcome = run_with_retries_detailed(operation, sleep=sleeps.append)

    assert outcome.value == "ok"
    assert outcome.attempts == 3
    assert sleeps == list(TRANSIENT_DELAYS_SECONDS)


def test_detailed_success_after_rate_limit_retry_reports_attempts() -> None:
    attempts: list[int] = []
    sleeps: list[float] = []

    def operation() -> str:
        attempts.append(1)
        if len(attempts) == 1:
            raise StatusError(429, {"Retry-After": "2"})
        return "ok"

    outcome = run_with_retries_detailed(operation, sleep=sleeps.append)

    assert outcome.value == "ok"
    assert outcome.attempts == 2
    assert sleeps == [2.0]


def test_detailed_exhausted_retries_report_failure_attempts() -> None:
    sleeps: list[float] = []

    def operation() -> str:
        raise StatusError(504)

    with pytest.raises(ModelInvocationError) as exc_info:
        run_with_retries_detailed(operation, sleep=sleeps.append)

    assert exc_info.value.attempts == 3
    assert exc_info.value.info.category is ErrorCategory.TIMEOUT
    assert sleeps == list(TRANSIENT_DELAYS_SECONDS)


def test_detailed_non_retryable_failure_reports_one_attempt() -> None:
    sleeps: list[float] = []

    def operation() -> str:
        raise StatusError(401)

    with pytest.raises(ModelInvocationError) as exc_info:
        run_with_retries_detailed(operation, sleep=sleeps.append)

    assert exc_info.value.attempts == 1
    assert exc_info.value.info.category is ErrorCategory.AUTHENTICATION
    assert sleeps == []
