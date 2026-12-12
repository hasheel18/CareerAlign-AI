"""Small synchronous retry helper for transient model invocation errors."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from .errors import (
    ErrorCategory,
    ErrorInfo,
    ModelInvocationError,
    summarize_error,
)

T = TypeVar("T")


@dataclass(frozen=True)
class RetryOutcome(Generic[T]):
    """Successful retry result plus the number of attempts used."""

    value: T
    attempts: int


MAX_RETRIES = 2
RATE_LIMIT_MAX_RETRIES = 1
TRANSIENT_DELAYS_SECONDS = (0.5, 1.0)
RATE_LIMIT_DEFAULT_DELAY_SECONDS = 5.0


def _retries_allowed(info: ErrorInfo, max_retries: int) -> int:
    """Rate limits use a smaller, separate budget from ordinary transients."""
    budget = max(0, max_retries)
    if info.category is ErrorCategory.RATE_LIMIT:
        return min(budget, RATE_LIMIT_MAX_RETRIES)
    return budget


def _delay_seconds(info: ErrorInfo, attempt: int) -> float:
    """Choose the wait before the next attempt."""
    if info.category is ErrorCategory.RATE_LIMIT:
        retry_after = info.metadata.get("retry_after_seconds")
        if isinstance(retry_after, (int, float)) and not isinstance(retry_after, bool):
            return float(retry_after)
        # No usable hint: wait conservatively instead of a short fixed retry.
        return RATE_LIMIT_DEFAULT_DELAY_SECONDS

    index = min(attempt - 1, len(TRANSIENT_DELAYS_SECONDS) - 1)
    return TRANSIENT_DELAYS_SECONDS[index]


def run_with_retries_detailed(
    operation: Callable[[], T],
    *,
    sleep: Callable[[float], None] = time.sleep,
    max_retries: int = MAX_RETRIES,
) -> RetryOutcome[T]:
    """Call ``operation`` with the retry policy and report the attempt count.

    ``sleep`` is injected so offline tests never wait in real time. When the
    budget is exhausted, the sanitized ``ModelInvocationError`` keeps the
    original exception as its cause.
    """
    attempts = 0
    while True:
        attempts += 1
        try:
            value = operation()
            return RetryOutcome(value=value, attempts=attempts)
        except Exception as exc:
            info = (
                exc.info
                if isinstance(exc, ModelInvocationError)
                else summarize_error(exc)
            )
            if not info.retryable or attempts > _retries_allowed(info, max_retries):
                raise ModelInvocationError(info, attempts=attempts) from exc
            sleep(_delay_seconds(info, attempts))


def run_with_retries(
    operation: Callable[[], T],
    *,
    sleep: Callable[[float], None] = time.sleep,
    max_retries: int = MAX_RETRIES,
) -> T:
    """Call ``operation`` with a bounded retry policy and return its value."""
    return run_with_retries_detailed(
        operation,
        sleep=sleep,
        max_retries=max_retries,
    ).value
