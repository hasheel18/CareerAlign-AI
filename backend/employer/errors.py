"""Sanitized error taxonomy for employer website collection.

Messages are fixed and safe: URLs, resolved IP addresses, credentials, response
bodies, and transport diagnostics are never included. The underlying exception
is retained locally as ``_local_cause`` for debugging, but never chained through
public exception attributes or serialized representations.
"""

from __future__ import annotations

from enum import Enum
from types import MappingProxyType
from typing import Any, NoReturn

__all__ = [
    "EmployerCollectionError",
    "EmployerCollectionErrorCode",
    "collection_error",
    "raise_collection_error",
]


class EmployerCollectionErrorCode(str, Enum):
    """Coarse, stable failure categories for public-page collection."""

    INVALID_URL = "invalid_url"
    ALLOWLIST_DENIED = "allowlist_denied"
    BLOCKED_ADDRESS = "blocked_address"
    REDIRECT_LIMIT = "redirect_limit"
    TIMEOUT = "timeout"
    RESPONSE_TOO_LARGE = "response_too_large"
    UNSUPPORTED_CONTENT_TYPE = "unsupported_content_type"
    HTTP_STATUS = "http_status"
    TLS_FAILED = "tls_failed"
    PINNING_FAILED = "pinning_failed"


_EMPLOYER_COLLECTION_MESSAGES = MappingProxyType(
    {
        EmployerCollectionErrorCode.INVALID_URL: "The employer URL is invalid.",
        EmployerCollectionErrorCode.ALLOWLIST_DENIED: "The employer domain is not allowed.",
        EmployerCollectionErrorCode.BLOCKED_ADDRESS: "The resolved address is not publicly routable.",
        EmployerCollectionErrorCode.REDIRECT_LIMIT: "The employer page exceeded the redirect limit.",
        EmployerCollectionErrorCode.TIMEOUT: "The employer page request timed out.",
        EmployerCollectionErrorCode.RESPONSE_TOO_LARGE: "The employer page response exceeded the size limit.",
        EmployerCollectionErrorCode.UNSUPPORTED_CONTENT_TYPE: "The employer page content type is not supported.",
        EmployerCollectionErrorCode.HTTP_STATUS: "The employer page request returned an unsuccessful status.",
        EmployerCollectionErrorCode.TLS_FAILED: "The employer page TLS verification failed.",
        EmployerCollectionErrorCode.PINNING_FAILED: "A secure connection to the employer page could not be established.",
    }
)


class EmployerCollectionError(Exception):
    """Sanitized collection failure carrying only a typed code and fixed message."""

    def __init__(self, code: EmployerCollectionErrorCode) -> None:
        if not isinstance(code, EmployerCollectionErrorCode):
            raise ValueError("code must be an EmployerCollectionErrorCode")
        message = _EMPLOYER_COLLECTION_MESSAGES[code]
        self.code = code
        self.message = message
        # Local debug-only carrier: httpcore strips __cause__ when re-raising
        # connection errors, so diagnostics are retained off the public message.
        self._local_cause: BaseException | None = None
        super().__init__(message)

    def as_dict(self) -> dict[str, Any]:
        """Return the sanitized error description safe for logging."""
        return {"code": self.code.value, "message": self.message}

    def __repr__(self) -> str:
        """Expose only the typed code and fixed message."""
        return f"EmployerCollectionError(code={self.code.value!r}, message={self.message!r})"

    def __str__(self) -> str:
        return self.message

    def __reduce__(
        self,
    ) -> tuple[type[EmployerCollectionError], tuple[EmployerCollectionErrorCode]]:
        """Serialize only the typed code; never leak private local diagnostics."""
        return (EmployerCollectionError, (self.code,))


def collection_error(
    code: EmployerCollectionErrorCode,
    *,
    cause: BaseException | None = None,
) -> EmployerCollectionError:
    """Build a sanitized error with private diagnostics kept in ``_local_cause`` only.

    Prefer ``raise_collection_error`` so neither ``__cause__`` nor ``__context__``
    exposes raw HTTP/network exceptions.
    """
    error = EmployerCollectionError(code)
    if cause is not None:
        error._local_cause = cause
    return error


def raise_collection_error(
    code: EmployerCollectionErrorCode,
    *,
    cause: BaseException | None = None,
) -> NoReturn:
    """Raise a sanitized error with no public exception chain.

    ``from None`` suppresses implicit chaining in tracebacks, and clearing
    ``__context__`` in ``finally`` ensures neither ``__cause__`` nor
    ``__context__`` exposes raw HTTP/network diagnostics to callers.
    """
    error = collection_error(code, cause=cause)
    try:
        raise error from None
    finally:
        error.__context__ = None
