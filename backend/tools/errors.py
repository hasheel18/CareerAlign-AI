"""Sanitized tool error classification and centralized translation.

Phase 6 ingestion and Phase 7 retrieval already expose fixed safe messages,
typed codes, and ``__cause__`` exception chaining. Tools translate those
errors into one coarse tool-level taxonomy instead of introducing a parallel
exception hierarchy. Only ``ToolErrorInfo`` is ever serialized; the underlying
exception remains available locally for debugging.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from backend.employer.errors import EmployerCollectionError, EmployerCollectionErrorCode
from backend.ingestion.errors import ErrorCode as IngestionErrorCode
from backend.ingestion.errors import IngestionError
from backend.rag.errors import RetrievalError, RetrievalErrorCode
from backend.schemas.tools import ToolErrorCode, ToolErrorInfo, safe_tool_name

__all__ = ["ToolError", "translate_tool_error"]


def _reconstruct_tool_error(
    code: ToolErrorCode, tool_name: str, retryable: bool
) -> ToolError:
    """Rebuild a sanitized ``ToolError`` during pickle/deepcopy round trips."""
    return ToolError(code, tool_name=tool_name, retryable=retryable)


class ToolError(Exception):
    """Base tool exception carrying only sanitized details.

    ``__reduce__`` reconstructs from the typed code and sanitized info only, so
    ``copy.deepcopy`` and pickle round trips work without serializing the
    private ``__cause__`` exception chain.
    """

    def __init__(
        self,
        code: ToolErrorCode,
        *,
        tool_name: str,
        retryable: bool = False,
    ) -> None:
        self.info = ToolErrorInfo.from_code(
            code, tool_name=safe_tool_name(tool_name), retryable=retryable
        )
        super().__init__(self.info.message)

    @property
    def code(self) -> ToolErrorCode:
        """Return the typed tool failure code."""
        return self.info.code

    @property
    def retryable(self) -> bool:
        """Return whether the caller may safely retry the tool call."""
        return self.info.retryable

    def __reduce__(self) -> tuple[Any, ...]:
        return (_reconstruct_tool_error, (self.code, self.info.tool_name, self.retryable))

    def __reduce_ex__(self, protocol: int) -> tuple[Any, ...]:
        return self.__reduce__()


_INGESTION_CODE_MAP: dict[IngestionErrorCode, ToolErrorCode] = {
    IngestionErrorCode.INVALID_INPUT: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.FORMAT_MISMATCH: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.UNSUPPORTED_FORMAT: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.UNSUPPORTED_DOCUMENT_FEATURE: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.ENCRYPTED_DOCUMENT: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.EMPTY_DOCUMENT: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.CORRUPT_DOCUMENT: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.UNSAFE_ARCHIVE: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.FILE_TOO_LARGE: ToolErrorCode.LIMIT_EXCEEDED,
    IngestionErrorCode.PAGE_LIMIT_EXCEEDED: ToolErrorCode.LIMIT_EXCEEDED,
    IngestionErrorCode.TEXT_LIMIT_EXCEEDED: ToolErrorCode.LIMIT_EXCEEDED,
    IngestionErrorCode.EMBEDDING_NOT_CONFIGURED: ToolErrorCode.NOT_CONFIGURED,
    IngestionErrorCode.INDEXING_NOT_CONFIGURED: ToolErrorCode.NOT_CONFIGURED,
    IngestionErrorCode.PARSER_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
    IngestionErrorCode.CHUNKING_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
    IngestionErrorCode.EMBEDDING_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
    IngestionErrorCode.INDEXING_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
}

_RETRIEVAL_CODE_MAP: dict[RetrievalErrorCode, ToolErrorCode] = {
    RetrievalErrorCode.INVALID_QUERY: ToolErrorCode.INVALID_ARGUMENTS,
    RetrievalErrorCode.INVALID_FILTER: ToolErrorCode.INVALID_ARGUMENTS,
    RetrievalErrorCode.INVALID_SCOPE: ToolErrorCode.DEPENDENCY_FAILED,
    RetrievalErrorCode.EMBEDDING_NOT_CONFIGURED: ToolErrorCode.NOT_CONFIGURED,
    RetrievalErrorCode.STORE_NOT_CONFIGURED: ToolErrorCode.NOT_CONFIGURED,
    RetrievalErrorCode.EMBEDDING_INCOMPATIBLE: ToolErrorCode.DEPENDENCY_FAILED,
    RetrievalErrorCode.EMBEDDING_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
    RetrievalErrorCode.RETRIEVAL_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
    RetrievalErrorCode.EVIDENCE_INTEGRITY_ERROR: ToolErrorCode.DEPENDENCY_FAILED,
}

_EMPLOYER_CODE_MAP: dict[EmployerCollectionErrorCode, ToolErrorCode] = {
    EmployerCollectionErrorCode.INVALID_URL: ToolErrorCode.INVALID_ARGUMENTS,
    EmployerCollectionErrorCode.ALLOWLIST_DENIED: ToolErrorCode.INVALID_ARGUMENTS,
    EmployerCollectionErrorCode.BLOCKED_ADDRESS: ToolErrorCode.DEPENDENCY_FAILED,
    EmployerCollectionErrorCode.REDIRECT_LIMIT: ToolErrorCode.DEPENDENCY_FAILED,
    EmployerCollectionErrorCode.TIMEOUT: ToolErrorCode.DEPENDENCY_FAILED,
    EmployerCollectionErrorCode.RESPONSE_TOO_LARGE: ToolErrorCode.LIMIT_EXCEEDED,
    EmployerCollectionErrorCode.UNSUPPORTED_CONTENT_TYPE: ToolErrorCode.DEPENDENCY_FAILED,
    EmployerCollectionErrorCode.HTTP_STATUS: ToolErrorCode.DEPENDENCY_FAILED,
    EmployerCollectionErrorCode.TLS_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
    EmployerCollectionErrorCode.PINNING_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
}

# Fail fast if a future Phase 6/7/4A code is added without an explicit tool mapping.
if (
    set(_INGESTION_CODE_MAP) != set(IngestionErrorCode)
    or set(_RETRIEVAL_CODE_MAP) != set(RetrievalErrorCode)
    or set(_EMPLOYER_CODE_MAP) != set(EmployerCollectionErrorCode)
):
    raise RuntimeError(
        "tool error translation maps must cover every ingestion, retrieval, and employer code"
    )


def translate_tool_error(error: Exception, *, tool_name: str) -> ToolError:
    """Return a sanitized ``ToolError`` for ``error``.

    Callers raise the returned error ``from error`` so the original exception
    stays available for local debugging without entering any LLM-visible
    message. Mapping is explicit over typed codes, never over message text.
    """
    safe_name = safe_tool_name(tool_name)
    if isinstance(error, ToolError):
        return error
    if isinstance(error, IngestionError):
        code = _INGESTION_CODE_MAP[error.code]
        return ToolError(code, tool_name=safe_name)
    if isinstance(error, RetrievalError):
        code = _RETRIEVAL_CODE_MAP[error.code]
        return ToolError(code, tool_name=safe_name)
    if isinstance(error, EmployerCollectionError):
        code = _EMPLOYER_CODE_MAP[error.code]
        return ToolError(code, tool_name=safe_name)
    if isinstance(error, ValidationError):
        return ToolError(ToolErrorCode.INVALID_ARGUMENTS, tool_name=safe_name)
    if isinstance(error, TimeoutError):
        return ToolError(ToolErrorCode.DEPENDENCY_FAILED, tool_name=safe_name)
    return ToolError(ToolErrorCode.INTERNAL_ERROR, tool_name=safe_name)
