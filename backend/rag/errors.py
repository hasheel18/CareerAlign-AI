"""Sanitized, provider-independent error classification for retrieval.

Group 1 defines the error taxonomy only; no retrieval service or adapter is
implemented here. Messages are fixed and safe: query text, candidate scope
tokens, document content, and local paths are never included. The original
exception remains available as ``__cause__`` for local debugging but is never
serialized or logged as message text.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class RetrievalErrorCode(str, Enum):
    """Coarse, stable retrieval failure codes."""

    INVALID_QUERY = "invalid_query"
    INVALID_FILTER = "invalid_filter"
    INVALID_SCOPE = "invalid_scope"
    EMBEDDING_NOT_CONFIGURED = "embedding_not_configured"
    STORE_NOT_CONFIGURED = "store_not_configured"
    EMBEDDING_INCOMPATIBLE = "embedding_incompatible"
    EMBEDDING_FAILED = "embedding_failed"
    RETRIEVAL_FAILED = "retrieval_failed"
    EVIDENCE_INTEGRITY_ERROR = "evidence_integrity_error"


class RetrievalStage(str, Enum):
    """Stage in which a retrieval failure occurred."""

    VALIDATION = "validation"
    COMPATIBILITY = "compatibility"
    EMBEDDING = "embedding"
    RETRIEVAL = "retrieval"
    EVIDENCE = "evidence"


_SAFE_MESSAGES: dict[RetrievalErrorCode, str] = {
    RetrievalErrorCode.INVALID_QUERY: "The retrieval query is invalid.",
    RetrievalErrorCode.INVALID_FILTER: "The retrieval metadata filter is invalid.",
    RetrievalErrorCode.INVALID_SCOPE: "The retrieval corpus scope is invalid.",
    RetrievalErrorCode.EMBEDDING_NOT_CONFIGURED: "Retrieval requires an injected embedding generator.",
    RetrievalErrorCode.STORE_NOT_CONFIGURED: "Retrieval requires an injected storage reader.",
    RetrievalErrorCode.EMBEDDING_INCOMPATIBLE: "The embedding configuration is incompatible with the index.",
    RetrievalErrorCode.EMBEDDING_FAILED: "Query embedding generation failed or returned invalid vectors.",
    RetrievalErrorCode.RETRIEVAL_FAILED: "The vector search operation failed.",
    RetrievalErrorCode.EVIDENCE_INTEGRITY_ERROR: "Retrieved evidence failed provenance validation.",
}


@dataclass(frozen=True)
class RetrievalErrorInfo:
    """Sanitized error description safe to store or return."""

    code: RetrievalErrorCode
    stage: RetrievalStage
    message: str
    document_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable error description."""
        return {
            "code": self.code.value,
            "stage": self.stage.value,
            "message": self.message,
            "document_id": self.document_id,
        }


class RetrievalError(Exception):
    """Base retrieval exception carrying only sanitized details."""

    def __init__(
        self,
        code: RetrievalErrorCode,
        stage: RetrievalStage,
        *,
        document_id: str | None = None,
    ) -> None:
        message = _SAFE_MESSAGES[code]
        super().__init__(message)
        self.info = RetrievalErrorInfo(
            code=code, stage=stage, message=message, document_id=document_id
        )

    @property
    def code(self) -> RetrievalErrorCode:
        """Return the typed failure code."""
        return self.info.code

    @property
    def stage(self) -> RetrievalStage:
        """Return the failing pipeline stage."""
        return self.info.stage


class InvalidQueryError(RetrievalError):
    """Invalid or unsafe query text or top-k setting."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(RetrievalErrorCode.INVALID_QUERY, RetrievalStage.VALIDATION, document_id=document_id)


class InvalidFilterError(RetrievalError):
    """Invalid, unknown, or duplicate metadata filter condition."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(RetrievalErrorCode.INVALID_FILTER, RetrievalStage.VALIDATION, document_id=document_id)


class InvalidScopeError(RetrievalError):
    """Missing or invalid corpus namespace or candidate scope token."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(RetrievalErrorCode.INVALID_SCOPE, RetrievalStage.VALIDATION, document_id=document_id)


class EmbeddingIncompatibleError(RetrievalError):
    """Incomplete or mismatched embedding compatibility descriptor."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(
            RetrievalErrorCode.EMBEDDING_INCOMPATIBLE,
            RetrievalStage.COMPATIBILITY,
            document_id=document_id,
        )


class EmbeddingFailedError(RetrievalError):
    """Query embedding failure or invalid vector output."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(RetrievalErrorCode.EMBEDDING_FAILED, RetrievalStage.EMBEDDING, document_id=document_id)


class RetrievalFailedError(RetrievalError):
    """Unexpected storage or search failure."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(RetrievalErrorCode.RETRIEVAL_FAILED, RetrievalStage.RETRIEVAL, document_id=document_id)


class EvidenceIntegrityError(RetrievalError):
    """Hydrated evidence failed alignment, digest, or provenance checks."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(
            RetrievalErrorCode.EVIDENCE_INTEGRITY_ERROR,
            RetrievalStage.EVIDENCE,
            document_id=document_id,
        )


class RetrievalNotConfiguredError(RetrievalError):
    """Explicit retrieval requested without required injected dependencies."""

    def __init__(self, code: RetrievalErrorCode, *, document_id: str | None = None) -> None:
        if code not in {
            RetrievalErrorCode.EMBEDDING_NOT_CONFIGURED,
            RetrievalErrorCode.STORE_NOT_CONFIGURED,
        }:
            raise ValueError("code must be an embedding or store not-configured code")
        super().__init__(code, RetrievalStage.RETRIEVAL, document_id=document_id)


__all__ = [
    "EmbeddingFailedError",
    "EmbeddingIncompatibleError",
    "EvidenceIntegrityError",
    "InvalidFilterError",
    "InvalidQueryError",
    "InvalidScopeError",
    "RetrievalError",
    "RetrievalErrorCode",
    "RetrievalErrorInfo",
    "RetrievalFailedError",
    "RetrievalNotConfiguredError",
    "RetrievalStage",
]
