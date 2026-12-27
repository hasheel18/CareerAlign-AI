"""Sanitized, provider-independent error classification for ingestion.

Raw parser exceptions and document content may contain personal data or
untrusted instructions. Ingestion errors therefore expose fixed safe messages,
a typed code, the failing stage, and the server-generated document ID only.
The original exception remains available as ``__cause__`` for local debugging
but is never serialized or logged as message text.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ErrorCode(str, Enum):
    """Coarse, stable failure codes."""

    INVALID_INPUT = "invalid_input"
    FORMAT_MISMATCH = "format_mismatch"
    UNSUPPORTED_FORMAT = "unsupported_format"
    UNSUPPORTED_DOCUMENT_FEATURE = "unsupported_document_feature"
    FILE_TOO_LARGE = "file_too_large"
    PAGE_LIMIT_EXCEEDED = "page_limit_exceeded"
    ENCRYPTED_DOCUMENT = "encrypted_document"
    EMPTY_DOCUMENT = "empty_document"
    CORRUPT_DOCUMENT = "corrupt_document"
    UNSAFE_ARCHIVE = "unsafe_archive"
    TEXT_LIMIT_EXCEEDED = "text_limit_exceeded"
    PARSER_FAILED = "parser_failed"
    CHUNKING_FAILED = "chunking_failed"
    EMBEDDING_FAILED = "embedding_failed"
    INDEXING_FAILED = "indexing_failed"
    EMBEDDING_NOT_CONFIGURED = "embedding_not_configured"
    INDEXING_NOT_CONFIGURED = "indexing_not_configured"


class IngestionStage(str, Enum):
    """Stage in which a failure occurred."""

    VALIDATION = "validation"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"


_SAFE_MESSAGES: dict[ErrorCode, str] = {
    ErrorCode.INVALID_INPUT: "The document request is invalid.",
    ErrorCode.FORMAT_MISMATCH: "The file content does not match the declared format.",
    ErrorCode.UNSUPPORTED_FORMAT: "The document format is not supported.",
    ErrorCode.UNSUPPORTED_DOCUMENT_FEATURE: "The document uses an unsupported feature.",
    ErrorCode.FILE_TOO_LARGE: "The document exceeds the configured size limit.",
    ErrorCode.PAGE_LIMIT_EXCEEDED: "The document exceeds the configured page limit.",
    ErrorCode.ENCRYPTED_DOCUMENT: "Encrypted or password-protected documents are not supported.",
    ErrorCode.EMPTY_DOCUMENT: "No extractable text was found in the document.",
    ErrorCode.CORRUPT_DOCUMENT: "The document structure is invalid or corrupt.",
    ErrorCode.UNSAFE_ARCHIVE: "The document archive violates safety limits.",
    ErrorCode.TEXT_LIMIT_EXCEEDED: "The extracted text exceeds the configured limit.",
    ErrorCode.PARSER_FAILED: "The document parser failed.",
    ErrorCode.CHUNKING_FAILED: "Document chunking failed.",
    ErrorCode.EMBEDDING_FAILED: "Embedding generation failed or returned invalid vectors.",
    ErrorCode.INDEXING_FAILED: "The vector storage sink failed.",
    ErrorCode.EMBEDDING_NOT_CONFIGURED: "Embedding generation requires an injected embedding generator.",
    ErrorCode.INDEXING_NOT_CONFIGURED: "Indexing requires an injected embedding generator and vector storage sink.",
}


@dataclass(frozen=True)
class IngestionErrorInfo:
    """Sanitized error description safe to store or return."""

    code: ErrorCode
    stage: IngestionStage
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


class IngestionError(Exception):
    """Base ingestion exception carrying only sanitized details."""

    def __init__(
        self,
        code: ErrorCode,
        stage: IngestionStage,
        *,
        document_id: str | None = None,
    ) -> None:
        message = _SAFE_MESSAGES[code]
        super().__init__(message)
        self.info = IngestionErrorInfo(
            code=code, stage=stage, message=message, document_id=document_id
        )

    @property
    def code(self) -> ErrorCode:
        """Return the typed failure code."""
        return self.info.code

    @property
    def stage(self) -> IngestionStage:
        """Return the failing pipeline stage."""
        return self.info.stage


class InvalidDocumentError(IngestionError):
    """Invalid request or input validation failure."""

    def __init__(
        self,
        code: ErrorCode = ErrorCode.INVALID_INPUT,
        *,
        document_id: str | None = None,
    ) -> None:
        super().__init__(code, IngestionStage.VALIDATION, document_id=document_id)


class UnsupportedFormatError(IngestionError):
    """Unsupported document format or feature."""

    def __init__(
        self,
        code: ErrorCode = ErrorCode.UNSUPPORTED_FORMAT,
        *,
        document_id: str | None = None,
    ) -> None:
        super().__init__(code, IngestionStage.VALIDATION, document_id=document_id)


class EncryptedDocumentError(IngestionError):
    """Encrypted or password-protected document."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(
            ErrorCode.ENCRYPTED_DOCUMENT, IngestionStage.PARSING, document_id=document_id
        )


class EmptyDocumentError(IngestionError):
    """Document with no extractable text."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(ErrorCode.EMPTY_DOCUMENT, IngestionStage.PARSING, document_id=document_id)


class CorruptDocumentError(IngestionError):
    """Invalid or corrupt document structure."""

    def __init__(
        self,
        code: ErrorCode = ErrorCode.CORRUPT_DOCUMENT,
        *,
        document_id: str | None = None,
    ) -> None:
        super().__init__(code, IngestionStage.PARSING, document_id=document_id)


class UnsafeArchiveError(IngestionError):
    """Archive violates structural or resource-safety limits."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(ErrorCode.UNSAFE_ARCHIVE, IngestionStage.PARSING, document_id=document_id)


class ParserError(IngestionError):
    """Unexpected parser failure."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(ErrorCode.PARSER_FAILED, IngestionStage.PARSING, document_id=document_id)


class ChunkingError(IngestionError):
    """Unexpected chunking failure."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(ErrorCode.CHUNKING_FAILED, IngestionStage.CHUNKING, document_id=document_id)


class EmbeddingFailedError(IngestionError):
    """Embedding generator failure or invalid vector output."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(
            ErrorCode.EMBEDDING_FAILED, IngestionStage.EMBEDDING, document_id=document_id
        )


class IndexingFailedError(IngestionError):
    """Vector storage sink failure."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(ErrorCode.INDEXING_FAILED, IngestionStage.INDEXING, document_id=document_id)


class EmbeddingNotConfiguredError(IngestionError):
    """Explicit embedding requested without an injected generator."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(
            ErrorCode.EMBEDDING_NOT_CONFIGURED,
            IngestionStage.EMBEDDING,
            document_id=document_id,
        )


class IndexingNotConfiguredError(IngestionError):
    """Indexing requested without an injected embedder and sink."""

    def __init__(self, *, document_id: str | None = None) -> None:
        super().__init__(
            ErrorCode.INDEXING_NOT_CONFIGURED,
            IngestionStage.INDEXING,
            document_id=document_id,
        )
