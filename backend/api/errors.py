"""Safe HTTP error mapping built exclusively from sanitized ingestion details.

Raw parser exceptions, candidate IDs, uploaded text, and local paths are never
included in HTTP responses. Fixed API-level messages are used for failures that
occur before or outside ``DocumentIngestor``.
"""

from __future__ import annotations

from fastapi.responses import JSONResponse

from backend.ingestion.errors import ErrorCode, IngestionError

from .schemas import ErrorDetail, ErrorResponse

_STATUS_BY_CODE: dict[ErrorCode, int] = {
    ErrorCode.FILE_TOO_LARGE: 413,
    ErrorCode.UNSUPPORTED_FORMAT: 415,
    ErrorCode.FORMAT_MISMATCH: 415,
    ErrorCode.UNSUPPORTED_DOCUMENT_FEATURE: 415,
    ErrorCode.INVALID_INPUT: 400,
    ErrorCode.EMPTY_DOCUMENT: 400,
    ErrorCode.CORRUPT_DOCUMENT: 400,
    ErrorCode.ENCRYPTED_DOCUMENT: 400,
    ErrorCode.UNSAFE_ARCHIVE: 400,
    ErrorCode.PAGE_LIMIT_EXCEEDED: 400,
    ErrorCode.TEXT_LIMIT_EXCEEDED: 400,
    ErrorCode.PARSER_FAILED: 500,
    ErrorCode.CHUNKING_FAILED: 500,
    ErrorCode.EMBEDDING_FAILED: 500,
    ErrorCode.INDEXING_FAILED: 500,
    ErrorCode.EMBEDDING_NOT_CONFIGURED: 503,
    ErrorCode.INDEXING_NOT_CONFIGURED: 503,
}

_INVALID_REQUEST_MESSAGE = "The request is invalid."
_INTERNAL_ERROR_MESSAGE = "An unexpected error occurred."
_HTTP_ERROR_MESSAGE = "The requested URL or method is not available."


def ingestion_error_response(error: IngestionError) -> JSONResponse:
    """Return a sanitized JSON response from ``IngestionError.info``."""
    info = error.info
    return JSONResponse(
        status_code=_STATUS_BY_CODE[info.code],
        content=ErrorResponse(
            error=ErrorDetail(
                code=info.code.value,
                stage=info.stage.value,
                message=info.message,
                document_id=info.document_id,
            )
        ).model_dump(),
    )


def error_response(status_code: int, *, code: str, message: str) -> JSONResponse:
    """Return a fixed, sanitized API-level error envelope."""
    return JSONResponse(
        status_code=status_code,
        content=ErrorResponse(
            error=ErrorDetail(code=code, stage="api", message=message, document_id=None)
        ).model_dump(),
    )


def invalid_request_response() -> JSONResponse:
    """Return the fixed response for malformed HTTP or multipart requests."""
    return error_response(400, code="invalid_request", message=_INVALID_REQUEST_MESSAGE)


def internal_error_response() -> JSONResponse:
    """Return the fixed response for unexpected API failures."""
    return error_response(500, code="internal_error", message=_INTERNAL_ERROR_MESSAGE)


def http_error_response(status_code: int) -> JSONResponse:
    """Return the fixed response for HTTP routing errors."""
    return error_response(status_code, code="http_error", message=_HTTP_ERROR_MESSAGE)
