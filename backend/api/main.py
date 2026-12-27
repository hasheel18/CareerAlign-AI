"""FastAPI application for Phase 6.1 HTTP verification of document ingestion.

Run from the repository root with::

    uv run uvicorn backend.api.main:app --reload

No uploaded bytes, extracted text, or embeddings are persisted. The application
owns a ``DocumentIngestor`` without an embedder or vector storage sink.

Multipart uploads may temporarily spool to OS disk: Starlette's multipart parser
uses ``SpooledTemporaryFile`` with a 1 MB in-memory threshold. Those temporary
files are closed on request completion or parsing failure (via FastAPI's form
exit stack, Starlette's error cleanup, and the endpoint's explicit
``UploadFile.close()``), so no upload is retained by the application.
"""

from __future__ import annotations

import logging
from pathlib import PurePosixPath

from fastapi import Depends, FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.ingestion.config import IngestionConfig
from backend.ingestion.errors import ErrorCode, IngestionError, InvalidDocumentError
from backend.ingestion.pipeline import DocumentIngestor
from backend.schemas.ingestion import DocumentFormat, DocumentRequest, SourceType

from .errors import (
    http_error_response,
    ingestion_error_response,
    internal_error_response,
    invalid_request_response,
)
from .schemas import ErrorResponse, HealthResponse, IngestionResponse

logger = logging.getLogger(__name__)

_READ_CHUNK_BYTES = 64 * 1024
# Content-Length includes multipart framing (boundary, headers), so allow a small
# margin before rejecting early; the exact byte cap is enforced while reading.
_MULTIPART_OVERHEAD_BYTES = 64 * 1024
_UPLOAD_PATH = "/api/v1/ingestion/documents"
_EXTENSION_BY_FORMAT: dict[str, DocumentFormat] = {
    ".pdf": DocumentFormat.PDF,
    ".docx": DocumentFormat.DOCX,
}


class _EarlyContentLengthLimit:
    """Reject obviously oversized uploads before multipart parsing begins."""

    def __init__(self, app: ASGIApp, *, max_upload_bytes: int) -> None:
        self.app = app
        self.max_upload_bytes = max_upload_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] != _UPLOAD_PATH
        ):
            await self.app(scope, receive, send)
            return

        length = self._content_length(scope)
        if (
            length is not None
            and length > self.max_upload_bytes + _MULTIPART_OVERHEAD_BYTES
        ):
            response = ingestion_error_response(
                InvalidDocumentError(ErrorCode.FILE_TOO_LARGE)
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)

    @staticmethod
    def _content_length(scope: Scope) -> int | None:
        for name, value in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    length = int(value.decode("ascii"))
                except (UnicodeDecodeError, ValueError):
                    return None
                return length if length >= 0 else None
        return None


class _SanitizedUnexpectedErrors:
    """Return a fixed 500 envelope without letting raw exceptions reach logging.

    Tracks ``http.response.start`` so a failure after the response has begun
    never attempts to send a second HTTP response.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        response_started = False

        async def tracked_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, tracked_send)
        except Exception:
            # Log a fixed message only; exception text may contain document content.
            logger.error("Unhandled ingestion API error")
            if not response_started:
                await internal_error_response()(scope, receive, send)


def get_ingestor(request: Request) -> DocumentIngestor:
    """Return the ``DocumentIngestor`` attached to the application state."""
    ingestor: DocumentIngestor = request.app.state.ingestor
    return ingestor


async def _read_bounded_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload incrementally, stopping as soon as ``max_bytes`` is exceeded.

    ``UploadFile.read()`` is always called with an explicit chunk size so an
    oversized upload is rejected without reading the entire request body into
    application memory.
    """
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await upload.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise InvalidDocumentError(ErrorCode.FILE_TOO_LARGE)
            chunks.append(chunk)
    finally:
        await upload.close()
    return b"".join(chunks)


def _register_exception_handlers(application: FastAPI) -> None:
    @application.exception_handler(IngestionError)
    async def handle_ingestion_error(
        _request: Request, exc: IngestionError
    ) -> JSONResponse:
        return ingestion_error_response(exc)

    @application.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        _request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        # Custom handler prevents Pydantic from echoing submitted form values.
        return invalid_request_response()

    @application.exception_handler(MultiPartException)
    async def handle_multipart_error(
        _request: Request, _exc: MultiPartException
    ) -> JSONResponse:
        return invalid_request_response()

    @application.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return http_error_response(exc.status_code)

    @application.exception_handler(Exception)
    async def handle_unexpected_error(
        _request: Request, _exc: Exception
    ) -> JSONResponse:
        # Log a fixed message only; exception text may contain document content.
        logger.error("Unhandled ingestion API error")
        return internal_error_response()


def create_app(
    ingestor: DocumentIngestor | None = None,
    *,
    config: IngestionConfig | None = None,
) -> FastAPI:
    """Build the verification API with an injectable ``DocumentIngestor``."""
    effective_config = IngestionConfig() if config is None else config
    application = FastAPI(
        title="CareerAlign AI Ingestion Verification API",
        version="0.1.0",
        description="Phase 6.1 HTTP verification surface for the document ingestion pipeline.",
    )
    application.state.ingestor = (
        DocumentIngestor(config=effective_config) if ingestor is None else ingestor
    )
    application.state.max_upload_bytes = effective_config.max_file_bytes
    _register_exception_handlers(application)
    application.add_middleware(_SanitizedUnexpectedErrors)
    application.add_middleware(
        _EarlyContentLengthLimit, max_upload_bytes=effective_config.max_file_bytes
    )

    @application.get("/health", response_model=HealthResponse, summary="Health check")
    async def health() -> HealthResponse:
        """Return a fixed, non-sensitive health status."""
        return HealthResponse()

    @application.post(
        _UPLOAD_PATH,
        response_model=IngestionResponse,
        responses={
            400: {"model": ErrorResponse, "description": "Invalid or unreadable document"},
            413: {"model": ErrorResponse, "description": "Upload exceeds the size limit"},
            415: {"model": ErrorResponse, "description": "Unsupported or mismatched format"},
            500: {"model": ErrorResponse, "description": "Internal processing failure"},
            503: {"model": ErrorResponse, "description": "Ingestion dependency not configured"},
        },
        summary="Ingest one CV document",
    )
    async def ingest_document(
        request: Request,
        file: UploadFile = File(...),
        ingestor: DocumentIngestor = Depends(get_ingestor),
    ) -> IngestionResponse:
        """Validate, parse, and chunk one uploaded CV without persisting it."""
        filename = file.filename
        if not filename:
            raise InvalidDocumentError()
        document_format = _EXTENSION_BY_FORMAT.get(
            PurePosixPath(filename).suffix.lower()
        )
        if document_format is None:
            raise InvalidDocumentError(ErrorCode.UNSUPPORTED_FORMAT)

        content = await _read_bounded_upload(
            file, request.app.state.max_upload_bytes
        )
        if not content:
            raise InvalidDocumentError()

        try:
            document_request = DocumentRequest(
                source_type=SourceType.CV,
                filename=filename,
                format=document_format,
                content=content,
            )
        except ValueError as exc:
            raise InvalidDocumentError() from exc

        result = ingestor.ingest(document_request)
        return IngestionResponse(**result.as_dict())

    return application


app = create_app()
