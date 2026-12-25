"""Ingestion orchestration: validate, parse, chunk, optionally index.

The pipeline has no filesystem writes and no persistence of uploaded bytes or
extracted text. Embedding generation and vector storage are optional injected
ports; no concrete model or database is selected here.

Indexing semantics: ``DocumentIngestor`` delegates storage entirely to the
injected ``ChunkIndexSink``. It provides **no transactional indexing**, no
rollback across stages, and **no guaranteed idempotency** from deterministic
chunk IDs alone. Sink implementations own deduplication and partial-failure
handling.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable

from backend.schemas.ingestion import (
    DocumentFormat,
    DocumentInput,
    DocumentRequest,
    IngestionResult,
)

from .chunking import chunk_document
from .config import ChunkingConfig, IngestionConfig
from .errors import (
    ChunkingError,
    EmbeddingFailedError,
    IndexingFailedError,
    IndexingNotConfiguredError,
    IngestionError,
    ParserError,
)
from .parsers import build_parser
from .ports import ChunkIndexSink, DocumentParser, EmbeddingGenerator
from .validation import (
    validate_document_request,
    validate_embedding_vectors,
    validate_magic_bytes,
)


class DocumentIngestor:
    """Coordinate document validation, parsing, chunking, and optional indexing."""

    def __init__(
        self,
        config: IngestionConfig | None = None,
        chunking_config: ChunkingConfig | None = None,
        *,
        parsers: Callable[[DocumentFormat], DocumentParser] | None = None,
        embedder: EmbeddingGenerator | None = None,
        sink: ChunkIndexSink | None = None,
    ) -> None:
        self._config = IngestionConfig() if config is None else config
        self._chunking_config = ChunkingConfig() if chunking_config is None else chunking_config
        self._parsers = build_parser if parsers is None else parsers
        if (embedder is None) != (sink is None):
            raise ValueError("embedder and sink must be provided together")
        self._embedder = embedder
        self._sink = sink

    def ingest(
        self,
        request: DocumentRequest,
        *,
        require_indexing: bool = False,
    ) -> IngestionResult:
        """Ingest one request and return a sanitized result summary.

        ``document_id`` is always server-generated. Opaque ``candidate_id``
        values are validated but never included in results, logs, or errors.
        """
        document_id = f"doc-{uuid.uuid4().hex}"
        validate_document_request(request, self._config, document_id=document_id)
        validate_magic_bytes(request.content, request.format, document_id=document_id)

        document = DocumentInput(
            document_id=document_id,
            source_type=request.source_type,
            filename=request.filename,
            format=request.format,
            content=request.content,
        )

        try:
            parser: DocumentParser = self._parsers(document.format)
        except Exception as exc:
            raise ParserError(document_id=document_id) from exc

        try:
            parsed = parser.parse(document, self._config)
        except IngestionError:
            raise
        except Exception as exc:
            raise ParserError(document_id=document_id) from exc

        try:
            chunks = chunk_document(parsed, self._chunking_config)
        except IngestionError:
            raise
        except Exception as exc:
            raise ChunkingError(document_id=document_id) from exc

        indexed = False
        if require_indexing and (self._embedder is None or self._sink is None):
            raise IndexingNotConfiguredError(document_id=document_id)

        if self._embedder is not None and self._sink is not None:
            embedder = self._embedder
            sink = self._sink
            try:
                vectors = embedder.embed([chunk.text for chunk in chunks], role="document")
                validate_embedding_vectors(
                    vectors, len(chunks), embedder.identity, document_id=document_id
                )
            except IngestionError:
                raise
            except Exception as exc:
                raise EmbeddingFailedError(document_id=document_id) from exc

            metadata = [chunk.to_metadata(parsed.parser) for chunk in chunks]
            try:
                sink.upsert(document_id, chunks, vectors, metadata)
            except IngestionError:
                raise
            except Exception as exc:
                raise IndexingFailedError(document_id=document_id) from exc
            indexed = True

        return IngestionResult(
            document_id=document_id,
            source_sha256=document.source_sha256,
            parser=parsed.parser,
            chunk_count=len(chunks),
            warnings=parsed.warnings,
            indexed=indexed,
        )
