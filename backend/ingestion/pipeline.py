"""Ingestion orchestration: validate, parse, chunk, optionally embed/index.

The pipeline has no filesystem writes and no persistence of uploaded bytes or
extracted text. ``ingest()`` preserves optional indexing when both an embedder
and a sink are injected; with only an embedder it does **not** generate vectors.
``ingest_embedded()`` is the explicit API for producing an in-memory
``EmbeddedDocument`` without selecting or calling a vector store.

Indexing semantics: ``DocumentIngestor`` delegates storage entirely to the
injected ``ChunkIndexSink``. It provides **no transactional indexing**, no
rollback across stages, and **no guaranteed idempotency** from deterministic
chunk IDs alone. Sink implementations own deduplication and partial-failure
handling.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import replace

from backend.schemas.ingestion import (
    Chunk,
    DocumentFormat,
    DocumentInput,
    DocumentRequest,
    EmbeddedDocument,
    IngestionResult,
    ParsedDocument,
    SourceType,
)

from .chunking import chunk_document
from .config import ChunkingConfig, IngestionConfig
from .errors import (
    ChunkingError,
    EmbeddingFailedError,
    EmbeddingNotConfiguredError,
    IndexingFailedError,
    IndexingNotConfiguredError,
    IngestionError,
    InvalidDocumentError,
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
    """Coordinate document validation, parsing, chunking, embedding, and indexing."""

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
        if sink is not None and embedder is None:
            raise ValueError("sink requires an injected embedder")
        self._embedder = embedder
        self._sink = sink

    def _validate_parse_chunk(
        self, request: DocumentRequest
    ) -> tuple[str, ParsedDocument, tuple[Chunk, ...]]:
        document_id = f"doc-{uuid.uuid4().hex}"
        if request.source_type is SourceType.CV and request.source_url is not None:
            raise InvalidDocumentError(document_id=document_id)
        validate_document_request(request, self._config, document_id=document_id)
        validate_magic_bytes(request.content, request.format, document_id=document_id)

        document = DocumentInput(
            document_id=document_id,
            source_type=request.source_type,
            filename=request.filename,
            format=request.format,
            content=request.content,
            source_url=request.source_url,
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

        # Attach server-validated provenance uniformly without modifying
        # existing PDF/DOCX parser implementations.
        parsed = replace(parsed, source_url=document.source_url)

        try:
            chunks = chunk_document(parsed, self._chunking_config)
        except IngestionError:
            raise
        except Exception as exc:
            raise ChunkingError(document_id=document_id) from exc

        return document_id, parsed, chunks

    def _embed(
        self,
        document_id: str,
        parsed: ParsedDocument,
        chunks: tuple[Chunk, ...],
    ) -> EmbeddedDocument:
        embedder = self._embedder
        if embedder is None:
            raise EmbeddingNotConfiguredError(document_id=document_id)
        try:
            vectors = embedder.embed([chunk.text for chunk in chunks], role="document")
            validate_embedding_vectors(
                vectors, len(chunks), embedder.identity, document_id=document_id
            )
            metadata = [chunk.to_metadata(parsed.parser) for chunk in chunks]
            return EmbeddedDocument(
                document_id=document_id,
                source_sha256=parsed.source_sha256,
                parser=parsed.parser,
                embedding=embedder.identity,
                chunks=chunks,
                vectors=vectors,
                metadata=tuple(metadata),
            )
        except IngestionError:
            raise
        except Exception as exc:
            raise EmbeddingFailedError(document_id=document_id) from exc

    def parse_document(
        self, request: DocumentRequest
    ) -> tuple[ParsedDocument, tuple[Chunk, ...]]:
        """Validate, parse, and chunk ``request`` without embedding or indexing.

        Returns the server-owned ``ParsedDocument`` and its immutable chunk
        tuple. No embedder, sink, or persistence is invoked.
        """
        _document_id, parsed, chunks = self._validate_parse_chunk(request)
        return parsed, chunks

    def ingest(
        self,
        request: DocumentRequest,
        *,
        require_indexing: bool = False,
    ) -> IngestionResult:
        """Ingest one request and return a sanitized summary.

        ``document_id`` is always server-generated. Opaque ``candidate_id``
        values are validated but never included in results, logs, or errors.
        Vectors are generated only when both an embedder and a sink are injected.
        """
        document_id, parsed, chunks = self._validate_parse_chunk(request)

        if require_indexing and (self._embedder is None or self._sink is None):
            raise IndexingNotConfiguredError(document_id=document_id)

        indexed = False
        embedding = None
        receipt = None
        if self._embedder is not None and self._sink is not None:
            embedded = self._embed(document_id, parsed, chunks)
            sink = self._sink
            try:
                receipt = sink.upsert(document_id, embedded.chunks, embedded.vectors, embedded.metadata)
            except IngestionError:
                raise
            except Exception as exc:
                raise IndexingFailedError(document_id=document_id) from exc
            embedding = embedded.embedding
            indexed = True

        return IngestionResult(
            document_id=document_id,
            source_sha256=parsed.source_sha256,
            parser=parsed.parser,
            chunk_count=len(chunks),
            warnings=parsed.warnings,
            indexed=indexed,
            embedding=embedding,
            receipt=receipt,
        )

    def ingest_embedded(self, request: DocumentRequest) -> EmbeddedDocument:
        """Explicitly generate and return an in-memory ``EmbeddedDocument``.

        No vector store is called or selected. Opaque ``candidate_id`` values
        are never included in the returned record.
        """
        document_id, parsed, chunks = self._validate_parse_chunk(request)
        if self._embedder is None:
            raise EmbeddingNotConfiguredError(document_id=document_id)
        return self._embed(document_id, parsed, chunks)
