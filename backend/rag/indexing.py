"""Index-time corpus namespace binding for CV and employer documents.

Ingestion converts bytes into validated ``EmbeddedDocument`` records without
knowing any corpus namespace. These helpers bind a trusted, server-owned
``CorpusNamespace`` to that record before it enters a ``ChunkVectorStore`` and
verify the sink's reported receipt. They do not issue scopes, authenticate
callers, map ``candidate_id`` values, or select a storage backend.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from backend.ingestion.errors import IngestionError
from backend.ingestion.ports import EmbeddingGenerator
from backend.ingestion.pipeline import DocumentIngestor
from backend.schemas.ingestion import DocumentRequest, IndexingReceipt, SourceType
from backend.schemas.retrieval import CorpusNamespace

from .compatibility import validate_store_compatibility
from .errors import (
    EvidenceIntegrityError,
    InvalidQueryError,
    RetrievalError,
    RetrievalErrorCode,
    RetrievalFailedError,
    RetrievalNotConfiguredError,
)
from .ports import ChunkVectorStore, EmbeddingProfileProvider
from .scope import require_cv_scope, require_employer_scope

__all__ = ["index_cv_document", "index_employer_document"]


def _index_document(
    *,
    request: DocumentRequest,
    scope: Any,
    embedder: Any,
    store: Any,
    scope_guard: Callable[[Any], CorpusNamespace],
    expected_source_type: SourceType,
) -> tuple[str, IndexingReceipt]:
    """Validate scope, source type, and compatibility, ingest, and index."""
    try:
        bound_scope = scope_guard(scope)
        if not isinstance(request, DocumentRequest):
            raise InvalidQueryError()
        if request.source_type is not expected_source_type:
            raise InvalidQueryError()
        if not isinstance(embedder, EmbeddingGenerator) or not isinstance(
            embedder, EmbeddingProfileProvider
        ):
            raise RetrievalNotConfiguredError(RetrievalErrorCode.EMBEDDING_NOT_CONFIGURED)
        if not isinstance(store, ChunkVectorStore):
            raise RetrievalNotConfiguredError(RetrievalErrorCode.STORE_NOT_CONFIGURED)

        # Complete descriptor validation must succeed before embedding or upsert.
        validate_store_compatibility(embedder, store)

        embedded = DocumentIngestor(embedder=embedder).ingest_embedded(request)
        receipt = store.upsert(
            bound_scope,
            embedded.chunks,
            embedded.vectors,
            embedded.metadata,
        )
        if (
            not isinstance(receipt, IndexingReceipt)
            or receipt.document_id != embedded.document_id
            or receipt.indexed_chunk_ids
            != tuple(chunk.chunk_id for chunk in embedded.chunks)
            or receipt.embedding != embedder.identity
        ):
            raise EvidenceIntegrityError()
        return embedded.document_id, receipt
    except (RetrievalError, IngestionError):
        raise
    except Exception as exc:
        raise RetrievalFailedError() from exc


def index_cv_document(
    *,
    request: DocumentRequest,
    scope: CorpusNamespace,
    embedder: Any,
    store: Any,
) -> tuple[str, IndexingReceipt]:
    """Validate scope and compatibility, ingest, and index CV evidence under ``scope``.

    ``embedder`` must satisfy ``EmbeddingGenerator`` and
    ``EmbeddingProfileProvider``; ``store`` must satisfy ``ChunkVectorStore``.
    ``scope`` must be a complete, opaque, server-owned CV ``CorpusNamespace``;
    it is passed unchanged to ``store.upsert``. Returns the server-generated
    document ID and verified sink receipt. No scope token is serialized.
    """
    return _index_document(
        request=request,
        scope=scope,
        embedder=embedder,
        store=store,
        scope_guard=require_cv_scope,
        expected_source_type=SourceType.CV,
    )


def index_employer_document(
    *,
    request: DocumentRequest,
    scope: CorpusNamespace,
    embedder: Any,
    store: Any,
) -> tuple[str, IndexingReceipt]:
    """Validate scope and compatibility, ingest, and index employer context under ``scope``.

    ``scope`` must be a complete, opaque, server-owned employer
    ``CorpusNamespace`` validated by ``require_employer_scope``, and the request
    must declare ``SourceType.EMPLOYER``. Both are checked before embedding or
    storage operations; the exact scope is passed unchanged to ``store.upsert``.
    Returns the server-generated document ID and verified sink receipt.
    """
    return _index_document(
        request=request,
        scope=scope,
        embedder=embedder,
        store=store,
        scope_guard=require_employer_scope,
        expected_source_type=SourceType.EMPLOYER,
    )
