"""Index-time candidate namespace binding for CV evidence documents.

Ingestion converts bytes into validated ``EmbeddedDocument`` records without
knowing any candidate namespace. This module binds a trusted, server-owned
``CorpusNamespace`` to that record before it enters a ``ChunkVectorStore`` and
verifies the sink's reported receipt. It does not issue scopes, authenticate
callers, map ``candidate_id`` values, or select a storage backend.
"""

from __future__ import annotations

from typing import Any

from backend.ingestion.errors import IngestionError
from backend.ingestion.ports import EmbeddingGenerator
from backend.ingestion.pipeline import DocumentIngestor
from backend.schemas.ingestion import DocumentRequest, IndexingReceipt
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
from .scope import require_cv_scope

__all__ = ["index_cv_document"]


def index_cv_document(
    *,
    request: DocumentRequest,
    scope: CorpusNamespace,
    embedder: Any,
    store: Any,
) -> tuple[str, IndexingReceipt]:
    """Validate scope and compatibility, ingest, and index under ``scope``.

    ``embedder`` must satisfy ``EmbeddingGenerator`` and
    ``EmbeddingProfileProvider``; ``store`` must satisfy ``ChunkVectorStore``.
    ``scope`` must be a complete, opaque, server-owned CV ``CorpusNamespace``;
    it is passed unchanged to ``store.upsert``. Returns the server-generated
    document ID and verified sink receipt. No scope token is serialized.
    """
    try:
        bound_scope = require_cv_scope(scope)
        if not isinstance(request, DocumentRequest):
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
