"""Phase 7 retrieval contracts, ports, lifecycle, and error taxonomy.

Groups 1–7 provide provider-neutral data contracts, sanitized error
definitions, embedding profile integration, retrieval ports, compatibility
validation, a non-persistent in-memory reference adapter, query-side
retrieval, a shared CV scope guard, and index-time namespace binding plus
scope-bound document deletion. No production embedding model, vector
database, authentication, persistence, HTTP endpoint, agent, or LangGraph
workflow is implemented in this package yet.
"""

from __future__ import annotations

from .compatibility import validate_store_compatibility
from .errors import (
    RetrievalError,
    RetrievalErrorCode,
    RetrievalErrorInfo,
    RetrievalStage,
)
from .indexing import index_cv_document
from .lifecycle import delete_cv_document
from .ports import ChunkResolver, ChunkVectorStore, EmbeddingProfileProvider
from .retriever import ChunkRetriever

__all__ = [
    "ChunkResolver",
    "ChunkRetriever",
    "ChunkVectorStore",
    "EmbeddingProfileProvider",
    "RetrievalError",
    "RetrievalErrorCode",
    "RetrievalErrorInfo",
    "RetrievalStage",
    "delete_cv_document",
    "index_cv_document",
    "validate_store_compatibility",
]
