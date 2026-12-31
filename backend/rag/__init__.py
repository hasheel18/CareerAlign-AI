"""Provider-neutral retrieval contracts, ports, lifecycle, and error taxonomy.

Phase 7 Groups 1–7 and Phase 8 Groups 3A–3B provide provider-neutral data
contracts, sanitized error definitions, embedding profile integration,
retrieval ports, compatibility validation, a non-persistent in-memory
reference adapter, query-side retrieval, shared CV and employer scope guards,
and index-time namespace binding plus scope-bound document deletion for both
corpora. No production embedding model, vector database, authentication,
persistence, HTTP endpoint, agent, or LangGraph workflow is implemented in
this package yet.
"""

from __future__ import annotations

from .compatibility import validate_store_compatibility
from .errors import (
    RetrievalError,
    RetrievalErrorCode,
    RetrievalErrorInfo,
    RetrievalStage,
)
from .indexing import index_cv_document, index_employer_document
from .lifecycle import delete_cv_document, delete_employer_document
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
    "delete_employer_document",
    "index_cv_document",
    "index_employer_document",
    "validate_store_compatibility",
]
