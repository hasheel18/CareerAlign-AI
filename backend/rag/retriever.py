"""Query-side retrieval service connecting embedding, storage, and evidence.

``ChunkRetriever`` orchestrates group 1–3 contracts and Phase 6 embedding
validation without performing document ingestion, model selection, or backend
creation. All external dependencies are injected; candidate scope is taken
only from the mandatory ``RetrievalQuery.scope`` and propagated unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from backend.ingestion.ports import EmbeddingGenerator
from backend.ingestion.validation import validate_embedding_vectors
from backend.schemas.ingestion import Chunk
from backend.schemas.retrieval import (
    RetrievalQuery,
    RetrievalResult,
    RetrievedEvidence,
)

from .adapters.base import ensure_deterministic_hits
from .compatibility import validate_store_compatibility
from .errors import (
    EmbeddingFailedError,
    EvidenceIntegrityError,
    InvalidQueryError,
    RetrievalError,
    RetrievalErrorCode,
    RetrievalFailedError,
    RetrievalNotConfiguredError,
)
from .ports import ChunkResolver, ChunkVectorStore, EmbeddingProfileProvider
from .scope import require_corpus_scope

__all__ = ["ChunkRetriever"]


class ChunkRetriever:
    """Execute validated CV evidence queries against injected retrieval ports."""

    def __init__(
        self,
        *,
        embedder: Any,
        store: Any,
        resolver: Any | None = None,
    ) -> None:
        if not isinstance(embedder, EmbeddingGenerator) or not isinstance(
            embedder, EmbeddingProfileProvider
        ):
            raise RetrievalNotConfiguredError(RetrievalErrorCode.EMBEDDING_NOT_CONFIGURED)
        if not isinstance(store, ChunkVectorStore):
            raise RetrievalNotConfiguredError(RetrievalErrorCode.STORE_NOT_CONFIGURED)
        effective_resolver = store if resolver is None else resolver
        if not isinstance(effective_resolver, ChunkResolver):
            raise RetrievalNotConfiguredError(RetrievalErrorCode.STORE_NOT_CONFIGURED)
        self._embedder = embedder
        self._store = store
        self._resolver = effective_resolver

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        """Validate, embed, search, hydrate, and return one retrieval result."""
        try:
            if not isinstance(query, RetrievalQuery):
                raise InvalidQueryError()

            # Reject invalid or tampered scopes before compatibility checks,
            # embedding generation, or any store operation, and propagate the
            # validated binding unchanged.
            bound_scope = require_corpus_scope(query.scope)

            # Complete descriptor validation must succeed before any embedding
            # or vector search occurs.
            compatibility = validate_store_compatibility(self._embedder, self._store)

            try:
                vectors = self._embedder.embed((query.text,), role="query")
                validate_embedding_vectors(vectors, 1, self._embedder.identity)
            except Exception as exc:
                raise EmbeddingFailedError() from exc
            vector = vectors[0]

            try:
                hits = ensure_deterministic_hits(
                    self._store.search(
                        vector,
                        scope=bound_scope,
                        top_k=query.top_k,
                        filters=query.filter,
                    ),
                    top_k=query.top_k,
                )
            except RetrievalError:
                raise
            except Exception as exc:
                raise RetrievalFailedError() from exc

            if not hits:
                return RetrievalResult(
                    scope=bound_scope,
                    compatibility=compatibility,
                    filter=query.filter,
                    top_k=query.top_k,
                    evidence=(),
                )

            try:
                resolved = self._resolver.resolve(
                    [hit.chunk_id for hit in hits],
                    scope=bound_scope,
                )
            except RetrievalError:
                raise
            except Exception as exc:
                raise RetrievalFailedError() from exc
            if isinstance(resolved, (str, bytes)) or not isinstance(resolved, Sequence):
                raise EvidenceIntegrityError()

            by_id: dict[str, Chunk] = {}
            for chunk in resolved:
                if not isinstance(chunk, Chunk) or chunk.chunk_id in by_id:
                    raise EvidenceIntegrityError()
                by_id[chunk.chunk_id] = chunk
            requested_ids = {hit.chunk_id for hit in hits}
            if set(by_id) != requested_ids:
                raise EvidenceIntegrityError()

            # Preserve search order; never substitute or reorder evidence.
            evidence: list[RetrievedEvidence] = []
            for hit in hits:
                try:
                    evidence.append(
                        RetrievedEvidence(
                            chunk=by_id[hit.chunk_id],
                            metadata=hit.metadata,
                            score=hit.score,
                            rank=hit.rank,
                            corpus=bound_scope.corpus,
                        )
                    )
                except ValueError as exc:
                    raise EvidenceIntegrityError() from exc

            try:
                return RetrievalResult(
                    scope=bound_scope,
                    compatibility=compatibility,
                    filter=query.filter,
                    top_k=query.top_k,
                    evidence=tuple(evidence),
                )
            except ValueError as exc:
                raise RetrievalFailedError() from exc
        except RetrievalError:
            raise
        except Exception as exc:
            raise RetrievalFailedError() from exc
