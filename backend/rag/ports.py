"""Narrow RAG-side ports for retrieval dependencies.

The ingestion layer never imports this module. Generators satisfy
``EmbeddingProfileProvider`` structurally by exposing a declarative
``EmbeddingProfile`` property derived from their own configuration. Storage
adapters satisfy ``ChunkVectorStore`` and ``ChunkResolver`` structurally;
adapters consume precomputed vectors and never load models or encode text.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from backend.schemas.ingestion import Chunk, ChunkMetadata, IndexingReceipt
from backend.schemas.retrieval import (
    CorpusNamespace,
    EmbeddingCompatibility,
    EmbeddingProfile,
    RetrievalFilter,
    VectorMatch,
)

__all__ = [
    "ChunkResolver",
    "ChunkVectorStore",
    "EmbeddingProfileProvider",
]


@runtime_checkable
class EmbeddingProfileProvider(Protocol):
    """Expose the declarative embedding configuration used by a generator."""

    @property
    def profile(self) -> EmbeddingProfile:
        """Return the generator's embedding profile (incomplete when unknown)."""
        ...


@runtime_checkable
class ChunkVectorStore(Protocol):
    """Provider-neutral port for scope-partitioned vector indexing and search."""

    @property
    def compatibility(self) -> EmbeddingCompatibility:
        """Return the complete embedding descriptor of the stored index."""
        ...

    def upsert(
        self,
        scope: CorpusNamespace,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        metadata: Sequence[ChunkMetadata],
    ) -> IndexingReceipt:
        """Insert or replace vectors and metadata within ``scope``."""
        ...

    def delete(self, scope: CorpusNamespace, document_id: str) -> None:
        """Remove all stored records for ``document_id`` within ``scope``."""
        ...

    def search(
        self,
        vector: np.ndarray,
        *,
        scope: CorpusNamespace,
        top_k: int,
        filters: RetrievalFilter | None = None,
    ) -> tuple[VectorMatch, ...]:
        """Return deterministic top-k hits for a precomputed vector within ``scope``."""
        ...


@runtime_checkable
class ChunkResolver(Protocol):
    """Resolve chunk records needed to hydrate complete retrieval evidence."""

    def resolve(
        self,
        chunk_ids: Sequence[str],
        *,
        scope: CorpusNamespace,
    ) -> tuple[Chunk, ...]:
        """Return the ``Chunk`` records for ``chunk_ids`` within ``scope``."""
        ...
