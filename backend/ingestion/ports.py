"""Narrow ports for replaceable parsers, embedding generators, and vector sinks.

High-level ingestion logic depends only on these protocols (DIP/ISP). No
concrete embedding model or vector database is selected or imported here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from backend.schemas.ingestion import (
    Chunk,
    ChunkMetadata,
    DocumentFormat,
    DocumentInput,
    ParsedDocument,
    ParserIdentity,
)

from .config import IngestionConfig

EmbeddingRole = Literal["document", "query"]


@dataclass(frozen=True)
class EmbeddingIdentity:
    """Identity of an embedding configuration recorded with indexed chunks."""

    model_id: str
    revision: str
    dimension: int

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(self.revision, str) or not self.revision.strip():
            raise ValueError("revision must be a non-empty string")
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) or self.dimension < 1:
            raise ValueError("dimension must be a positive integer")

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description of the embedding configuration."""
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "dimension": self.dimension,
        }


@dataclass(frozen=True)
class IndexingReceipt:
    """Result reported by a vector storage sink for one document.

    A receipt confirms the sink's own reported operation only. It is not proof
    of a transactional commit or of idempotent re-ingestion.
    """

    document_id: str
    indexed_chunk_ids: tuple[str, ...]
    embedding: EmbeddingIdentity

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise ValueError("document_id must be a non-empty string")
        if isinstance(self.indexed_chunk_ids, (str, bytes)) or not isinstance(
            self.indexed_chunk_ids, tuple
        ):
            raise ValueError("indexed_chunk_ids must be a tuple")
        if not isinstance(self.embedding, EmbeddingIdentity):
            raise ValueError("embedding must be an EmbeddingIdentity")

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description of the sink receipt."""
        return {
            "document_id": self.document_id,
            "indexed_chunk_ids": list(self.indexed_chunk_ids),
            "embedding": self.embedding.as_dict(),
        }


@runtime_checkable
class DocumentParser(Protocol):
    """Extract ordered, normalized text blocks from a validated document."""

    @property
    def identity(self) -> ParserIdentity:
        """Return the parser identity recorded on parsed output."""
        ...

    @property
    def supported_format(self) -> DocumentFormat:
        """Return the container format handled by this parser."""
        ...

    def parse(self, document: DocumentInput, config: IngestionConfig) -> ParsedDocument:
        """Parse ``document`` into ``ParsedDocument`` under ``config`` limits."""
        ...


@runtime_checkable
class EmbeddingGenerator(Protocol):
    """Generate one vector per input text for a declared role.

    ``role`` allows a future production model to apply role-specific input
    formatting without changing ingestion contracts. The generator owns model
    selection, formatting, normalization, and any retry policy.
    """

    @property
    def identity(self) -> EmbeddingIdentity:
        """Return the identity and output dimension of this generator."""
        ...

    def embed(self, texts: Sequence[str], *, role: EmbeddingRole) -> np.ndarray:
        """Return a 2-D numeric array with one vector per input text."""
        ...


@runtime_checkable
class ChunkIndexSink(Protocol):
    """Store chunk vectors and their flat metadata.

    Implementations own persistence, deduplication, deletion, and failure
    semantics. The ingestion pipeline provides **no transactional indexing**
    and **no guaranteed idempotency** from deterministic chunk IDs alone:
    sink implementations must handle duplicate keys and partial failures.
    """

    def upsert(
        self,
        document_id: str,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        metadata: Sequence[ChunkMetadata],
    ) -> IndexingReceipt:
        """Insert or update vectors and metadata for one document."""
        ...

    def delete(self, document_id: str) -> None:
        """Remove stored vectors and metadata for one document."""
        ...
