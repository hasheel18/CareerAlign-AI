"""Narrow ports for replaceable parsers, embedding generators, and vector sinks.

High-level ingestion logic depends only on these protocols (DIP/ISP). No
concrete embedding model or vector database is selected or imported here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from backend.schemas.ingestion import (
    Chunk,
    ChunkMetadata,
    DocumentFormat,
    DocumentInput,
    EmbeddingIdentity,
    IndexingReceipt,
    ParsedDocument,
    ParserIdentity,
)

from .config import IngestionConfig

__all__ = [
    "ChunkIndexSink",
    "DocumentParser",
    "EmbeddingGenerator",
    "EmbeddingIdentity",
    "EmbeddingRole",
    "IndexingReceipt",
]

EmbeddingRole = Literal["document", "query"]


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
