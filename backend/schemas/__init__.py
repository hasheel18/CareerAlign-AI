"""Production data contracts shared across CareerAlign AI backend modules."""

from __future__ import annotations

from .ingestion import (
    BlockType,
    Chunk,
    ChunkMetadata,
    DocumentBlock,
    DocumentFormat,
    DocumentInput,
    DocumentRequest,
    EmbeddedDocument,
    EmbeddingIdentity,
    IndexingReceipt,
    IngestionResult,
    ParsedDocument,
    ParsingWarning,
    ParsingWarningCode,
    ParserIdentity,
    SourceType,
)

__all__ = [
    "BlockType",
    "Chunk",
    "ChunkMetadata",
    "DocumentBlock",
    "DocumentFormat",
    "DocumentInput",
    "DocumentRequest",
    "EmbeddedDocument",
    "EmbeddingIdentity",
    "IndexingReceipt",
    "IngestionResult",
    "ParsedDocument",
    "ParsingWarning",
    "ParsingWarningCode",
    "ParserIdentity",
    "SourceType",
]
