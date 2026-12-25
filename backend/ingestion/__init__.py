"""Phase 6 production ingestion foundation.

Exports contracts, configuration, ports, and orchestration without importing
concrete parser libraries or any embedding/vector database backend.
"""

from __future__ import annotations

from .chunking import chunk_document
from .config import ChunkingConfig, IngestionConfig
from .errors import IngestionError, IngestionErrorInfo
from .parsers import PARSER_NAMES, build_parser
from .pipeline import DocumentIngestor, IngestionResult
from .ports import (
    ChunkIndexSink,
    DocumentParser,
    EmbeddingGenerator,
    EmbeddingIdentity,
    EmbeddingRole,
    IndexingReceipt,
)

__all__ = [
    "PARSER_NAMES",
    "ChunkIndexSink",
    "ChunkingConfig",
    "DocumentIngestor",
    "DocumentParser",
    "EmbeddingGenerator",
    "EmbeddingIdentity",
    "EmbeddingRole",
    "IndexingReceipt",
    "IngestionConfig",
    "IngestionError",
    "IngestionErrorInfo",
    "IngestionResult",
    "build_parser",
    "chunk_document",
]
