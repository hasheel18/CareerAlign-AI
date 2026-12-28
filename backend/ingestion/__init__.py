"""Phase 6 production ingestion foundation.

Exports contracts, configuration, ports, provider-neutral embedding integration,
and orchestration without importing concrete parser libraries or any concrete
embedding model or vector database backend.
"""

from __future__ import annotations

from backend.schemas.ingestion import EmbeddedDocument, EmbeddingIdentity, IndexingReceipt

from .chunking import chunk_document
from .config import ChunkingConfig, EmbeddingConfig, IngestionConfig
from .embeddings import EmbeddingProfileConfig, InjectedEmbeddingGenerator, build_embedding_generator
from .errors import IngestionError, IngestionErrorInfo
from .parsers import PARSER_NAMES, build_parser
from .pipeline import DocumentIngestor, IngestionResult
from .ports import (
    ChunkIndexSink,
    DocumentParser,
    EmbeddingGenerator,
    EmbeddingRole,
)

__all__ = [
    "PARSER_NAMES",
    "ChunkIndexSink",
    "ChunkingConfig",
    "DocumentIngestor",
    "DocumentParser",
    "EmbeddedDocument",
    "EmbeddingConfig",
    "EmbeddingGenerator",
    "EmbeddingIdentity",
    "EmbeddingProfileConfig",
    "EmbeddingRole",
    "IndexingReceipt",
    "InjectedEmbeddingGenerator",
    "IngestionConfig",
    "IngestionError",
    "IngestionErrorInfo",
    "IngestionResult",
    "build_embedding_generator",
    "build_parser",
    "chunk_document",
]
