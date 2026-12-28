"""Synthetic builders for Group 1 retrieval contract tests.

All fixtures are generated in memory from the Phase 6 ingestion contracts; no
real candidate data, model weights, network calls, or storage backends are used.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from backend.schemas.ingestion import (  # noqa: E402
    Chunk,
    ChunkMetadata,
    EmbeddingIdentity,
    ParserIdentity,
    SourceType,
)
from backend.schemas.retrieval import (  # noqa: E402
    CorpusNamespace,
    CorpusScope,
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    EmbeddingProfile,
    RetrievalFilter,
    RetrievalQuery,
    RetrievalResult,
    RetrievedEvidence,
    SimilarityMetric,
)

DOC_ID = "doc-" + "a" * 32
OTHER_DOC_ID = "doc-" + "b" * 32
BLOCK_ID = f"{DOC_ID}:b0000"
OTHER_BLOCK_ID = f"{OTHER_DOC_ID}:b0000"
SOURCE_SHA256 = "c" * 64
CANDIDATE_SCOPE = "scope-" + "d" * 32
PARSER = ParserIdentity("test-parser", "1.0.0")
IDENTITY = EmbeddingIdentity("stub-encoder", "rev-1", 4)
FORMAT = EmbeddingFormatSpec(query_prefix="", document_prefix="", max_tokens=256)
COMPATIBILITY = EmbeddingCompatibility(
    embedding=IDENTITY,
    formatting=FORMAT,
    l2_normalized=True,
    metric=SimilarityMetric.COSINE,
)


def make_chunk(
    text: str = "Built REST APIs in Python.",
    *,
    document_id: str = DOC_ID,
    chunk_index: int = 0,
    source_blocks: Sequence[str] = (BLOCK_ID,),
    section: str | None = "Experience",
    page_start: int | None = 1,
    page_end: int | None = 2,
) -> Chunk:
    """Build one synthetic Phase 6 chunk."""
    return Chunk(
        document_id=document_id,
        source_type=SourceType.CV,
        chunk_index=chunk_index,
        text=text,
        source_blocks=tuple(source_blocks),
        section=section,
        page_start=page_start,
        page_end=page_end,
    )


def make_metadata(
    chunk: Chunk,
    *,
    parser: ParserIdentity = PARSER,
    source_blocks: str | None = None,
) -> ChunkMetadata:
    """Build flat Phase 6 metadata aligned with ``chunk``."""
    metadata = chunk.to_metadata(parser)
    if source_blocks is None:
        return metadata
    from dataclasses import replace

    return replace(metadata, source_blocks=source_blocks)


def make_scope(
    corpus: CorpusScope = CorpusScope.CV,
    candidate_scope: str | None = CANDIDATE_SCOPE,
) -> CorpusNamespace:
    """Build a corpus namespace."""
    return CorpusNamespace(corpus=corpus, candidate_scope=candidate_scope)


def make_query(**overrides: Any) -> RetrievalQuery:
    """Build a valid CV retrieval query with optional overrides."""
    kwargs: dict[str, Any] = {
        "text": "Find Python API experience.",
        "scope": make_scope(),
        "top_k": 10,
        "filter": None,
    }
    kwargs.update(overrides)
    return RetrievalQuery(**kwargs)


def make_profile(**overrides: Any) -> EmbeddingProfile:
    """Build a complete generator embedding profile."""
    kwargs: dict[str, Any] = {
        "embedding": IDENTITY,
        "formatting": FORMAT,
        "l2_normalized": True,
        "metric": SimilarityMetric.COSINE,
    }
    kwargs.update(overrides)
    return EmbeddingProfile(**kwargs)


def make_compatibility(**overrides: Any) -> EmbeddingCompatibility:
    """Build a complete index embedding compatibility descriptor."""
    kwargs: dict[str, Any] = {
        "embedding": IDENTITY,
        "formatting": FORMAT,
        "l2_normalized": True,
        "metric": SimilarityMetric.COSINE,
    }
    kwargs.update(overrides)
    return EmbeddingCompatibility(**kwargs)


def make_evidence(**overrides: Any) -> RetrievedEvidence:
    """Build one valid CV evidence record."""
    chunk = overrides.pop("chunk", None)
    metadata = overrides.pop("metadata", None)
    if chunk is None:
        chunk = make_chunk()
    if metadata is None and isinstance(chunk, Chunk):
        metadata = make_metadata(chunk)
    kwargs: dict[str, Any] = {
        "chunk": chunk,
        "metadata": metadata,
        "score": 0.75,
        "rank": 1,
        "corpus": CorpusScope.CV,
        "source_sha256": SOURCE_SHA256,
    }
    kwargs.update(overrides)
    return RetrievedEvidence(**kwargs)


def make_result(**overrides: Any) -> RetrievalResult:
    """Build a valid CV retrieval result."""
    kwargs: dict[str, Any] = {
        "scope": make_scope(),
        "compatibility": COMPATIBILITY,
        "filter": RetrievalFilter(),
        "top_k": 10,
        "evidence": (make_evidence(),),
    }
    kwargs.update(overrides)
    return RetrievalResult(**kwargs)
