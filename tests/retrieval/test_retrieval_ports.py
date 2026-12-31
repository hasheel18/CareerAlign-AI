"""Unit tests for Group 3 retrieval ports, VectorMatch, and adapter helpers."""

from __future__ import annotations

from dataclasses import replace

import pytest

from backend.rag import (
    ChunkResolver,
    ChunkVectorStore,
    EmbeddingProfileProvider,
    validate_store_compatibility,
)
from backend.rag.adapters import ensure_deterministic_hits, translate_store_error
from backend.rag.adapters.in_memory import InMemoryChunkVectorStore
from backend.rag.errors import EmbeddingIncompatibleError, RetrievalError, RetrievalFailedError
from backend.schemas.ingestion import SourceType
from backend.schemas.retrieval import (
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    EmbeddingIdentity,
    SimilarityMetric,
)

from conftest import (
    CANDIDATE_SCOPE,
    COMPATIBILITY,
    FORMAT,
    IDENTITY,
    make_chunk,
    make_compatibility,
    make_declared_generator,
    make_metadata,
    make_store,
    make_vector_match,
)


def test_vector_match_validation_and_serialization() -> None:
    match = make_vector_match(score=0.5, rank=2)
    assert match.as_dict() == {
        "chunk_id": match.chunk_id,
        "metadata": match.metadata.as_dict(),
        "score": 0.5,
        "rank": 2,
    }
    assert match.redacted_dict() == match.as_dict()
    assert "Built REST APIs in Python." not in str(match.redacted_dict())
    assert CANDIDATE_SCOPE not in str(match.as_dict())

    with pytest.raises(ValueError, match="chunk_id"):
        make_vector_match(chunk_id="bad")
    with pytest.raises(ValueError, match="chunk_id"):
        make_vector_match(
            chunk_id=match.chunk_id,
            metadata=replace(match.metadata, chunk_id="chk-" + "0" * 16),
        )
    assert make_vector_match(
        metadata=replace(match.metadata, source_type=SourceType.EMPLOYER.value)
    ).metadata.source_type == "employer"
    with pytest.raises(ValueError, match="source_type"):
        make_vector_match(metadata=replace(match.metadata, source_type="job_description"))
    for bad_score in (float("nan"), float("inf"), True, "0.5", 10**400):
        with pytest.raises(ValueError, match="score"):
            make_vector_match(score=bad_score)
    for bad_rank in (0, -1, True):
        with pytest.raises(ValueError, match="rank"):
            make_vector_match(rank=bad_rank)
    with pytest.raises(Exception):
        match.rank = 3  # type: ignore[misc]


def test_runtime_protocol_conformance() -> None:
    store = make_store()
    assert isinstance(store, ChunkVectorStore)
    assert isinstance(store, ChunkResolver)
    assert isinstance(make_declared_generator(), EmbeddingProfileProvider)

    class _PartialStore:
        compatibility = COMPATIBILITY

    assert not isinstance(_PartialStore(), ChunkVectorStore)
    assert not isinstance(_PartialStore(), ChunkResolver)


def test_validate_store_compatibility_complete_and_incomplete() -> None:
    generator = make_declared_generator()
    store = make_store()
    assert validate_store_compatibility(generator, store) == store.compatibility

    class _IncompleteStore:
        compatibility = EmbeddingCompatibility(embedding=IDENTITY)

    with pytest.raises(EmbeddingIncompatibleError) as exc:
        validate_store_compatibility(generator, _IncompleteStore())  # type: ignore[arg-type]
    assert "stub-profile" not in str(exc.value)
    assert "passage: " not in str(exc.value)

    # An incomplete profile must fail closed without exposing descriptor values.
    class _IncompleteProfile:
        @property
        def profile(self):
            return make_compatibility(metric=None)  # type: ignore[arg-type]

    with pytest.raises(EmbeddingIncompatibleError):
        validate_store_compatibility(_IncompleteProfile(), store)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field_name", "override"),
    [
        ("model_id", {"embedding": EmbeddingIdentity("other", "rev-1", 4)}),
        ("revision", {"embedding": EmbeddingIdentity("stub-encoder", "rev-2", 4)}),
        ("dimension", {"embedding": EmbeddingIdentity("stub-encoder", "rev-1", 8)}),
        ("query_prefix", {"formatting": EmbeddingFormatSpec("Q: ", "passage: ", 256)}),
        ("document_prefix", {"formatting": EmbeddingFormatSpec("query: ", "P: ", 256)}),
        ("max_tokens", {"formatting": EmbeddingFormatSpec("query: ", "passage: ", 512)}),
        ("l2_normalized", {"l2_normalized": False}),
        ("metric", {"metric": SimilarityMetric.DOT_NORMALIZED}),
    ],
)
def test_store_compatibility_checks_all_eight_fields(
    field_name: str, override: dict[str, object]
) -> None:
    generator = make_declared_generator()
    base: dict[str, object] = {
        "embedding": IDENTITY,
        "formatting": FORMAT,
        "l2_normalized": True,
        "metric": SimilarityMetric.COSINE,
    }
    base.update(override)
    store = InMemoryChunkVectorStore(EmbeddingCompatibility(**base))  # type: ignore[arg-type]
    with pytest.raises(EmbeddingIncompatibleError) as exc:
        validate_store_compatibility(generator, store)
    assert field_name not in str(exc.value)
    assert "stub-encoder" not in str(exc.value)


def test_ensure_deterministic_hits_and_error_translation() -> None:
    first = make_vector_match(score=0.9, rank=1)
    second = make_vector_match(
        chunk=make_chunk("Led migrations.", chunk_index=1), score=0.7, rank=2
    )
    assert ensure_deterministic_hits((first, second), top_k=2) == (first, second)

    with pytest.raises(ValueError, match="exceeds top_k"):
        ensure_deterministic_hits((first, second), top_k=1)
    with pytest.raises(ValueError, match="sequential"):
        ensure_deterministic_hits((replace(first, rank=2),), top_k=2)
    with pytest.raises(ValueError, match="duplicate"):
        ensure_deterministic_hits(
            (first, replace(second, chunk_id=first.chunk_id, metadata=first.metadata)),
            top_k=2,
        )
    with pytest.raises(ValueError, match="non-increasing"):
        ensure_deterministic_hits((first, replace(second, score=0.95)), top_k=2)
    low_tie = make_vector_match(chunk=make_chunk("Tie.", chunk_index=1), score=0.9, rank=2)
    with pytest.raises(ValueError, match="ascending chunk_id"):
        ensure_deterministic_hits((first, low_tie), top_k=2)
    with pytest.raises(ValueError, match="top_k"):
        ensure_deterministic_hits((), top_k=0)

    existing = RetrievalFailedError()
    assert translate_store_error(existing) is existing
    translated = translate_store_error(RuntimeError("private CV text secret"))
    assert isinstance(translated, RetrievalError)
    assert translated.info.message == "The vector search operation failed."
    assert "private CV text" not in str(translated)
