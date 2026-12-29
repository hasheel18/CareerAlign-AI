"""Reusable protocol conformance suite for ``ChunkVectorStore`` implementations.

Each check accepts a factory ``(EmbeddingCompatibility) -> ChunkVectorStore``
so any future adapter can be bound to the same behavioral contract without
duplicating assertions. Checks depend only on the ``ChunkVectorStore`` and
``ChunkResolver`` protocols: no adapter-specific inspection hooks, model
weights, network calls, production database, or persisted artifacts are
involved. Adapter-specific capabilities (such as read-only vector inspection)
are tested separately in adapter-bound test modules.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from backend.rag.adapters.base import ensure_deterministic_hits
from backend.rag.errors import (
    EmbeddingFailedError,
    InvalidFilterError,
    InvalidQueryError,
    InvalidScopeError,
    RetrievalError,
    RetrievalFailedError,
)
from backend.rag.ports import ChunkResolver, ChunkVectorStore
from backend.schemas.ingestion import Chunk, ChunkMetadata, ParserIdentity, SourceType
from backend.schemas.retrieval import (
    MAX_TOP_K,
    CorpusNamespace,
    CorpusScope,
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    EmbeddingIdentity,
    FilterField,
    MetadataCondition,
    RetrievalFilter,
    SimilarityMetric,
)

StoreFactory = Callable[[EmbeddingCompatibility], Any]

_DIM = 4
_IDENTITY = EmbeddingIdentity("conformance-stub", "rev-1", _DIM)
_FORMAT = EmbeddingFormatSpec(
    query_prefix="query: ", document_prefix="passage: ", max_tokens=256
)
_COSINE = EmbeddingCompatibility(
    embedding=_IDENTITY,
    formatting=_FORMAT,
    l2_normalized=True,
    metric=SimilarityMetric.COSINE,
)
_DOT = EmbeddingCompatibility(
    embedding=_IDENTITY,
    formatting=_FORMAT,
    l2_normalized=True,
    metric=SimilarityMetric.DOT_NORMALIZED,
)
_SCOPE_A = CorpusNamespace(CorpusScope.CV, "scope-" + "a" * 32)
_SCOPE_B = CorpusNamespace(CorpusScope.CV, "scope-" + "b" * 32)
_DOC_A = "doc-" + "a" * 32
_DOC_B = "doc-" + "b" * 32
_PARSER = ParserIdentity("conformance-parser", "1.0.0")
_UNIT_QUERY = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _chunk(
    text: str,
    *,
    document_id: str = _DOC_A,
    chunk_index: int = 0,
    section: str = "Experience",
) -> Chunk:
    return Chunk(
        document_id=document_id,
        source_type=SourceType.CV,
        chunk_index=chunk_index,
        text=text,
        source_blocks=(f"{document_id}:b{chunk_index:04d}",),
        section=section,
    )


def _metadata(chunk: Chunk) -> ChunkMetadata:
    return chunk.to_metadata(_PARSER)


def _batch(
    *,
    vectors: np.ndarray | None = None,
    sections: tuple[str, str] = ("Experience", "Skills"),
) -> tuple[tuple[Chunk, ...], np.ndarray, tuple[ChunkMetadata, ...]]:
    if vectors is None:
        vectors = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    chunks = tuple(
        _chunk(f"Evidence {index}.", chunk_index=index, section=section)
        for index, section in enumerate(sections)
    )
    metadata = tuple(_metadata(chunk) for chunk in chunks)
    return chunks, vectors, metadata


def _invalid_scopes() -> tuple[Any, ...]:
    tampered = CorpusNamespace(CorpusScope.CV, "scope-" + "c" * 32)
    object.__setattr__(tampered, "candidate_scope", None)
    return (
        None,
        "scope-" + "a" * 32,
        CorpusNamespace(CorpusScope.EMPLOYER, None),
        CorpusNamespace(CorpusScope.JOB_DESCRIPTION, None),
        tampered,
    )


def complete_compatibility(factory: StoreFactory) -> None:
    """A store requires a complete compatibility descriptor and exposes the ports."""
    with pytest.raises(ValueError, match="complete"):
        factory(EmbeddingCompatibility(embedding=_IDENTITY))
    with pytest.raises(ValueError, match="complete"):
        factory("bad")  # type: ignore[arg-type]
    store = factory(_COSINE)
    assert isinstance(store, ChunkVectorStore)
    assert isinstance(store, ChunkResolver)
    assert store.compatibility == _COSINE


def atomic_batch_upsert(factory: StoreFactory) -> None:
    """Rejected batches preserve existing records and insert no partial rows."""
    baseline_vectors = np.array(
        [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64
    )
    baseline_chunks, _, baseline_metadata = _batch(
        vectors=baseline_vectors,
        sections=("Baseline Experience", "Baseline Skills"),
    )
    baseline_ids = tuple(chunk.chunk_id for chunk in baseline_chunks)

    base_chunks, base_vectors, base_metadata = _batch()

    mutations: list[tuple[tuple, np.ndarray, tuple]] = []

    mutations.append((base_chunks, base_vectors[:1], base_metadata))
    mutations.append((base_chunks, base_vectors, base_metadata[:1]))

    duplicate = _chunk("Other text.", chunk_index=1)
    duplicate_meta = _metadata(duplicate)
    object.__setattr__(duplicate, "chunk_id", base_chunks[0].chunk_id)
    object.__setattr__(duplicate_meta, "chunk_id", base_chunks[0].chunk_id)
    mutations.append(
        ((base_chunks[0], duplicate), base_vectors, (base_metadata[0], duplicate_meta))
    )

    foreign = _chunk("Foreign.", document_id=_DOC_B, chunk_index=1)
    mutations.append(
        ((base_chunks[0], foreign), base_vectors, (base_metadata[0], _metadata(foreign)))
    )
    mutations.append(
        (base_chunks, base_vectors, (base_metadata[0], replace(base_metadata[1], chunk_id="chk-" + "0" * 16)))
    )
    mutations.append(
        (base_chunks, base_vectors, (base_metadata[0], replace(base_metadata[1], document_id=_DOC_B)))
    )

    altered = _chunk("Altered text.", chunk_index=1)
    object.__setattr__(altered, "content_sha256", "0" * 64)
    mutations.append(
        ((base_chunks[0], altered), base_vectors, (base_metadata[0], _metadata(altered)))
    )
    mutations.append(
        (
            base_chunks,
            np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64),
            base_metadata,
        )
    )
    mutations.append(
        (
            base_chunks,
            np.array([[1.0, 0.0, 0.0, 0.0], [0.0, np.nan, 0.0, 0.0]], dtype=np.float64),
            base_metadata,
        )
    )
    mutations.append(
        (base_chunks, np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64), base_metadata)
    )

    for chunks, vectors, metadata in mutations:
        store = factory(_COSINE)
        receipt_a = store.upsert(_SCOPE_A, baseline_chunks, baseline_vectors, baseline_metadata)
        receipt_b = store.upsert(_SCOPE_B, baseline_chunks, baseline_vectors, baseline_metadata)
        assert receipt_a.indexed_chunk_ids == baseline_ids
        assert receipt_b.indexed_chunk_ids == baseline_ids
        baseline_hits_a = store.search(_UNIT_QUERY, scope=_SCOPE_A, top_k=MAX_TOP_K)
        baseline_hits_b = store.search(_UNIT_QUERY, scope=_SCOPE_B, top_k=MAX_TOP_K)
        assert {hit.chunk_id for hit in baseline_hits_a} == set(baseline_ids)
        assert {hit.chunk_id for hit in baseline_hits_b} == set(baseline_ids)

        with pytest.raises(RetrievalError) as exc:
            store.upsert(_SCOPE_A, chunks, vectors, metadata)
        assert "private CV text" not in str(exc.value)
        # Exact hits equality verifies both baseline preservation and that no
        # partial records from the rejected batch were inserted.
        assert store.search(_UNIT_QUERY, scope=_SCOPE_A, top_k=MAX_TOP_K) == baseline_hits_a
        assert store.search(_UNIT_QUERY, scope=_SCOPE_B, top_k=MAX_TOP_K) == baseline_hits_b
        assert store.resolve(baseline_ids, scope=_SCOPE_A) == baseline_chunks
        assert store.resolve(baseline_ids, scope=_SCOPE_B) == baseline_chunks


def namespace_partitioning(factory: StoreFactory) -> None:
    """Upsert, search, resolve, and delete are partitioned by candidate scope."""
    store = factory(_COSINE)
    chunks, vectors, metadata = _batch()
    receipt = store.upsert(_SCOPE_A, chunks, vectors, metadata)
    assert receipt.indexed_chunk_ids == tuple(chunk.chunk_id for chunk in chunks)

    assert len(store.search(vectors[0], scope=_SCOPE_A, top_k=5)) == 2
    assert store.search(vectors[0], scope=_SCOPE_B, top_k=5) == ()
    with pytest.raises(RetrievalFailedError):
        store.resolve((chunks[0].chunk_id,), scope=_SCOPE_B)

    for invalid in _invalid_scopes():
        with pytest.raises(InvalidScopeError):
            store.upsert(invalid, chunks, vectors, metadata)
        with pytest.raises(InvalidScopeError):
            store.search(vectors[0], scope=invalid, top_k=5)
        with pytest.raises(InvalidScopeError):
            store.resolve((chunks[0].chunk_id,), scope=invalid)
        with pytest.raises(InvalidScopeError):
            store.delete(invalid, _DOC_A)

    store.upsert(_SCOPE_B, chunks, vectors, metadata)
    assert len(store.search(vectors[0], scope=_SCOPE_B, top_k=5)) == 2


def allow_listed_filters(factory: StoreFactory) -> None:
    """Only allow-listed scalar metadata conditions are accepted."""
    store = factory(_COSINE)
    chunks, _, metadata = _batch()
    store.upsert(_SCOPE_A, chunks, np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]), metadata)
    query = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)

    for field, value in (
        (FilterField.DOCUMENT_ID, _DOC_A),
        (FilterField.SOURCE_TYPE, "cv"),
        (FilterField.SECTION, "Experience"),
        (FilterField.CHUNK_INDEX, 1),
    ):
        condition = MetadataCondition(field, value)
        hits = store.search(
            query, scope=_SCOPE_A, top_k=5, filters=RetrievalFilter((condition,))
        )
        assert hits
        assert all(
            condition.as_dict()["value"] == hit.metadata.as_dict()[field.value]
            for hit in hits
        )

    conjunction = RetrievalFilter(
        (
            MetadataCondition(FilterField.SECTION, "Skills"),
            MetadataCondition(FilterField.CHUNK_INDEX, 1),
        )
    )
    assert [hit.chunk_id for hit in store.search(query, scope=_SCOPE_A, top_k=5, filters=conjunction)] == [
        chunks[1].chunk_id
    ]
    missing = RetrievalFilter((MetadataCondition(FilterField.SECTION, "Missing"),))
    assert store.search(query, scope=_SCOPE_A, top_k=5, filters=missing) == ()
    # Both chunks share the same vector and tie by ascending chunk_id, so an
    # unfiltered top_k=1 returns chunks[0]. Filtering must be applied before
    # the limit for the second-ranked chunk to be returned.
    assert [
        hit.chunk_id for hit in store.search(query, scope=_SCOPE_A, top_k=1)
    ] == [chunks[0].chunk_id]
    second_only = RetrievalFilter((MetadataCondition(FilterField.CHUNK_INDEX, 1),))
    assert [
        hit.chunk_id
        for hit in store.search(query, scope=_SCOPE_A, top_k=1, filters=second_only)
    ] == [chunks[1].chunk_id]
    with pytest.raises(InvalidFilterError):
        store.search(query, scope=_SCOPE_A, top_k=5, filters="bad")


def cosine_metric(factory: StoreFactory) -> None:
    """Cosine scoring normalizes vectors during comparison."""
    store = factory(_COSINE)
    vectors = np.array([[3.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]], dtype=np.float64)
    chunks, _, metadata = _batch(vectors=vectors)
    store.upsert(_SCOPE_A, chunks, vectors, metadata)

    hits = store.search(np.array([5.0, 0.0, 0.0, 0.0]), scope=_SCOPE_A, top_k=2)
    assert [hit.chunk_id for hit in hits] == [chunks[0].chunk_id, chunks[1].chunk_id]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(0.0)
    with pytest.raises(EmbeddingFailedError):
        store.search(np.zeros(_DIM), scope=_SCOPE_A, top_k=2)


def dot_normalized_metric(factory: StoreFactory) -> None:
    """Dot-normalized scoring requires genuine unit vectors on both sides."""
    store = factory(_DOT)
    chunks, _, metadata = _batch()
    with pytest.raises(EmbeddingFailedError):
        store.upsert(
            _SCOPE_A,
            chunks,
            np.array([[3.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64),
            metadata,
        )
    assert store.search(_UNIT_QUERY, scope=_SCOPE_A, top_k=2) == ()

    vectors = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    store.upsert(_SCOPE_A, chunks, vectors, metadata)
    hits = store.search(_UNIT_QUERY, scope=_SCOPE_A, top_k=2)
    assert [hit.score for hit in hits] == pytest.approx([1.0, 0.0])
    with pytest.raises(EmbeddingFailedError):
        store.search(np.array([2.0, 0.0, 0.0, 0.0]), scope=_SCOPE_A, top_k=2)


def deterministic_ties_and_top_k(factory: StoreFactory) -> None:
    """Ties break by ascending chunk_id and rankings are deterministic."""
    store = factory(_COSINE)
    vectors = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    chunks, _, metadata = _batch(vectors=vectors)
    store.upsert(_SCOPE_A, chunks, vectors, metadata)

    hits = store.search(_UNIT_QUERY, scope=_SCOPE_A, top_k=2)
    assert ensure_deterministic_hits(hits, top_k=2) == hits
    assert [hit.rank for hit in hits] == [1, 2]
    assert [hit.chunk_id for hit in hits] == sorted(chunk.chunk_id for chunk in chunks)
    assert hits[0].score == pytest.approx(hits[1].score)
    assert len(store.search(_UNIT_QUERY, scope=_SCOPE_A, top_k=1)) == 1
    with pytest.raises(InvalidQueryError):
        store.search(_UNIT_QUERY, scope=_SCOPE_A, top_k=0)
    with pytest.raises(InvalidQueryError):
        store.search(_UNIT_QUERY, scope=_SCOPE_A, top_k=MAX_TOP_K + 1)


def scoped_delete(factory: StoreFactory) -> None:
    """Deletion removes one document in one scope and is idempotent."""
    store = factory(_COSINE)
    chunks, vectors, metadata = _batch()
    other = _chunk("Other document.", document_id=_DOC_B, chunk_index=0)
    other_vectors = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float64)

    store.upsert(_SCOPE_A, chunks, vectors, metadata)
    store.upsert(_SCOPE_A, (other,), other_vectors, (_metadata(other),))
    store.upsert(_SCOPE_B, chunks, vectors, metadata)

    store.delete(_SCOPE_A, _DOC_A)
    assert [hit.chunk_id for hit in store.search(vectors[0], scope=_SCOPE_A, top_k=5)] == [
        other.chunk_id
    ]
    assert len(store.search(vectors[0], scope=_SCOPE_B, top_k=5)) == 2

    store.delete(_SCOPE_B, _DOC_A)
    assert store.search(vectors[0], scope=_SCOPE_B, top_k=5) == ()
    store.delete(_SCOPE_B, _DOC_A)
    with pytest.raises(InvalidQueryError):
        store.delete(_SCOPE_A, "bad-id")


def fail_closed_resolution(factory: StoreFactory) -> None:
    """Resolution fails closed on gaps, duplicates, and cross-scope requests."""
    store = factory(_COSINE)
    chunks, vectors, metadata = _batch()
    store.upsert(_SCOPE_A, chunks, vectors, metadata)

    assert store.resolve((chunks[1].chunk_id, chunks[0].chunk_id), scope=_SCOPE_A) == (
        chunks[1],
        chunks[0],
    )
    with pytest.raises(RetrievalError):
        store.resolve((chunks[0].chunk_id, "chk-" + "0" * 16), scope=_SCOPE_A)
    with pytest.raises(RetrievalError):
        store.resolve((chunks[0].chunk_id, chunks[0].chunk_id), scope=_SCOPE_A)
    with pytest.raises(RetrievalError):
        store.resolve((chunks[0].chunk_id,), scope=_SCOPE_B)


CONFORMANCE_CHECKS: tuple[tuple[str, Callable[[StoreFactory], None]], ...] = (
    ("complete_compatibility", complete_compatibility),
    ("atomic_batch_upsert", atomic_batch_upsert),
    ("namespace_partitioning", namespace_partitioning),
    ("allow_listed_filters", allow_listed_filters),
    ("cosine_metric", cosine_metric),
    ("dot_normalized_metric", dot_normalized_metric),
    ("deterministic_ties_and_top_k", deterministic_ties_and_top_k),
    ("scoped_delete", scoped_delete),
    ("fail_closed_resolution", fail_closed_resolution),
)


def assert_store_conformance(factory: StoreFactory) -> None:
    """Run every conformance check against one factory."""
    for _, check in CONFORMANCE_CHECKS:
        check(factory)
