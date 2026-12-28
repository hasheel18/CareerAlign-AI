"""Contract tests for the in-memory reference vector-store adapter."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from backend.rag.adapters.in_memory import NORM_TOLERANCE, InMemoryChunkVectorStore
from backend.rag.errors import (
    EmbeddingFailedError,
    EmbeddingIncompatibleError,
    EvidenceIntegrityError,
    InvalidFilterError,
    InvalidQueryError,
    InvalidScopeError,
    RetrievalFailedError,
)
from backend.schemas.retrieval import (
    CorpusNamespace,
    CorpusScope,
    EmbeddingCompatibility,
    FilterField,
    MetadataCondition,
    RetrievalFilter,
    SimilarityMetric,
)

from conftest import (
    CANDIDATE_SCOPE,
    DOC_ID,
    IDENTITY,
    OTHER_DOC_ID,
    PARSER,
    make_chunk,
    make_scope,
    make_store,
)


def _batch(
    *,
    document_id: str = DOC_ID,
    vectors: np.ndarray | None = None,
    sections: tuple[str | None, ...] = ("Experience", "Skills"),
) -> tuple[tuple, np.ndarray, tuple]:
    if vectors is None:
        vectors = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    chunks = tuple(
        make_chunk(
            f"Evidence {index}.",
            document_id=document_id,
            chunk_index=index,
            source_blocks=(f"{document_id}:b{index:04d}",),
            section=section,
        )
        for index, section in enumerate(sections)
    )
    metadata = tuple(chunk.to_metadata(PARSER) for chunk in chunks)
    return chunks, vectors, metadata


def test_store_requires_complete_compatibility() -> None:
    with pytest.raises(ValueError, match="complete"):
        InMemoryChunkVectorStore(EmbeddingCompatibility(embedding=IDENTITY))
    with pytest.raises(ValueError, match="complete"):
        InMemoryChunkVectorStore("bad")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "mutation",
    [
        "count_mismatch",
        "duplicate_chunk_id",
        "mixed_document_ownership",
        "metadata_id_mismatch",
        "metadata_document_mismatch",
        "bad_content_sha256",
        "zero_norm",
        "non_finite",
        "wrong_dimension",
    ],
)
def test_invalid_upsert_batch_never_partially_mutates(mutation: str) -> None:
    store = make_store()
    scope = make_scope()
    chunks, vectors, metadata = _batch()
    if mutation == "count_mismatch":
        vectors = vectors[:1]
    elif mutation == "duplicate_chunk_id":
        other = make_chunk("Other text.", document_id=DOC_ID, chunk_index=1)
        other_metadata = other.to_metadata(PARSER)
        object.__setattr__(other, "chunk_id", chunks[0].chunk_id)
        object.__setattr__(other_metadata, "chunk_id", chunks[0].chunk_id)
        chunks = (chunks[0], other)
        metadata = (metadata[0], other_metadata)
    elif mutation == "mixed_document_ownership":
        other = make_chunk(
            "Other.",
            document_id=OTHER_DOC_ID,
            chunk_index=1,
            source_blocks=(f"{OTHER_DOC_ID}:b0001",),
        )
        chunks = (chunks[0], other)
        metadata = (metadata[0], other.to_metadata(PARSER))
    elif mutation == "metadata_id_mismatch":
        metadata = (metadata[0], replace(metadata[1], chunk_id="chk-" + "0" * 16))
    elif mutation == "metadata_document_mismatch":
        metadata = (metadata[0], replace(metadata[1], document_id=OTHER_DOC_ID))
    elif mutation == "bad_content_sha256":
        other = make_chunk("Altered text.", document_id=DOC_ID, chunk_index=1)
        object.__setattr__(other, "content_sha256", "0" * 64)
        chunks = (chunks[0], other)
        metadata = (metadata[0], other.to_metadata(PARSER))
    elif mutation == "zero_norm":
        vectors = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    elif mutation == "non_finite":
        vectors = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, np.nan, 0.0, 0.0]])
    elif mutation == "wrong_dimension":
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]])

    with pytest.raises((EvidenceIntegrityError, EmbeddingFailedError, RetrievalFailedError)):
        store.upsert(scope, chunks, vectors, metadata)
    assert store.search(np.array([1.0, 0.0, 0.0, 0.0]), scope=scope, top_k=5) == ()


def test_namespace_partitioning_and_scope_validation() -> None:
    store = make_store()
    scope_a = make_scope()
    scope_b = make_scope(candidate_scope="scope-" + "e" * 32)
    chunks, vectors, metadata = _batch()
    receipt = store.upsert(scope_a, chunks, vectors, metadata)
    assert receipt.document_id == DOC_ID
    assert receipt.indexed_chunk_ids == tuple(chunk.chunk_id for chunk in chunks)
    assert receipt.embedding == IDENTITY

    assert len(store.search(vectors[0], scope=scope_a, top_k=5)) == 2
    assert store.search(vectors[0], scope=scope_b, top_k=5) == ()
    with pytest.raises(RetrievalFailedError):
        store.resolve((chunks[0].chunk_id,), scope=scope_b)

    store.upsert(scope_b, chunks, vectors, metadata)
    assert len(store.search(vectors[0], scope=scope_b, top_k=5)) == 2

    with pytest.raises(ValueError, match="candidate_scope"):
        CorpusNamespace(CorpusScope.CV, None)
    for invalid in (
        None,
        make_scope(CorpusScope.EMPLOYER, None),
        make_scope(CorpusScope.JOB_DESCRIPTION, None),
        "scope-" + "f" * 32,
    ):
        with pytest.raises(InvalidScopeError):
            store.search(vectors[0], scope=invalid, top_k=5)  # type: ignore[arg-type]


def test_allow_listed_metadata_filters() -> None:
    store = make_store()
    scope = make_scope()
    chunks, vectors, metadata = _batch(sections=("Experience", "Skills"))
    store.upsert(scope, chunks, vectors, metadata)
    query = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)

    for field_name, value in (
        (FilterField.DOCUMENT_ID, DOC_ID),
        (FilterField.SOURCE_TYPE, "cv"),
        (FilterField.SECTION, "Experience"),
        (FilterField.CHUNK_INDEX, 1),
    ):
        condition = MetadataCondition(field_name, value)
        hits = store.search(query, scope=scope, top_k=5, filters=RetrievalFilter((condition,)))
        assert hits and all(condition.as_dict()["value"] == hit.metadata.as_dict()[field_name.value] for hit in hits)

    conjunction = RetrievalFilter(
        (
            MetadataCondition(FilterField.SECTION, "Skills"),
            MetadataCondition(FilterField.CHUNK_INDEX, 1),
        )
    )
    hits = store.search(query, scope=scope, top_k=5, filters=conjunction)
    assert [hit.chunk_id for hit in hits] == [chunks[1].chunk_id]

    assert store.search(
        query, scope=scope, top_k=5, filters=RetrievalFilter((MetadataCondition(FilterField.SECTION, "Missing"),))
    ) == ()
    with pytest.raises(InvalidFilterError):
        store.search(query, scope=scope, top_k=5, filters="bad")  # type: ignore[arg-type]


def test_cosine_metric_normalizes_during_comparison() -> None:
    store = make_store(metric=SimilarityMetric.COSINE)
    scope = make_scope()
    vectors = np.array([[3.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]])
    chunks, _, metadata = _batch(vectors=vectors)
    store.upsert(scope, chunks, vectors, metadata)

    hits = store.search(np.array([5.0, 0.0, 0.0, 0.0]), scope=scope, top_k=2)
    assert [hit.chunk_id for hit in hits] == [chunks[0].chunk_id, chunks[1].chunk_id]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(0.0)
    assert np.allclose(store.stored_vector(chunks[0].chunk_id, scope=scope), vectors[0])

    with pytest.raises(EmbeddingFailedError):
        store.search(np.array([0.0, 0.0, 0.0, 0.0]), scope=scope, top_k=2)


def test_dot_normalized_metric_requires_normalized_vectors() -> None:
    store = make_store(l2_normalized=True, metric=SimilarityMetric.DOT_NORMALIZED)
    scope = make_scope()
    chunks, metadata = _batch()[0], _batch()[2]
    with pytest.raises(EmbeddingFailedError):
        store.upsert(scope, chunks, np.array([[3.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]), metadata)
    assert store.search(np.array([1.0, 0.0, 0.0, 0.0]), scope=scope, top_k=2) == ()

    vectors = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    store.upsert(scope, chunks, vectors, metadata)
    hits = store.search(np.array([1.0, 0.0, 0.0, 0.0]), scope=scope, top_k=2)
    assert [hit.score for hit in hits] == pytest.approx([1.0, 0.0])
    with pytest.raises(EmbeddingFailedError):
        store.search(np.array([2.0, 0.0, 0.0, 0.0]), scope=scope, top_k=2)
    # The documented tolerance admits near-unit vectors.
    near_unit = np.array([1.0 + NORM_TOLERANCE / 2, 0.0, 0.0, 0.0])
    assert len(store.search(near_unit, scope=scope, top_k=2)) == 2


def test_deterministic_ordering_ties_and_top_k() -> None:
    store = make_store()
    scope = make_scope()
    chunks, vectors, metadata = _batch(
        vectors=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    )
    store.upsert(scope, chunks, vectors, metadata)
    query = np.array([1.0, 0.0, 0.0, 0.0])
    hits = store.search(query, scope=scope, top_k=2)
    assert [hit.rank for hit in hits] == [1, 2]
    assert [hit.chunk_id for hit in hits] == sorted(chunk.chunk_id for chunk in chunks)
    assert [hit.score for hit in hits] == pytest.approx([1.0, 1.0])
    assert len(store.search(query, scope=scope, top_k=1)) == 1
    with pytest.raises(InvalidQueryError):
        store.search(query, scope=scope, top_k=0)


def test_delete_scoped_by_document_and_namespace() -> None:
    store = make_store()
    scope_a = make_scope()
    scope_b = make_scope(candidate_scope="scope-" + "e" * 32)
    chunks, vectors, metadata = _batch()
    other_doc = make_chunk(
        "Other doc.",
        document_id=OTHER_DOC_ID,
        chunk_index=0,
        source_blocks=(f"{OTHER_DOC_ID}:b0000",),
    )
    other_metadata = other_doc.to_metadata(PARSER)

    store.upsert(scope_a, chunks, vectors, metadata)
    store.upsert(scope_a, (other_doc,), np.array([[0.0, 0.0, 1.0, 0.0]]), (other_metadata,))
    store.upsert(scope_b, chunks, vectors, metadata)

    store.delete(scope_a, DOC_ID)
    assert [hit.chunk_id for hit in store.search(vectors[0], scope=scope_a, top_k=5)] == [
        other_doc.chunk_id
    ]
    assert len(store.search(vectors[0], scope=scope_b, top_k=5)) == 2
    store.delete(scope_b, DOC_ID)
    assert store.search(vectors[0], scope=scope_b, top_k=5) == ()
    store.delete(scope_b, DOC_ID)  # idempotent no-op
    with pytest.raises(InvalidQueryError):
        store.delete(scope_b, "bad-id")


def test_resolve_fails_closed_and_stored_vector_is_read_only() -> None:
    store = make_store()
    scope = make_scope()
    other_scope = make_scope(candidate_scope="scope-" + "e" * 32)
    chunks, vectors, metadata = _batch()
    store.upsert(scope, chunks, vectors, metadata)

    assert store.resolve((chunks[1].chunk_id, chunks[0].chunk_id), scope=scope) == (
        chunks[1],
        chunks[0],
    )
    with pytest.raises(RetrievalFailedError):
        store.resolve((chunks[0].chunk_id, "chk-" + "0" * 16), scope=scope)
    with pytest.raises(EvidenceIntegrityError):
        store.resolve((chunks[0].chunk_id, chunks[0].chunk_id), scope=scope)
    with pytest.raises(RetrievalFailedError):
        store.resolve((chunks[0].chunk_id,), scope=other_scope)

    exposed = store.stored_vector(chunks[0].chunk_id, scope=scope)
    assert not exposed.flags.writeable
    with pytest.raises(ValueError):
        exposed[0] = 99.0
    assert np.allclose(store.stored_vector(chunks[0].chunk_id, scope=scope), vectors[0])
