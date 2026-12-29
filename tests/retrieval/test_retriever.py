"""Unit tests for the query-side ChunkRetriever service."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from backend.rag import ChunkRetriever
from backend.rag.errors import (
    EmbeddingFailedError,
    EmbeddingIncompatibleError,
    EvidenceIntegrityError,
    InvalidQueryError,
    RetrievalErrorCode,
    RetrievalFailedError,
    RetrievalNotConfiguredError,
)
from backend.schemas.ingestion import EmbeddingIdentity
from backend.schemas.retrieval import (
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    EmbeddingProfile,
    FilterField,
    MetadataCondition,
    RetrievalFilter,
    SimilarityMetric,
    VectorMatch,
)

from conftest import (
    CANDIDATE_SCOPE,
    COMPATIBILITY,
    FORMAT,
    IDENTITY,
    make_chunk,
    make_metadata,
    make_query,
    make_scope,
    make_store,
    make_vector_match,
)


DEFAULT_PROFILE = EmbeddingProfile(
    embedding=IDENTITY,
    formatting=FORMAT,
    l2_normalized=True,
    metric=SimilarityMetric.COSINE,
)
FIRST_CHUNK = make_chunk("First evidence.", chunk_index=0)
SECOND_CHUNK = make_chunk("Second evidence.", chunk_index=1)
FIRST_METADATA = make_metadata(FIRST_CHUNK)
SECOND_METADATA = make_metadata(SECOND_CHUNK)


class StubEmbedder:
    """Deterministic generator satisfying both embedding protocols."""

    def __init__(self, *, profile=None, override=None, fail=False) -> None:
        self.identity = IDENTITY
        self.profile = DEFAULT_PROFILE if profile is None else profile
        self._override = override
        self._fail = fail
        self.calls: list[tuple[tuple[str, ...], str]] = []

    def embed(self, texts: Sequence[str], *, role: str) -> np.ndarray:
        self.calls.append((tuple(texts), role))
        if self._fail:
            raise RuntimeError("private query text leaked from encoder")
        if self._override is not None:
            return self._override
        return np.array([[1.0, 0.0, 0.0, 0.0]] * len(texts), dtype=np.float64)


class StubStore:
    """In-memory store double with injectable hits and failures."""

    def __init__(
        self,
        *,
        compatibility: EmbeddingCompatibility = COMPATIBILITY,
        hits: tuple[VectorMatch, ...] = (),
        chunks: tuple = (),
        search_error: Exception | None = None,
        resolve_error: Exception | None = None,
    ) -> None:
        self.compatibility = compatibility
        self._hits = hits
        self._chunks = chunks
        self._search_error = search_error
        self._resolve_error = resolve_error
        self.search_calls: list[dict[str, Any]] = []
        self.resolve_calls: list[dict[str, Any]] = []

    def upsert(self, scope, chunks, vectors, metadata):
        raise NotImplementedError

    def delete(self, scope, document_id):
        raise NotImplementedError

    def search(self, vector, *, scope, top_k, filters=None):
        self.search_calls.append(
            {"vector": vector, "scope": scope, "top_k": top_k, "filters": filters}
        )
        if self._search_error is not None:
            raise self._search_error
        return self._hits

    def resolve(self, chunk_ids, *, scope):
        self.resolve_calls.append({"chunk_ids": tuple(chunk_ids), "scope": scope})
        if self._resolve_error is not None:
            raise self._resolve_error
        return self._chunks


def _retriever(**store_kwargs: Any) -> tuple[ChunkRetriever, StubEmbedder, StubStore]:
    embedder = StubEmbedder()
    store = StubStore(**store_kwargs)
    return ChunkRetriever(embedder=embedder, store=store), embedder, store


def _hit_pair() -> tuple[VectorMatch, VectorMatch]:
    return (
        make_vector_match(chunk=FIRST_CHUNK, score=0.9, rank=1),
        make_vector_match(chunk=SECOND_CHUNK, score=0.7, rank=2),
    )


def test_missing_or_invalid_capabilities_fail_fast() -> None:
    store = make_store()
    generator = StubEmbedder()
    with pytest.raises(RetrievalNotConfiguredError) as exc:
        ChunkRetriever(embedder=object(), store=store)
    assert exc.value.code == RetrievalErrorCode.EMBEDDING_NOT_CONFIGURED

    class _IdentityOnlyEmbedder:
        identity = IDENTITY

        def embed(self, texts, *, role):
            return np.ones((len(texts), 4))

    with pytest.raises(RetrievalNotConfiguredError):
        ChunkRetriever(embedder=_IdentityOnlyEmbedder(), store=store)
    with pytest.raises(RetrievalNotConfiguredError) as exc:
        ChunkRetriever(embedder=generator, store=object())
    assert exc.value.code == RetrievalErrorCode.STORE_NOT_CONFIGURED
    with pytest.raises(RetrievalNotConfiguredError) as exc:
        ChunkRetriever(embedder=generator, store=store, resolver=object())
    assert exc.value.code == RetrievalErrorCode.STORE_NOT_CONFIGURED
    assert isinstance(ChunkRetriever(embedder=generator, store=store), ChunkRetriever)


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
def test_all_eight_incompatibilities_fail_before_embedding_or_search(
    field_name: str, override: dict[str, object]
) -> None:
    base: dict[str, object] = {
        "embedding": IDENTITY,
        "formatting": FORMAT,
        "l2_normalized": True,
        "metric": SimilarityMetric.COSINE,
    }
    base.update(override)
    embedder = StubEmbedder(profile=COMPATIBILITY)
    store = StubStore(compatibility=EmbeddingCompatibility(**base))  # type: ignore[arg-type]
    retriever = ChunkRetriever(embedder=embedder, store=store)
    with pytest.raises(EmbeddingIncompatibleError) as exc:
        retriever.retrieve(make_query())
    assert field_name not in str(exc.value)
    assert embedder.calls == []
    assert store.search_calls == []


def test_incomplete_profile_fails_before_embedding_or_search() -> None:
    embedder = StubEmbedder(profile=EmbeddingCompatibility(embedding=IDENTITY))
    store = StubStore()
    retriever = ChunkRetriever(embedder=embedder, store=store)
    with pytest.raises(EmbeddingIncompatibleError):
        retriever.retrieve(make_query())
    assert embedder.calls == []
    assert store.search_calls == []


def test_query_role_prefix_and_vector_validation() -> None:
    retriever, embedder, store = _retriever()
    with pytest.raises(InvalidQueryError):
        retriever.retrieve("not-a-query")  # type: ignore[arg-type]

    retriever.retrieve(make_query(text="Find Python REST experience."))
    assert embedder.calls == [(("Find Python REST experience.",), "query")]
    assert store.search_calls[0]["vector"].shape == (4,)

    for bad in (
        np.ones(4),
        np.ones((1, 3)),
        np.array([[np.nan, 0.0, 0.0, 0.0]]),
        np.ones((0, 4)),
    ):
        failing = StubEmbedder(override=bad)
        with pytest.raises(EmbeddingFailedError):
            ChunkRetriever(embedder=failing, store=StubStore()).retrieve(make_query())

    with pytest.raises(EmbeddingFailedError) as exc:
        ChunkRetriever(embedder=StubEmbedder(fail=True), store=StubStore()).retrieve(
            make_query(text="private query text")
        )
    assert "private query text" not in str(exc.value)


def test_store_and_resolver_exception_sanitization() -> None:
    retriever, _, store = _retriever(
        search_error=RuntimeError("backend private query text " + CANDIDATE_SCOPE)
    )
    with pytest.raises(RetrievalFailedError) as exc:
        retriever.retrieve(make_query())
    assert "private query text" not in str(exc.value)
    assert CANDIDATE_SCOPE not in str(exc.value)

    first, _ = _hit_pair()
    retriever, _, store = _retriever(
        hits=(first,),
        chunks=(FIRST_CHUNK,),
        resolve_error=RuntimeError("backend secret chunk text"),
    )
    with pytest.raises(RetrievalFailedError) as exc:
        retriever.retrieve(make_query())
    assert "secret chunk text" not in str(exc.value)


def test_evidence_matching_by_chunk_id_violations_and_order() -> None:
    first, second = _hit_pair()
    # Reversed resolution order must still produce search-order evidence.
    retriever, _, store = _retriever(
        hits=(first, second), chunks=(SECOND_CHUNK, FIRST_CHUNK)
    )
    result = retriever.retrieve(make_query(top_k=2))
    assert [item.chunk_id for item in result.evidence] == [first.chunk_id, second.chunk_id]
    assert [item.rank for item in result.evidence] == [1, 2]
    assert [item.score for item in result.evidence] == [0.9, 0.7]

    bad_resolutions = (
        (FIRST_CHUNK, FIRST_CHUNK),  # duplicate
        (FIRST_CHUNK,),  # missing
        (FIRST_CHUNK, SECOND_CHUNK, make_chunk("Unexpected.", chunk_index=2)),  # unexpected
        (FIRST_CHUNK, "not-a-chunk"),  # invalid type
    )
    for chunks in bad_resolutions:
        retriever, _, _ = _retriever(hits=(first, second), chunks=chunks)
        with pytest.raises(EvidenceIntegrityError):
            retriever.retrieve(make_query(top_k=2))

    corrupted = replace(FIRST_CHUNK)
    object.__setattr__(corrupted, "content_sha256", "0" * 64)
    retriever, _, _ = _retriever(hits=(first,), chunks=(corrupted,))
    with pytest.raises(EvidenceIntegrityError):
        retriever.retrieve(make_query())

    corrupted_metadata = replace(FIRST_METADATA, content_sha256="0" * 64)
    bad_hit = make_vector_match(chunk=FIRST_CHUNK, metadata=corrupted_metadata)
    retriever, _, _ = _retriever(hits=(bad_hit,), chunks=(FIRST_CHUNK,))
    with pytest.raises(EvidenceIntegrityError):
        retriever.retrieve(make_query())


def test_empty_search_returns_valid_empty_result() -> None:
    retriever, embedder, store = _retriever()
    result = retriever.retrieve(make_query())
    assert result.evidence == ()
    assert result.compatibility == COMPATIBILITY
    assert result.redacted_dict()["evidence"] == []
    assert CANDIDATE_SCOPE not in str(result.redacted_dict())
    assert len(embedder.calls) == 1
    assert len(store.resolve_calls) == 0


def test_invalid_hit_ordering_and_tie_handling() -> None:
    first, second = _hit_pair()
    bad_hits = (
        (replace(second, rank=2),),  # non-sequential rank
        (first, replace(second, chunk_id=first.chunk_id, metadata=FIRST_METADATA)),  # duplicate ID
        (first, replace(second, score=0.95)),  # increasing score
    )
    wrong_tie = tuple(
        make_vector_match(chunk=chunk, score=0.8, rank=position)
        for position, chunk in enumerate(
            sorted(
                (FIRST_CHUNK, SECOND_CHUNK),
                key=lambda item: item.chunk_id,
                reverse=True,
            ),
            start=1,
        )
    )
    bad_hits = bad_hits + (wrong_tie,)
    for hits in bad_hits:
        retriever, _, _ = _retriever(hits=hits)
        with pytest.raises(RetrievalFailedError):
            retriever.retrieve(make_query(top_k=2))

    tied_first = make_vector_match(chunk=FIRST_CHUNK, score=0.8, rank=1)
    tied_second = make_vector_match(chunk=SECOND_CHUNK, score=0.8, rank=2)
    ordered = sorted((tied_first, tied_second), key=lambda item: item.chunk_id)
    retriever, _, _ = _retriever(hits=tuple(ordered), chunks=(SECOND_CHUNK, FIRST_CHUNK))
    result = retriever.retrieve(make_query(top_k=2))
    assert [item.chunk_id for item in result.evidence] == [item.chunk_id for item in ordered]


def test_scope_and_filter_forwarded_unchanged() -> None:
    first, _ = _hit_pair()
    retriever, _, store = _retriever(hits=(first,), chunks=(FIRST_CHUNK,))
    scope = make_scope()
    condition = MetadataCondition(FilterField.SECTION, "Experience")
    filters = RetrievalFilter((condition,))
    query = make_query(scope=scope, filter=filters, top_k=3)

    result = retriever.retrieve(query)
    assert store.search_calls[0]["scope"] is scope
    assert store.search_calls[0]["filters"] is filters
    assert store.search_calls[0]["top_k"] == 3
    assert store.resolve_calls[0]["scope"] is scope
    assert store.resolve_calls[0]["chunk_ids"] == (first.chunk_id,)
    assert result.scope is scope
    assert result.filter is filters
