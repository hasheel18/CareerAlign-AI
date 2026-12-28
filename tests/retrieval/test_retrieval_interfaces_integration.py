"""Working integration tests across Phases 6, Group 2, and Group 3 contracts."""

from __future__ import annotations

import numpy as np
import pytest

from backend.ingestion.config import EmbeddingConfig
from backend.ingestion.embeddings import (
    EmbeddingProfileConfig,
    build_embedding_generator,
)
from backend.ingestion.pipeline import DocumentIngestor
from backend.rag import validate_store_compatibility
from backend.rag.adapters.in_memory import InMemoryChunkVectorStore
from backend.rag.errors import EmbeddingIncompatibleError, RetrievalFailedError
from backend.schemas.ingestion import DocumentFormat
from backend.schemas.retrieval import (
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    RetrievalResult,
    RetrievedEvidence,
    SimilarityMetric,
)
from tests.ingestion.conftest import make_pdf, request_for

from conftest import (
    CANDIDATE_SCOPE,
    IDENTITY,
    DeterministicEncoder,
    make_scope,
)

PREFIXED_FORMAT = EmbeddingFormatSpec(
    query_prefix="query: ", document_prefix="passage: ", max_tokens=256
)
PDF_BYTES = make_pdf(
    [["Experience", "Built REST services in Python.", "Led database migrations."]]
)
QUERY_TEXT = "Find Python REST experience."


def _generator(metric: SimilarityMetric, *, formatting=PREFIXED_FORMAT, encoder=None):
    return build_embedding_generator(
        IDENTITY,
        DeterministicEncoder() if encoder is None else encoder,
        config=EmbeddingConfig(batch_size=2),
        profile_config=EmbeddingProfileConfig(formatting, True, metric),
    )


def _store_from_profile(
    profile, *, formatting=PREFIXED_FORMAT, metric=SimilarityMetric.COSINE
):
    return InMemoryChunkVectorStore(
        EmbeddingCompatibility(
            embedding=profile.embedding,
            formatting=formatting if formatting is not None else profile.formatting,
            l2_normalized=profile.l2_normalized,
            metric=metric,
        )
    )


@pytest.mark.parametrize("metric", [SimilarityMetric.COSINE, SimilarityMetric.DOT_NORMALIZED])
def test_ingest_to_retrieved_result_chain(metric: SimilarityMetric) -> None:
    encoder = DeterministicEncoder()
    generator = _generator(metric, encoder=encoder)
    store = _store_from_profile(generator.profile, metric=metric)
    scope = make_scope()
    assert validate_store_compatibility(generator, store) == store.compatibility

    embedded = DocumentIngestor(embedder=generator).ingest_embedded(
        request_for(PDF_BYTES, DocumentFormat.PDF)
    )
    receipt = store.upsert(scope, embedded.chunks, embedded.vectors, embedded.metadata)
    assert receipt.document_id == embedded.document_id
    assert receipt.embedding == generator.identity
    assert receipt.indexed_chunk_ids == tuple(chunk.chunk_id for chunk in embedded.chunks)
    assert all(
        batch and all(text.startswith("passage: ") for text in batch)
        for batch in encoder.batches
    )
    for chunk in embedded.chunks:
        vector = store.stored_vector(chunk.chunk_id, scope=scope)
        assert not vector.flags.writeable
        assert np.allclose(np.linalg.norm(vector), 1.0)

    query_vector = generator.embed((QUERY_TEXT,), role="query")
    assert encoder.batches[-1] == ("query: " + QUERY_TEXT,)
    assert np.allclose(np.linalg.norm(query_vector), 1.0)
    assert not query_vector.flags.writeable

    hits = store.search(query_vector, scope=scope, top_k=10)
    assert hits
    assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))
    resolved = store.resolve([hit.chunk_id for hit in hits], scope=scope)
    by_id = {chunk.chunk_id: chunk for chunk in resolved}
    assert len(by_id) == len(resolved) == len(hits)
    assert set(by_id) == {hit.chunk_id for hit in hits}

    # Preserve the original search ordering when hydrating evidence.
    evidence = tuple(
        RetrievedEvidence(
            chunk=by_id[hit.chunk_id],
            metadata=hit.metadata,
            score=hit.score,
            rank=hit.rank,
            corpus=scope.corpus,
        )
        for hit in hits
    )
    result = RetrievalResult(
        scope=scope,
        compatibility=store.compatibility,
        filter=None,
        top_k=10,
        evidence=evidence,
    )
    assert [item.chunk_id for item in result.evidence] == [hit.chunk_id for hit in hits]
    assert all(item.source_reference["document_id"] == embedded.document_id for item in result.evidence)
    assert "Built REST services in Python." in str(result.as_dict())
    assert "Built REST services in Python." not in str(result.redacted_dict())
    assert CANDIDATE_SCOPE not in str(result.redacted_dict())


def test_incompatible_generator_profile_fails_closed() -> None:
    store = _store_from_profile(_generator(SimilarityMetric.COSINE).profile)
    bad_prefix = _generator(
        SimilarityMetric.COSINE,
        formatting=EmbeddingFormatSpec("Q: ", "passage: ", 256),
    )
    with pytest.raises(EmbeddingIncompatibleError) as exc:
        validate_store_compatibility(bad_prefix, store)
    assert "Q: " not in str(exc.value)
    assert "stub-encoder" not in str(exc.value)

    dot_generator = _generator(SimilarityMetric.DOT_NORMALIZED)
    dot_store = _store_from_profile(
        dot_generator.profile, metric=SimilarityMetric.DOT_NORMALIZED
    )
    with pytest.raises(EmbeddingIncompatibleError):
        validate_store_compatibility(dot_generator, store)
    assert validate_store_compatibility(dot_generator, dot_store) == dot_store.compatibility


def test_namespace_isolation_in_end_to_end_chain() -> None:
    generator = _generator(SimilarityMetric.DOT_NORMALIZED)
    store = _store_from_profile(generator.profile, metric=SimilarityMetric.DOT_NORMALIZED)
    scope_a = make_scope()
    scope_b = make_scope(candidate_scope="scope-" + "e" * 32)
    embedded = DocumentIngestor(embedder=generator).ingest_embedded(
        request_for(PDF_BYTES, DocumentFormat.PDF)
    )
    store.upsert(scope_a, embedded.chunks, embedded.vectors, embedded.metadata)

    query_vector = generator.embed((QUERY_TEXT,), role="query")
    assert store.search(query_vector, scope=scope_b, top_k=10) == ()
    with pytest.raises(RetrievalFailedError):
        store.resolve((embedded.chunks[0].chunk_id,), scope=scope_b)
    store.delete(scope_b, embedded.document_id)
    assert len(store.search(query_vector, scope=scope_a, top_k=10)) == len(embedded.chunks)
