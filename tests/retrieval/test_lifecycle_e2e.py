"""End-to-end two-candidate CV lifecycle tests using synthetic documents."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from backend.ingestion.config import EmbeddingConfig
from backend.ingestion.embeddings import (
    EmbeddingProfileConfig,
    build_embedding_generator,
)
from backend.ingestion.errors import ErrorCode, IngestionError
from backend.rag import ChunkRetriever, delete_cv_document, index_cv_document
from backend.rag.adapters.in_memory import InMemoryChunkVectorStore
from backend.rag.errors import RetrievalErrorCode, RetrievalFailedError
from backend.schemas.ingestion import DocumentFormat, EmbeddingIdentity
from backend.schemas.retrieval import (
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    RetrievalQuery,
    SimilarityMetric,
)

from tests.ingestion.conftest import make_pdf, request_for

from conftest import CANDIDATE_SCOPE, DeterministicEncoder, make_scope

PREFIXED_FORMAT = EmbeddingFormatSpec(
    query_prefix="query: ", document_prefix="passage: ", max_tokens=256
)
IDENTITY = EmbeddingIdentity("stub-encoder", "rev-1", 4)
QUERY_TEXT = "Find Python REST experience."
_A_ORIGINAL_MARKER = "A_ORIGINAL_MARKER"
_A_REVISED_MARKER = "A_REVISED_MARKER"
_B_MARKER = "B_CANDIDATE_MARKER"
_SECRET_MARKER = "PRIVATE_CV_TEXT_IN_ENCODER_FAILURE"
PDF_A_ORIGINAL = make_pdf([["Experience", f"{_A_ORIGINAL_MARKER} Built REST services in Python."]])
PDF_A_REVISED = make_pdf([["Experience", f"{_A_REVISED_MARKER} Designed event-driven REST APIs."]])
PDF_B = make_pdf([["Experience", f"{_B_MARKER} Led analytics pipelines."]])


class _FailingEncoder:
    """Encoder double whose exception deliberately carries private text."""

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        raise RuntimeError(f"{_SECRET_MARKER} from {texts[0]}")


def _setup(metric: SimilarityMetric, *, encoder: Any = None):
    generator = build_embedding_generator(
        IDENTITY,
        DeterministicEncoder() if encoder is None else encoder,
        config=EmbeddingConfig(batch_size=2),
        profile_config=EmbeddingProfileConfig(PREFIXED_FORMAT, True, metric),
    )
    compatibility = EmbeddingCompatibility(
        embedding=generator.profile.embedding,
        formatting=generator.profile.formatting,
        l2_normalized=generator.profile.l2_normalized,
        metric=metric,
    )
    store = InMemoryChunkVectorStore(compatibility)
    return generator, store, ChunkRetriever(embedder=generator, store=store)


def _assert_provenance(result: Any, *, expected_scope_token: str) -> None:
    scores = [item.score for item in result.evidence]
    assert [item.rank for item in result.evidence] == list(
        range(1, len(result.evidence) + 1)
    )
    assert scores == sorted(scores, reverse=True)
    for item in result.evidence:
        digest = hashlib.sha256(item.chunk.text.encode("utf-8")).hexdigest()
        assert item.chunk.content_sha256 == digest == item.metadata.content_sha256
        assert item.source_sha256 is None
        assert item.source_reference["document_id"] == item.document_id
        assert item.source_reference["source_blocks"] == list(item.chunk.source_blocks)
        assert item.source_reference["content_sha256"] == digest
    assert expected_scope_token not in str(result.redacted_dict())
    for marker in (_A_ORIGINAL_MARKER, _A_REVISED_MARKER, _B_MARKER):
        assert marker not in str(result.redacted_dict())


@pytest.mark.parametrize("metric", [SimilarityMetric.COSINE, SimilarityMetric.DOT_NORMALIZED])
def test_two_candidate_delete_then_reindex_workflow(metric: SimilarityMetric) -> None:
    generator, store, retriever = _setup(metric)
    scope_a = make_scope()
    scope_b = make_scope(candidate_scope="scope-" + "e" * 32)

    doc_a_original, receipt_a_original = index_cv_document(
        request=request_for(PDF_A_ORIGINAL, DocumentFormat.PDF),
        scope=scope_a,
        embedder=generator,
        store=store,
    )
    index_cv_document(
        request=request_for(PDF_B, DocumentFormat.PDF),
        scope=scope_b,
        embedder=generator,
        store=store,
    )

    original_result = retriever.retrieve(
        RetrievalQuery(text=QUERY_TEXT, scope=scope_a, top_k=10)
    )
    assert _A_ORIGINAL_MARKER in str(original_result.as_dict())
    assert {item.document_id for item in original_result.evidence} == {doc_a_original}
    _assert_provenance(original_result, expected_scope_token=scope_a.candidate_scope or "")

    delete_cv_document(
        scope=scope_a, document_id=doc_a_original, store=store
    )
    doc_a_revised, receipt_a_revised = index_cv_document(
        request=request_for(PDF_A_REVISED, DocumentFormat.PDF),
        scope=scope_a,
        embedder=generator,
        store=store,
    )
    assert doc_a_revised != doc_a_original
    assert receipt_a_revised.document_id == doc_a_revised
    assert set(receipt_a_original.indexed_chunk_ids).isdisjoint(
        receipt_a_revised.indexed_chunk_ids
    )

    revised_result = retriever.retrieve(
        RetrievalQuery(text=QUERY_TEXT, scope=scope_a, top_k=10)
    )
    assert {item.document_id for item in revised_result.evidence} == {doc_a_revised}
    assert _A_REVISED_MARKER in str(revised_result.as_dict())
    assert _A_ORIGINAL_MARKER not in str(revised_result.as_dict())
    assert _B_MARKER not in str(revised_result.as_dict())
    _assert_provenance(revised_result, expected_scope_token=scope_a.candidate_scope or "")

    result_b = retriever.retrieve(
        RetrievalQuery(text=QUERY_TEXT, scope=scope_b, top_k=10)
    )
    assert result_b.evidence
    assert _B_MARKER in str(result_b.as_dict())
    assert _A_ORIGINAL_MARKER not in str(result_b.as_dict())
    assert _A_REVISED_MARKER not in str(result_b.as_dict())
    _assert_provenance(result_b, expected_scope_token=scope_b.candidate_scope or "")


def test_delete_succeeds_and_failed_reindex_leaves_no_original_evidence() -> None:
    generator, store, retriever = _setup(SimilarityMetric.COSINE)
    failing_generator, _, _ = _setup(SimilarityMetric.COSINE, encoder=_FailingEncoder())
    scope_a = make_scope()
    scope_b = make_scope(candidate_scope="scope-" + "e" * 32)

    doc_a, _ = index_cv_document(
        request=request_for(PDF_A_ORIGINAL, DocumentFormat.PDF),
        scope=scope_a,
        embedder=generator,
        store=store,
    )
    index_cv_document(
        request=request_for(PDF_B, DocumentFormat.PDF),
        scope=scope_b,
        embedder=generator,
        store=store,
    )
    delete_cv_document(scope=scope_a, document_id=doc_a, store=store)

    with pytest.raises(IngestionError) as exc:
        index_cv_document(
            request=request_for(PDF_A_REVISED, DocumentFormat.PDF),
            scope=scope_a,
            embedder=failing_generator,
            store=store,
        )
    assert exc.value.info.code == ErrorCode.EMBEDDING_FAILED
    assert _SECRET_MARKER not in str(exc.value)
    assert exc.value.__cause__ is not None

    assert (
        retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope_a, top_k=10)).evidence
        == ()
    )
    result_b = retriever.retrieve(
        RetrievalQuery(text=QUERY_TEXT, scope=scope_b, top_k=10)
    )
    assert result_b.evidence
    assert _B_MARKER in str(result_b.as_dict())
    _assert_provenance(result_b, expected_scope_token=scope_b.candidate_scope or "")
    assert CANDIDATE_SCOPE not in str(result_b.redacted_dict())


class _UpsertFailingStore:
    """Reference adapter wrapper that can fail on upsert with sensitive cause text."""

    def __init__(self, inner: InMemoryChunkVectorStore) -> None:
        self._inner = inner
        self.compatibility = inner.compatibility
        self.fail_upsert = False

    def upsert(self, scope, chunks, vectors, metadata):
        if self.fail_upsert:
            raise RuntimeError(f"{_SECRET_MARKER} from vector sink")
        return self._inner.upsert(scope, chunks, vectors, metadata)

    def delete(self, scope, document_id):
        return self._inner.delete(scope, document_id)

    def search(self, vector, *, scope, top_k, filters=None):
        return self._inner.search(vector, scope=scope, top_k=top_k, filters=filters)

    def resolve(self, chunk_ids, *, scope):
        return self._inner.resolve(chunk_ids, scope=scope)


def test_delete_succeeds_and_failed_store_upsert_leaves_no_original_evidence() -> None:
    generator = build_embedding_generator(
        IDENTITY,
        DeterministicEncoder(),
        config=EmbeddingConfig(batch_size=2),
        profile_config=EmbeddingProfileConfig(
            PREFIXED_FORMAT, True, SimilarityMetric.COSINE
        ),
    )
    compatibility = EmbeddingCompatibility(
        embedding=generator.profile.embedding,
        formatting=generator.profile.formatting,
        l2_normalized=generator.profile.l2_normalized,
        metric=SimilarityMetric.COSINE,
    )
    store = _UpsertFailingStore(InMemoryChunkVectorStore(compatibility))
    retriever = ChunkRetriever(embedder=generator, store=store)
    scope_a = make_scope()
    scope_b = make_scope(candidate_scope="scope-" + "e" * 32)

    doc_a, _ = index_cv_document(
        request=request_for(PDF_A_ORIGINAL, DocumentFormat.PDF),
        scope=scope_a,
        embedder=generator,
        store=store,
    )
    index_cv_document(
        request=request_for(PDF_B, DocumentFormat.PDF),
        scope=scope_b,
        embedder=generator,
        store=store,
    )
    delete_cv_document(scope=scope_a, document_id=doc_a, store=store)
    store.fail_upsert = True

    with pytest.raises(RetrievalFailedError) as exc:
        index_cv_document(
            request=request_for(PDF_A_REVISED, DocumentFormat.PDF),
            scope=scope_a,
            embedder=generator,
            store=store,
        )
    assert exc.value.code == RetrievalErrorCode.RETRIEVAL_FAILED
    assert _SECRET_MARKER not in str(exc.value)
    assert exc.value.__cause__ is not None

    assert (
        retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope_a, top_k=10)).evidence
        == ()
    )
    result_b = retriever.retrieve(
        RetrievalQuery(text=QUERY_TEXT, scope=scope_b, top_k=10)
    )
    assert result_b.evidence
    assert _B_MARKER in str(result_b.as_dict())
    _assert_provenance(result_b, expected_scope_token=scope_b.candidate_scope or "")
