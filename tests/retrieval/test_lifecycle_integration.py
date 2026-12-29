"""Integration tests across index_cv_document, ChunkRetriever, and delete_cv_document."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from backend.ingestion.config import EmbeddingConfig
from backend.ingestion.embeddings import (
    EmbeddingProfileConfig,
    build_embedding_generator,
)
from backend.rag import ChunkRetriever, delete_cv_document, index_cv_document
from backend.rag.adapters.in_memory import InMemoryChunkVectorStore
from backend.rag.errors import RetrievalFailedError
from backend.schemas.ingestion import DocumentFormat, EmbeddingIdentity
from backend.schemas.retrieval import (
    CorpusNamespace,
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    FilterField,
    MetadataCondition,
    RetrievalFilter,
    RetrievalQuery,
    SimilarityMetric,
)

from tests.ingestion.conftest import make_docx, make_pdf, request_for

from conftest import CANDIDATE_SCOPE, DeterministicEncoder, make_scope

PREFIXED_FORMAT = EmbeddingFormatSpec(
    query_prefix="query: ", document_prefix="passage: ", max_tokens=256
)
IDENTITY = EmbeddingIdentity("stub-encoder", "rev-1", 4)
QUERY_TEXT = "Find Python REST experience."
PDF_BYTES = make_pdf([["Experience", "Built REST services in Python."]])
DOCX_BYTES = make_docx(
    [("Skills", "Heading 1"), ("Python REST APIs and PostgreSQL.", None)]
)


class _ScopedSpyStore:
    """Reference adapter wrapper recording exact scope arguments on every call."""

    def __init__(self, inner: InMemoryChunkVectorStore) -> None:
        self._inner = inner
        self.compatibility = inner.compatibility
        self.upsert_scopes: list[CorpusNamespace] = []
        self.delete_calls: list[tuple[CorpusNamespace, str]] = []
        self.search_scopes: list[CorpusNamespace] = []
        self.resolve_scopes: list[CorpusNamespace] = []

    def upsert(self, scope, chunks, vectors, metadata):
        self.upsert_scopes.append(scope)
        return self._inner.upsert(scope, chunks, vectors, metadata)

    def delete(self, scope, document_id):
        self.delete_calls.append((scope, document_id))
        return self._inner.delete(scope, document_id)

    def search(self, vector, *, scope, top_k, filters=None):
        self.search_scopes.append(scope)
        return self._inner.search(vector, scope=scope, top_k=top_k, filters=filters)

    def resolve(self, chunk_ids, *, scope):
        self.resolve_scopes.append(scope)
        return self._inner.resolve(chunk_ids, scope=scope)

    def stored_vector(self, chunk_id: str, *, scope: CorpusNamespace) -> np.ndarray:
        return self._inner.stored_vector(chunk_id, scope=scope)


def _setup() -> tuple[Any, _ScopedSpyStore, ChunkRetriever]:
    encoder = DeterministicEncoder()
    generator = build_embedding_generator(
        IDENTITY,
        encoder,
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
    store = _ScopedSpyStore(InMemoryChunkVectorStore(compatibility))
    return generator, store, ChunkRetriever(embedder=generator, store=store)


def _request(pdf: bool):
    return request_for(
        PDF_BYTES if pdf else DOCX_BYTES,
        DocumentFormat.PDF if pdf else DocumentFormat.DOCX,
    )


@pytest.mark.parametrize("metric", [SimilarityMetric.COSINE, SimilarityMetric.DOT_NORMALIZED])
def test_index_retrieve_delete_chain_across_pdf_docx_and_two_scopes(
    metric: SimilarityMetric,
) -> None:
    generator = build_embedding_generator(
        IDENTITY,
        DeterministicEncoder(),
        config=EmbeddingConfig(batch_size=2),
        profile_config=EmbeddingProfileConfig(PREFIXED_FORMAT, True, metric),
    )
    compatibility = EmbeddingCompatibility(
        embedding=generator.profile.embedding,
        formatting=generator.profile.formatting,
        l2_normalized=generator.profile.l2_normalized,
        metric=metric,
    )
    store = _ScopedSpyStore(InMemoryChunkVectorStore(compatibility))
    retriever = ChunkRetriever(embedder=generator, store=store)
    scope_a = make_scope()
    scope_b = make_scope(candidate_scope="scope-" + "e" * 32)

    doc_a_pdf, receipt_a_pdf = index_cv_document(
        request=_request(pdf=True), scope=scope_a, embedder=generator, store=store
    )
    doc_a_docx, receipt_a_docx = index_cv_document(
        request=_request(pdf=False), scope=scope_a, embedder=generator, store=store
    )
    doc_b_pdf, receipt_b_pdf = index_cv_document(
        request=_request(pdf=True), scope=scope_b, embedder=generator, store=store
    )

    assert store.upsert_scopes == [scope_a, scope_a, scope_b]
    assert {receipt_a_pdf.document_id, receipt_a_docx.document_id} == {doc_a_pdf, doc_a_docx}
    assert receipt_b_pdf.document_id == doc_b_pdf

    result_a = retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope_a, top_k=10))
    result_b = retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope_b, top_k=10))
    assert {item.document_id for item in result_a.evidence} == {doc_a_pdf, doc_a_docx}
    assert {item.document_id for item in result_b.evidence} == {doc_b_pdf}
    assert store.search_scopes == [scope_a, scope_b]
    assert len(store.resolve_scopes) == 2
    assert store.resolve_scopes[0] is scope_a
    assert store.resolve_scopes[1] is scope_b

    filtered = retriever.retrieve(
        RetrievalQuery(
            text=QUERY_TEXT,
            scope=scope_a,
            top_k=10,
            filter=RetrievalFilter(
                (MetadataCondition(FilterField.DOCUMENT_ID, doc_a_pdf),)
            ),
        )
    )
    assert filtered.evidence
    assert all(item.document_id == doc_a_pdf for item in filtered.evidence)

    delete_cv_document(scope=scope_a, document_id=doc_a_pdf, store=store)
    assert store.delete_calls == [(scope_a, doc_a_pdf)]
    assert store.delete_calls[0][0] is scope_a

    remaining_a = retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope_a, top_k=10))
    remaining_b = retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope_b, top_k=10))
    assert {item.document_id for item in remaining_a.evidence} == {doc_a_docx}
    assert {item.document_id for item in remaining_b.evidence} == {doc_b_pdf}

    empty_filtered = retriever.retrieve(
        RetrievalQuery(
            text=QUERY_TEXT,
            scope=scope_a,
            top_k=10,
            filter=RetrievalFilter(
                (MetadataCondition(FilterField.DOCUMENT_ID, doc_a_pdf),)
            ),
        )
    )
    assert empty_filtered.evidence == ()
    with pytest.raises(RetrievalFailedError):
        store.resolve(receipt_a_pdf.indexed_chunk_ids, scope=scope_a)
    with pytest.raises(RetrievalFailedError):
        store.resolve(receipt_a_pdf.indexed_chunk_ids, scope=scope_b)
    assert len(store.resolve(receipt_b_pdf.indexed_chunk_ids, scope=scope_b)) == len(
        receipt_b_pdf.indexed_chunk_ids
    )


def test_exact_scope_is_propagated_to_every_store_operation() -> None:
    generator, store, retriever = _setup()
    scope_a = make_scope()
    scope_b = make_scope(candidate_scope="scope-" + "e" * 32)
    doc_a, _ = index_cv_document(
        request=_request(pdf=True), scope=scope_a, embedder=generator, store=store
    )
    retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope_a, top_k=5))
    delete_cv_document(scope=scope_a, document_id=doc_a, store=store)

    assert all(scope is scope_a for scope in store.upsert_scopes)
    assert all(scope is scope_a for scope in store.search_scopes)
    assert all(scope is scope_a for scope in store.resolve_scopes)
    assert store.delete_calls == [(scope_a, doc_a)]
    assert store.delete_calls[0][0] is scope_a
    redacted = retriever.retrieve(
        RetrievalQuery(text=QUERY_TEXT, scope=scope_b, top_k=5)
    ).redacted_dict()
    assert CANDIDATE_SCOPE not in str(redacted)


def test_delete_with_other_candidates_document_does_not_affect_other_scope() -> None:
    generator, store, retriever = _setup()
    scope_a = make_scope()
    scope_b = make_scope(candidate_scope="scope-" + "e" * 32)
    index_cv_document(
        request=_request(pdf=True), scope=scope_a, embedder=generator, store=store
    )
    doc_b, receipt_b = index_cv_document(
        request=_request(pdf=False), scope=scope_b, embedder=generator, store=store
    )

    # A's scope is valid, but the document belongs to B; deletion is scoped
    # to A's partition and must leave B's document intact.
    delete_cv_document(scope=scope_a, document_id=doc_b, store=store)
    assert store.delete_calls == [(scope_a, doc_b)]
    assert store.delete_calls[0][0] is scope_a

    result_a = retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope_a, top_k=10))
    result_b = retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope_b, top_k=10))
    assert result_a.evidence
    assert all(item.document_id != doc_b for item in result_a.evidence)
    assert {item.document_id for item in result_b.evidence} == {doc_b}
    assert len(store.resolve(receipt_b.indexed_chunk_ids, scope=scope_b)) == len(
        receipt_b.indexed_chunk_ids
    )
