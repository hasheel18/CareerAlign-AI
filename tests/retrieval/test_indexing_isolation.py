"""Group 5 tests for index-time candidate namespace binding and isolation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import hashlib
import numpy as np
import pytest

from backend.ingestion.config import EmbeddingConfig
from backend.ingestion.embeddings import (
    EmbeddingProfileConfig,
    build_embedding_generator,
)
from backend.ingestion.pipeline import DocumentIngestor
from backend.rag import ChunkRetriever, index_cv_document
from backend.rag.adapters.in_memory import InMemoryChunkVectorStore
from backend.rag.errors import (
    EmbeddingIncompatibleError,
    EvidenceIntegrityError,
    InvalidQueryError,
    InvalidScopeError,
    RetrievalErrorCode,
    RetrievalFailedError,
    RetrievalNotConfiguredError,
)
from backend.schemas.ingestion import DocumentFormat, EmbeddingIdentity, IndexingReceipt
from backend.schemas.retrieval import (
    CANDIDATE_SCOPE_PATTERN,
    CorpusNamespace,
    CorpusScope,
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    EmbeddingProfile,
    FilterField,
    MetadataCondition,
    RetrievalFilter,
    RetrievalQuery,
    SimilarityMetric,
)

from tests.ingestion.conftest import make_docx, make_pdf, request_for

from conftest import (
    CANDIDATE_SCOPE,
    COMPATIBILITY,
    FORMAT,
    IDENTITY,
    DeterministicEncoder,
    make_scope,
)

PREFIXED_FORMAT = EmbeddingFormatSpec(
    query_prefix="query: ", document_prefix="passage: ", max_tokens=256
)
PDF_BYTES = make_pdf(
    [["Experience", "Built REST services in Python."]]
)
DOCX_BYTES = make_docx(
    [
        ("Skills", "Heading 1"),
        ("Python REST APIs.", None),
    ]
)
QUERY_TEXT = "python experience"


class StubEmbedder:
    """Generator double satisfying both embedding protocols."""

    def __init__(self, *, profile: EmbeddingProfile | None = None, fail: bool = False) -> None:
        self.identity = IDENTITY
        self.profile = (
            EmbeddingProfile(
                embedding=IDENTITY,
                formatting=FORMAT,
                l2_normalized=True,
                metric=SimilarityMetric.COSINE,
            )
            if profile is None
            else profile
        )
        self._fail = fail
        self.calls: list[tuple[tuple[str, ...], str]] = []

    def embed(self, texts: Sequence[str], *, role: str) -> np.ndarray:
        self.calls.append((tuple(texts), role))
        if self._fail:
            raise RuntimeError("private document text in encoder exception")
        return np.array([[1.0, 0.0, 0.0, 0.0]] * len(texts), dtype=np.float64)


class StubStore:
    """Store double recording exact scope arguments and configurable receipts."""

    def __init__(
        self,
        *,
        compatibility: EmbeddingCompatibility = COMPATIBILITY,
        receipt_override: Any = None,
    ) -> None:
        self.compatibility = compatibility
        self._receipt_override = receipt_override
        self.upsert_calls: list[tuple[Any, Any, Any, Any]] = []

    def upsert(self, scope, chunks, vectors, metadata):
        self.upsert_calls.append((scope, chunks, vectors, metadata))
        if self._receipt_override == "invalid_type":
            return "not-a-receipt"
        receipt = IndexingReceipt(
            document_id=chunks[0].document_id,
            indexed_chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
            embedding=self.compatibility.embedding,
        )
        if self._receipt_override == "bad_document_id":
            return replace(receipt, document_id="doc-" + "0" * 32)
        if self._receipt_override == "bad_chunk_ids":
            return replace(receipt, indexed_chunk_ids=())
        if self._receipt_override == "bad_embedding":
            return replace(
                receipt,
                embedding=EmbeddingIdentity("other", "rev-1", receipt.embedding.dimension),
            )
        return receipt

    def delete(self, scope, document_id):
        raise NotImplementedError

    def search(self, vector, *, scope, top_k, filters=None):
        raise NotImplementedError

    def resolve(self, chunk_ids, *, scope):
        raise NotImplementedError


def _setup():
    generator = build_embedding_generator(
        IDENTITY,
        DeterministicEncoder(),
        config=EmbeddingConfig(batch_size=2),
        profile_config=EmbeddingProfileConfig(
            PREFIXED_FORMAT, True, SimilarityMetric.COSINE
        ),
    )
    store = InMemoryChunkVectorStore(
        EmbeddingCompatibility(
            embedding=generator.profile.embedding,
            formatting=generator.profile.formatting,
            l2_normalized=True,
            metric=SimilarityMetric.COSINE,
        )
    )
    return generator, store, ChunkRetriever(embedder=generator, store=store)


def _request(pdf: bool = True) -> Any:
    return request_for(
        PDF_BYTES if pdf else DOCX_BYTES,
        DocumentFormat.PDF if pdf else DocumentFormat.DOCX,
    )


@pytest.mark.parametrize(
    "case",
    ["none", "string", "cv_none", "employer", "job_description", "uppercase", "blank"],
)
def test_index_cv_document_rejects_invalid_scope_before_embedding(case: str) -> None:
    valid_scopes: dict[str, Any] = {
        "none": None,
        "string": "scope-" + "a" * 32,
        "employer": CorpusNamespace(CorpusScope.EMPLOYER, None),
        "job_description": CorpusNamespace(CorpusScope.JOB_DESCRIPTION, None),
    }
    scope = valid_scopes.get(case)
    if case in {"cv_none", "uppercase", "blank"}:
        scope = make_scope()
        object.__setattr__(
            scope,
            "candidate_scope",
            None if case == "cv_none" else ("scope-" + "A" * 32 if case == "uppercase" else ""),
        )
    embedder = StubEmbedder()
    store = StubStore()
    with pytest.raises(InvalidScopeError):
        index_cv_document(
            request=_request(),
            scope=scope,
            embedder=embedder,
            store=store,
        )
    assert embedder.calls == []
    assert store.upsert_calls == []


def test_tampered_cv_namespace_scope_fails_closed() -> None:
    scope = make_scope()
    object.__setattr__(scope, "candidate_scope", None)
    assert isinstance(scope, CorpusNamespace)
    assert scope.is_implemented is True

    embedder = StubEmbedder()
    store = StubStore()
    with pytest.raises(InvalidScopeError):
        index_cv_document(
            request=_request(), scope=scope, embedder=embedder, store=store
        )
    assert embedder.calls == []

    adapter = InMemoryChunkVectorStore(COMPATIBILITY)
    vector = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(InvalidScopeError):
        adapter.search(vector, scope=scope, top_k=5)
    with pytest.raises(InvalidScopeError):
        adapter.resolve(("chk-" + "0" * 16,), scope=scope)
    with pytest.raises(InvalidScopeError):
        adapter.delete(scope, "doc-" + "a" * 32)
    with pytest.raises(InvalidScopeError):
        adapter.stored_vector("chk-" + "0" * 16, scope=scope)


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
def test_index_cv_document_validates_eight_compatibility_fields_before_embedding(
    field_name: str, override: dict[str, Any]
) -> None:
    base: dict[str, Any] = {
        "embedding": IDENTITY,
        "formatting": FORMAT,
        "l2_normalized": True,
        "metric": SimilarityMetric.COSINE,
    }
    base.update(override)
    embedder = StubEmbedder()
    store = StubStore(compatibility=EmbeddingCompatibility(**base))
    with pytest.raises(EmbeddingIncompatibleError) as exc:
        index_cv_document(
            request=_request(),
            scope=make_scope(),
            embedder=embedder,
            store=store,
        )
    assert field_name not in str(exc.value)
    assert embedder.calls == []
    assert store.upsert_calls == []


def test_index_cv_document_requires_complete_profile_and_capabilities() -> None:
    incomplete = StubEmbedder(
        profile=EmbeddingProfile(embedding=IDENTITY, formatting=FORMAT)
    )
    with pytest.raises(EmbeddingIncompatibleError):
        index_cv_document(
            request=_request(), scope=make_scope(), embedder=incomplete, store=StubStore()
        )
    assert incomplete.calls == []

    with pytest.raises(RetrievalNotConfiguredError) as exc:
        index_cv_document(
            request=_request(),
            scope=make_scope(),
            embedder=object(),
            store=StubStore(),
        )
    assert exc.value.code == RetrievalErrorCode.EMBEDDING_NOT_CONFIGURED
    with pytest.raises(RetrievalNotConfiguredError) as exc:
        index_cv_document(
            request=_request(),
            scope=make_scope(),
            embedder=StubEmbedder(),
            store=object(),
        )
    assert exc.value.code == RetrievalErrorCode.STORE_NOT_CONFIGURED
    with pytest.raises(InvalidQueryError):
        index_cv_document(
            request="not-a-request",  # type: ignore[arg-type]
            scope=make_scope(),
            embedder=StubEmbedder(),
            store=StubStore(),
        )


@pytest.mark.parametrize(
    "receipt_override",
    ["bad_document_id", "bad_chunk_ids", "bad_embedding", "invalid_type"],
)
def test_index_cv_document_rejects_invalid_receipts(receipt_override: str) -> None:
    store = StubStore(receipt_override=receipt_override)
    with pytest.raises(EvidenceIntegrityError):
        index_cv_document(
            request=_request(),
            scope=make_scope(),
            embedder=StubEmbedder(),
            store=store,
        )
    assert len(store.upsert_calls) == 1
    assert store.upsert_calls[0][0] is not None
    assert CANDIDATE_SCOPE_PATTERN.fullmatch(store.upsert_calls[0][0].candidate_scope or "")


def test_two_candidates_with_overlapping_content_are_isolated() -> None:
    generator, store, retriever = _setup()
    scope_a = make_scope()
    scope_b = make_scope(candidate_scope="scope-" + "e" * 32)

    doc_a, receipt_a = index_cv_document(
        request=_request(), scope=scope_a, embedder=generator, store=store
    )
    doc_b, receipt_b = index_cv_document(
        request=_request(), scope=scope_b, embedder=generator, store=store
    )
    assert doc_a != doc_b
    assert receipt_a.document_id == doc_a
    assert receipt_b.document_id == doc_b
    assert receipt_a.embedding == generator.profile.embedding

    result_a = retriever.retrieve(
        RetrievalQuery(text=QUERY_TEXT, scope=scope_a, top_k=10)
    )
    result_b = retriever.retrieve(
        RetrievalQuery(text=QUERY_TEXT, scope=scope_b, top_k=10)
    )
    assert result_a.evidence and result_b.evidence
    assert {item.document_id for item in result_a.evidence} == {doc_a}
    assert {item.document_id for item in result_b.evidence} == {doc_b}
    assert set(receipt_a.indexed_chunk_ids).isdisjoint(receipt_b.indexed_chunk_ids)

    for result, receipt in ((result_a, receipt_a), (result_b, receipt_b)):
        assert [item.rank for item in result.evidence] == list(
            range(1, len(result.evidence) + 1)
        )
        assert all(item.chunk_id in receipt.indexed_chunk_ids for item in result.evidence)
        assert all(
            hashlib.sha256(item.chunk.text.encode("utf-8")).hexdigest()
            == item.chunk.content_sha256
            == item.metadata.content_sha256
            for item in result.evidence
        )

    with pytest.raises(RetrievalFailedError):
        store.resolve(receipt_a.indexed_chunk_ids, scope=scope_b)
    store.delete(scope_b, doc_a)
    assert (
        retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope_a, top_k=10)).evidence
        == result_a.evidence
    )


def test_mismatched_namespace_cannot_contaminate_original_scope() -> None:
    generator, store, retriever = _setup()
    scope_a = make_scope()
    scope_b = make_scope(candidate_scope="scope-" + "e" * 32)
    doc_a, receipt_a = index_cv_document(
        request=_request(), scope=scope_a, embedder=generator, store=store
    )
    embedded_a = DocumentIngestor(embedder=generator).ingest_embedded(_request())
    assert embedded_a.document_id != doc_a

    # Content identical to A's chunks indexed under B cannot appear in A's scope.
    store.upsert(
        scope_b,
        embedded_a.chunks,
        embedded_a.vectors,
        embedded_a.metadata,
    )
    result_a = retriever.retrieve(
        RetrievalQuery(text=QUERY_TEXT, scope=scope_a, top_k=10)
    )
    assert {item.document_id for item in result_a.evidence} == {doc_a}
    store.delete(scope_b, doc_a)
    assert (
        retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope_a, top_k=10)).evidence
        == result_a.evidence
    )
    assert len(store.resolve(receipt_a.indexed_chunk_ids, scope=scope_a)) == len(
        receipt_a.indexed_chunk_ids
    )


def test_missing_invalid_scope_filters_and_empty_results() -> None:
    generator, store, retriever = _setup()
    scope = make_scope()
    doc_id, receipt = index_cv_document(
        request=_request(pdf=False), scope=scope, embedder=generator, store=store
    )
    vector = generator.embed((QUERY_TEXT,), role="query")

    with pytest.raises(InvalidScopeError):
        store.search(vector, scope=None, top_k=5)  # type: ignore[arg-type]
    missing_scope = make_scope()
    object.__setattr__(missing_scope, "candidate_scope", None)
    with pytest.raises(InvalidScopeError):
        store.resolve(receipt.indexed_chunk_ids, scope=missing_scope)

    filtered = retriever.retrieve(
        RetrievalQuery(
            text=QUERY_TEXT,
            scope=scope,
            top_k=10,
            filter=RetrievalFilter((MetadataCondition(FilterField.DOCUMENT_ID, doc_id),)),
        )
    )
    assert filtered.evidence
    empty = retriever.retrieve(
        RetrievalQuery(
            text=QUERY_TEXT,
            scope=scope,
            top_k=10,
            filter=RetrievalFilter(
                (MetadataCondition(FilterField.DOCUMENT_ID, "doc-" + "0" * 32),)
            ),
        )
    )
    assert empty.evidence == ()
    other_scope = make_scope(candidate_scope="scope-" + "f" * 32)
    assert (
        retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=other_scope, top_k=10)).evidence
        == ()
    )


def test_pdf_and_docx_two_candidate_e2e_sanitized() -> None:
    generator, store, retriever = _setup()
    scope_a = make_scope()
    scope_b = make_scope(candidate_scope="scope-" + "e" * 32)

    indexed: dict[str, tuple[str, IndexingReceipt]] = {}
    for label, pdf, scope in (
        ("a_pdf", True, scope_a),
        ("a_docx", False, scope_a),
        ("b_pdf", True, scope_b),
        ("b_docx", False, scope_b),
    ):
        indexed[label] = index_cv_document(
            request=_request(pdf=pdf), scope=scope, embedder=generator, store=store
        )

    checks: dict[str, Any] = {}
    for label, scope, expected_docs in (
        ("a", scope_a, {indexed["a_pdf"][0], indexed["a_docx"][0]}),
        ("b", scope_b, {indexed["b_pdf"][0], indexed["b_docx"][0]}),
    ):
        result = retriever.retrieve(
            RetrievalQuery(text=QUERY_TEXT, scope=scope, top_k=10)
        )
        scores = [item.score for item in result.evidence]
        checks[label] = {
            "evidence_count": len(result.evidence),
            "ranks_sequential": [item.rank for item in result.evidence]
            == list(range(1, len(result.evidence) + 1)),
            "scores_non_increasing": scores == sorted(scores, reverse=True),
            "all_docs_in_scope": {item.document_id for item in result.evidence}
            <= expected_docs,
            "sha256_integrity": all(
                hashlib.sha256(item.chunk.text.encode("utf-8")).hexdigest()
                == item.chunk.content_sha256
                == item.metadata.content_sha256
                for item in result.evidence
            ),
            "no_scope_leak": scope.candidate_scope not in str(result.redacted_dict()),
            "no_text_leak": QUERY_TEXT not in str(result.redacted_dict()),
        }
    assert all(check["evidence_count"] > 0 for check in checks.values())
    assert all(
        check["ranks_sequential"]
        and check["scores_non_increasing"]
        and check["all_docs_in_scope"]
        and check["sha256_integrity"]
        and check["no_scope_leak"]
        and check["no_text_leak"]
        for check in checks.values()
    )
