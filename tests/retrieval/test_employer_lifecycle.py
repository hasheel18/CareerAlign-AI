"""Group 3B tests for employer indexing, deletion, and cross-corpus isolation."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from backend.ingestion.config import EmbeddingConfig  # noqa: E402
from backend.ingestion.embeddings import (  # noqa: E402
    EmbeddingProfileConfig,
    build_embedding_generator,
)
from backend.ingestion.errors import ErrorCode as IngestionErrorCode  # noqa: E402
from backend.ingestion.errors import IngestionError  # noqa: E402
from backend.rag import (  # noqa: E402
    ChunkRetriever,
    delete_cv_document,
    delete_employer_document,
    index_cv_document,
    index_employer_document,
)
from backend.rag.adapters.in_memory import InMemoryChunkVectorStore  # noqa: E402
from backend.rag.errors import (  # noqa: E402
    EmbeddingIncompatibleError,
    EvidenceIntegrityError,
    InvalidQueryError,
    InvalidScopeError,
    RetrievalError,
    RetrievalErrorCode,
    RetrievalFailedError,
    RetrievalNotConfiguredError,
)
from backend.schemas.ingestion import (  # noqa: E402
    DocumentFormat,
    DocumentRequest,
    EmbeddingIdentity,
    SourceType,
)
from backend.schemas.retrieval import (  # noqa: E402
    CorpusNamespace,
    CorpusScope,
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    RetrievalQuery,
    SimilarityMetric,
)

from tests.ingestion.conftest import make_docx, make_pdf  # noqa: E402

from conftest import (  # noqa: E402
    CANDIDATE_SCOPE,
    COMPATIBILITY,
    DOC_ID,
    FORMAT,
    IDENTITY,
    DeterministicEncoder,
    make_scope,
    make_store,
)

EMPLOYER_A = "employer-" + "a" * 32
EMPLOYER_B = "employer-" + "b" * 32
_EMP_SCOPE_A = CorpusNamespace(CorpusScope.EMPLOYER, employer_scope=EMPLOYER_A)
_EMP_SCOPE_B = CorpusNamespace(CorpusScope.EMPLOYER, employer_scope=EMPLOYER_B)
_CV_SCOPE = make_scope()
_QUERY_TEXT = "Find Python REST experience."
_PRIVATE_MARKER = "PRIVATE_EMPLOYER_TEXT_SHOULD_NOT_LEAK_12345"

_EMPLOYER_PDF = make_pdf(
    [["EXPERIENCE", "ENGINEERING_HANDBOOK_MARKER Built REST services in Python."]]
)
_EMPLOYER_DOCX = make_docx(
    [
        ("Culture", "Heading 1"),
        ("DOCX_CULTURE_MARKER Reviewed pull requests.", None),
    ]
)
_CV_PDF = make_pdf([["EXPERIENCE", "CV_ONLY_MARKER Built REST services in Python."]])
_METRICS = (SimilarityMetric.COSINE, SimilarityMetric.DOT_NORMALIZED)


class _SpyStore:
    """Reference adapter wrapper recording exact CorpusNamespace identity per call."""

    def __init__(self, inner: InMemoryChunkVectorStore) -> None:
        self._inner = inner
        self.compatibility = inner.compatibility
        self.upsert_scopes: list[CorpusNamespace] = []
        self.delete_scopes: list[CorpusNamespace] = []
        self.search_scopes: list[CorpusNamespace] = []
        self.resolve_scopes: list[CorpusNamespace] = []
        self.upsert_error: Exception | None = None
        self.delete_error: Exception | None = None
        self.receipt_override: str | None = None

    def upsert(self, scope, chunks, vectors, metadata):
        self.upsert_scopes.append(scope)
        if self.upsert_error is not None:
            raise self.upsert_error
        receipt = self._inner.upsert(scope, chunks, vectors, metadata)
        if self.receipt_override == "bad_document_id":
            return replace(receipt, document_id="doc-" + "0" * 32)
        if self.receipt_override == "bad_chunk_ids":
            return replace(receipt, indexed_chunk_ids=())
        if self.receipt_override == "bad_embedding":
            return replace(
                receipt,
                embedding=EmbeddingIdentity("other", "rev-1", receipt.embedding.dimension),
            )
        if self.receipt_override == "invalid_type":
            return "not-a-receipt"  # type: ignore[return-value]
        return receipt

    def delete(self, scope, document_id):
        self.delete_scopes.append(scope)
        if self.delete_error is not None:
            raise self.delete_error
        return self._inner.delete(scope, document_id)

    def search(self, vector, *, scope, top_k, filters=None):
        self.search_scopes.append(scope)
        return self._inner.search(vector, scope=scope, top_k=top_k, filters=filters)

    def resolve(self, chunk_ids, *, scope):
        self.resolve_scopes.append(scope)
        return self._inner.resolve(chunk_ids, scope=scope)


def _setup(
    metric: SimilarityMetric = SimilarityMetric.COSINE,
) -> tuple[Any, DeterministicEncoder, _SpyStore, ChunkRetriever]:
    """Build a declared stub generator, its encoder, a spied store, and a ChunkRetriever."""
    encoder = DeterministicEncoder()
    generator = build_embedding_generator(
        IDENTITY,
        encoder,
        config=EmbeddingConfig(batch_size=2),
        profile_config=EmbeddingProfileConfig(FORMAT, True, metric),
    )
    store = _SpyStore(
        make_store(
            formatting=FORMAT,
            l2_normalized=True,
            metric=metric,
        )
    )
    return generator, encoder, store, ChunkRetriever(embedder=generator, store=store)


def _request(
    content: bytes,
    document_format: DocumentFormat,
    *,
    source_type: SourceType = SourceType.EMPLOYER,
    candidate_id: str | None = None,
) -> DocumentRequest:
    """Build a synthetic DocumentRequest for either corpus."""
    return DocumentRequest(
        source_type=source_type,
        filename=(
            "sample.pdf" if document_format is DocumentFormat.PDF else "sample.docx"
        ),
        format=document_format,
        content=content,
        candidate_id=candidate_id,
    )


@pytest.mark.parametrize("metric", _METRICS)
def test_employer_pdf_and_docx_index_retrieve_and_delete_workflow(
    metric: SimilarityMetric,
) -> None:
    """Employer PDF/DOCX bytes flow through indexing, retrieval, and deletion."""
    generator, _, store, retriever = _setup(metric)
    pdf_id, pdf_receipt = index_employer_document(
        request=_request(_EMPLOYER_PDF, DocumentFormat.PDF),
        scope=_EMP_SCOPE_A,
        embedder=generator,
        store=store,
    )
    docx_id, docx_receipt = index_employer_document(
        request=_request(_EMPLOYER_DOCX, DocumentFormat.DOCX),
        scope=_EMP_SCOPE_A,
        embedder=generator,
        store=store,
    )
    assert pdf_receipt.document_id == pdf_id
    assert docx_receipt.document_id == docx_id
    assert len(store.upsert_scopes) == 2
    assert all(scope is _EMP_SCOPE_A for scope in store.upsert_scopes)

    result = retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_EMP_SCOPE_A, top_k=10)
    )
    assert {item.document_id for item in result.evidence} == {pdf_id, docx_id}
    assert [item.rank for item in result.evidence] == [1, 2]
    scores = [item.score for item in result.evidence]
    assert scores == sorted(scores, reverse=True)
    for item in result.evidence:
        assert item.corpus is CorpusScope.EMPLOYER
        assert item.metadata.source_type == SourceType.EMPLOYER.value
        assert item.chunk.source_type is SourceType.EMPLOYER
        assert item.source_reference["document_id"] == item.document_id
        assert item.source_reference["content_sha256"] == hashlib.sha256(
            item.chunk.text.encode("utf-8")
        ).hexdigest()
    assert "ENGINEERING_HANDBOOK_MARKER" in str(result.as_dict())
    assert "DOCX_CULTURE_MARKER" in str(result.as_dict())
    assert EMPLOYER_A not in str(result.redacted_dict())
    assert CANDIDATE_SCOPE not in str(result.redacted_dict())
    assert store.search_scopes == [_EMP_SCOPE_A]
    assert store.resolve_scopes == [_EMP_SCOPE_A]

    delete_employer_document(scope=_EMP_SCOPE_A, document_id=pdf_id, store=store)
    assert store.delete_scopes == [_EMP_SCOPE_A]
    assert store.delete_scopes[0] is _EMP_SCOPE_A
    remaining = retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_EMP_SCOPE_A, top_k=10)
    )
    assert {item.document_id for item in remaining.evidence} == {docx_id}
    delete_employer_document(scope=_EMP_SCOPE_A, document_id=docx_id, store=store)
    assert retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_EMP_SCOPE_A, top_k=10)
    ).evidence == ()


def test_source_type_mismatch_and_candidate_id_are_safe() -> None:
    """Wrong source types fail before embedding; candidate_id never sets scope."""
    generator, encoder, store, _ = _setup()
    employer_request = _request(_EMPLOYER_PDF, DocumentFormat.PDF)
    cv_request = _request(_CV_PDF, DocumentFormat.PDF, source_type=SourceType.CV)

    with pytest.raises(InvalidQueryError) as cv_to_employer:
        index_employer_document(
            request=cv_request, scope=_EMP_SCOPE_A, embedder=generator, store=store
        )
    assert cv_to_employer.value.code is RetrievalErrorCode.INVALID_QUERY
    assert encoder.batches == []
    with pytest.raises(InvalidQueryError) as employer_to_cv:
        index_cv_document(
            request=employer_request, scope=_CV_SCOPE, embedder=generator, store=store
        )
    assert employer_to_cv.value.code is RetrievalErrorCode.INVALID_QUERY
    assert encoder.batches == []
    assert store.upsert_scopes == []

    # An opaque candidate_id on an employer request must not influence scope.
    _, receipt = index_employer_document(
        request=_request(
            _EMPLOYER_PDF, DocumentFormat.PDF, candidate_id="candidate-123"
        ),
        scope=_EMP_SCOPE_A,
        embedder=generator,
        store=store,
    )
    assert receipt.document_id.startswith("doc-")
    assert store.upsert_scopes == [_EMP_SCOPE_A]
    assert store.upsert_scopes[0] is _EMP_SCOPE_A
    assert "candidate-123" not in str(receipt.as_dict())


def _invalid_employer_scopes() -> list[Any]:
    tampered = CorpusNamespace(CorpusScope.EMPLOYER, employer_scope=EMPLOYER_A)
    object.__setattr__(tampered, "employer_scope", None)
    cv_dual = make_scope()
    object.__setattr__(cv_dual, "employer_scope", EMPLOYER_A)
    emp_dual = CorpusNamespace(CorpusScope.EMPLOYER, employer_scope=EMPLOYER_A)
    object.__setattr__(emp_dual, "candidate_scope", CANDIDATE_SCOPE)
    return [
        None,
        EMPLOYER_A,
        _CV_SCOPE,
        CorpusNamespace(CorpusScope.EMPLOYER, None),
        CorpusNamespace(CorpusScope.JOB_DESCRIPTION, None),
        tampered,
        cv_dual,
        emp_dual,
    ]


@pytest.mark.parametrize("scope", _invalid_employer_scopes(), ids=[
    "none", "raw_token", "cv_scope", "unscoped_employer", "job_description",
    "tampered_none", "cv_dual_token", "employer_dual_token",
])
def test_invalid_employer_scopes_fail_before_embedding_or_store(scope: Any) -> None:
    """Employer helpers reject invalid or wrong-corpus scopes with zero side effects."""
    generator, _, store, _ = _setup()
    with pytest.raises(InvalidScopeError) as exc:
        index_employer_document(
            request=_request(_EMPLOYER_PDF, DocumentFormat.PDF),
            scope=scope,
            embedder=generator,
            store=store,
        )
    assert exc.value.code is RetrievalErrorCode.INVALID_SCOPE
    assert str(exc.value) == "The retrieval corpus scope is invalid."
    assert EMPLOYER_A not in str(exc.value)
    assert CANDIDATE_SCOPE not in str(exc.value)
    assert store.upsert_scopes == []

    with pytest.raises(InvalidScopeError) as delete_exc:
        delete_employer_document(scope=scope, document_id=DOC_ID, store=store)
    assert delete_exc.value.code is RetrievalErrorCode.INVALID_SCOPE
    assert EMPLOYER_A not in str(delete_exc.value)
    assert store.delete_scopes == []


def test_cv_helpers_remain_strictly_cv_only() -> None:
    """CV indexing and deletion reject every employer namespace."""
    generator, _, store, _ = _setup()
    unscoped_employer = CorpusNamespace(CorpusScope.EMPLOYER, None)
    for bad_scope in (_EMP_SCOPE_A, _EMP_SCOPE_B, unscoped_employer):
        with pytest.raises(InvalidScopeError):
            index_cv_document(
                request=_request(_CV_PDF, DocumentFormat.PDF, source_type=SourceType.CV),
                scope=bad_scope,
                embedder=generator,
                store=store,
            )
        with pytest.raises(InvalidScopeError):
            delete_cv_document(scope=bad_scope, document_id=DOC_ID, store=store)
    assert store.upsert_scopes == []
    assert store.delete_scopes == []


def test_validation_precedence_and_zero_side_effects() -> None:
    """Scope, source type, capabilities, and compatibility are checked in order."""
    generator, _, store, _ = _setup()
    request = _request(_EMPLOYER_PDF, DocumentFormat.PDF)
    incompatible = build_embedding_generator(
        IDENTITY,
        DeterministicEncoder(),
        profile_config=EmbeddingProfileConfig(
            EmbeddingFormatSpec("Q: ", "passage: ", 256), True, SimilarityMetric.COSINE
        ),
    )

    cases = (
        (None, "bad-request", object(), object(), RetrievalErrorCode.INVALID_SCOPE),
        (_EMP_SCOPE_A, "bad-request", object(), object(), RetrievalErrorCode.INVALID_QUERY),
        (None, object(), object(), object(), RetrievalErrorCode.INVALID_SCOPE),
        (
            _EMP_SCOPE_A,
            _request(_CV_PDF, DocumentFormat.PDF, source_type=SourceType.CV),
            object(),
            object(),
            RetrievalErrorCode.INVALID_QUERY,
        ),
        (
            _EMP_SCOPE_A,
            request,
            object(),
            object(),
            RetrievalErrorCode.EMBEDDING_NOT_CONFIGURED,
        ),
        (
            _EMP_SCOPE_A,
            request,
            generator,
            object(),
            RetrievalErrorCode.STORE_NOT_CONFIGURED,
        ),
        (
            _EMP_SCOPE_A,
            request,
            incompatible,
            store,
            RetrievalErrorCode.EMBEDDING_INCOMPATIBLE,
        ),
    )
    for scope, bad_request, embedder, bad_store, expected_code in cases:
        with pytest.raises(RetrievalError) as exc:
            index_employer_document(
                request=bad_request,
                scope=scope,
                embedder=embedder,
                store=bad_store,
            )
        assert exc.value.code is expected_code
    assert store.upsert_scopes == []

    with pytest.raises(InvalidScopeError):
        delete_employer_document(scope=None, document_id="bad-id", store=object())
    with pytest.raises(InvalidQueryError):
        delete_employer_document(scope=_EMP_SCOPE_A, document_id="bad-id", store=object())
    with pytest.raises(RetrievalNotConfiguredError) as no_store:
        delete_employer_document(scope=_EMP_SCOPE_A, document_id=DOC_ID, store=object())
    assert no_store.value.code is RetrievalErrorCode.STORE_NOT_CONFIGURED
    assert store.delete_scopes == []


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
def test_compatibility_fields_fail_before_embedding(
    field_name: str, override: dict[str, Any]
) -> None:
    """Every declared compatibility field is enforced before embedding or upsert."""
    base: dict[str, Any] = {
        "embedding": IDENTITY,
        "formatting": FORMAT,
        "l2_normalized": True,
        "metric": SimilarityMetric.COSINE,
    }
    base.update(override)
    encoder = DeterministicEncoder()
    generator = build_embedding_generator(
        IDENTITY,
        encoder,
        profile_config=EmbeddingProfileConfig(FORMAT, True, SimilarityMetric.COSINE),
    )
    store = _SpyStore(
        InMemoryChunkVectorStore(EmbeddingCompatibility(**base))
    )
    with pytest.raises(EmbeddingIncompatibleError) as exc:
        index_employer_document(
            request=_request(_EMPLOYER_PDF, DocumentFormat.PDF),
            scope=_EMP_SCOPE_A,
            embedder=generator,
            store=store,
        )
    assert exc.value.code is RetrievalErrorCode.EMBEDDING_INCOMPATIBLE
    assert field_name not in str(exc.value)
    assert encoder.batches == []
    assert store.upsert_scopes == []


@pytest.mark.parametrize(
    "receipt_override",
    ["bad_document_id", "bad_chunk_ids", "bad_embedding", "invalid_type"],
)
def test_invalid_receipts_are_rejected(receipt_override: str) -> None:
    """Invalid sink receipts fail closed with EvidenceIntegrityError."""
    generator, _, store, _ = _setup()
    store.receipt_override = receipt_override
    with pytest.raises(EvidenceIntegrityError) as exc:
        index_employer_document(
            request=_request(_EMPLOYER_PDF, DocumentFormat.PDF),
            scope=_EMP_SCOPE_A,
            embedder=generator,
            store=store,
        )
    assert exc.value.code is RetrievalErrorCode.EVIDENCE_INTEGRITY_ERROR
    assert len(store.upsert_scopes) == 1


def test_sanitized_ingestion_and_storage_errors() -> None:
    """Private markers in ingestion/store failures stay in local causes only."""
    generator, _, store, _ = _setup()
    with pytest.raises(IngestionError) as bad_bytes:
        index_employer_document(
            request=_request(b"not-a-pdf", DocumentFormat.PDF),
            scope=_EMP_SCOPE_A,
            embedder=generator,
            store=store,
        )
    assert bad_bytes.value.info.code is IngestionErrorCode.FORMAT_MISMATCH

    store.upsert_error = RuntimeError(f"{_PRIVATE_MARKER} in upsert")
    with pytest.raises(RetrievalFailedError) as upsert_exc:
        index_employer_document(
            request=_request(_EMPLOYER_PDF, DocumentFormat.PDF),
            scope=_EMP_SCOPE_A,
            embedder=generator,
            store=store,
        )
    assert upsert_exc.value.code is RetrievalErrorCode.RETRIEVAL_FAILED
    assert _PRIVATE_MARKER not in str(upsert_exc.value)
    assert EMPLOYER_A not in str(upsert_exc.value)
    assert _PRIVATE_MARKER in str(upsert_exc.value.__cause__)

    store.delete_error = RuntimeError(f"{_PRIVATE_MARKER} in delete")
    with pytest.raises(RetrievalFailedError) as delete_exc:
        delete_employer_document(scope=_EMP_SCOPE_A, document_id=DOC_ID, store=store)
    assert delete_exc.value.code is RetrievalErrorCode.RETRIEVAL_FAILED
    assert _PRIVATE_MARKER not in str(delete_exc.value)
    assert _PRIVATE_MARKER in str(delete_exc.value.__cause__)

    existing = InvalidScopeError()
    store.delete_error = existing
    with pytest.raises(InvalidScopeError) as preserved:
        delete_employer_document(scope=_EMP_SCOPE_A, document_id=DOC_ID, store=store)
    assert preserved.value is existing


def test_cross_corpus_indexing_retrieval_and_deletion_isolation() -> None:
    """CV, employer A, and employer B stay isolated in one shared store."""
    generator, _, store, retriever = _setup()
    cv_id, _ = index_cv_document(
        request=_request(_CV_PDF, DocumentFormat.PDF, source_type=SourceType.CV),
        scope=_CV_SCOPE,
        embedder=generator,
        store=store,
    )
    emp_a_id, _ = index_employer_document(
        request=_request(_EMPLOYER_PDF, DocumentFormat.PDF),
        scope=_EMP_SCOPE_A,
        embedder=generator,
        store=store,
    )
    emp_b_id, _ = index_employer_document(
        request=_request(
            _EMPLOYER_DOCX, DocumentFormat.DOCX, candidate_id="candidate-shared"
        ),
        scope=_EMP_SCOPE_B,
        embedder=generator,
        store=store,
    )
    assert store.upsert_scopes == [_CV_SCOPE, _EMP_SCOPE_A, _EMP_SCOPE_B]
    assert all(
        scope is expected
        for scope, expected in zip(
            store.upsert_scopes, (_CV_SCOPE, _EMP_SCOPE_A, _EMP_SCOPE_B)
        )
    )

    cv_result = retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_CV_SCOPE, top_k=10)
    )
    emp_a_result = retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_EMP_SCOPE_A, top_k=10)
    )
    emp_b_result = retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_EMP_SCOPE_B, top_k=10)
    )
    assert {item.document_id for item in cv_result.evidence} == {cv_id}
    assert {item.document_id for item in emp_a_result.evidence} == {emp_a_id}
    assert {item.document_id for item in emp_b_result.evidence} == {emp_b_id}
    assert cv_result.evidence[0].corpus is CorpusScope.CV
    assert emp_a_result.evidence[0].corpus is CorpusScope.EMPLOYER
    assert emp_b_result.evidence[0].corpus is CorpusScope.EMPLOYER

    # Wrong-scope deletions never mutate another corpus or employer partition.
    delete_employer_document(scope=_EMP_SCOPE_A, document_id=cv_id, store=store)
    delete_cv_document(scope=_CV_SCOPE, document_id=emp_a_id, store=store)
    delete_employer_document(scope=_EMP_SCOPE_B, document_id=emp_a_id, store=store)
    assert store.delete_scopes == [_EMP_SCOPE_A, _CV_SCOPE, _EMP_SCOPE_B]
    assert all(
        scope is expected
        for scope, expected in zip(
            store.delete_scopes, (_EMP_SCOPE_A, _CV_SCOPE, _EMP_SCOPE_B)
        )
    )
    assert {
        item.document_id
        for item in retriever.retrieve(
            RetrievalQuery(text=_QUERY_TEXT, scope=_CV_SCOPE, top_k=10)
        ).evidence
    } == {cv_id}
    assert {
        item.document_id
        for item in retriever.retrieve(
            RetrievalQuery(text=_QUERY_TEXT, scope=_EMP_SCOPE_A, top_k=10)
        ).evidence
    } == {emp_a_id}

    delete_employer_document(scope=_EMP_SCOPE_A, document_id=emp_a_id, store=store)
    delete_cv_document(scope=_CV_SCOPE, document_id=cv_id, store=store)
    assert retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_CV_SCOPE, top_k=10)
    ).evidence == ()
    assert retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_EMP_SCOPE_A, top_k=10)
    ).evidence == ()
    assert {
        item.document_id
        for item in retriever.retrieve(
            RetrievalQuery(text=_QUERY_TEXT, scope=_EMP_SCOPE_B, top_k=10)
        ).evidence
    } == {emp_b_id}
