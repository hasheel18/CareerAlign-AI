"""Group 3A tests for additive employer corpus scope contracts and isolation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from backend.rag import ChunkRetriever  # noqa: E402
from backend.rag.adapters.in_memory import InMemoryChunkVectorStore  # noqa: E402
from backend.rag.errors import (  # noqa: E402
    EvidenceIntegrityError,
    InvalidScopeError,
    RetrievalErrorCode,
    RetrievalFailedError,
)
from backend.rag.scope import (  # noqa: E402
    require_corpus_scope,
    require_cv_scope,
    require_employer_scope,
)
from backend.schemas.ingestion import (  # noqa: E402
    BLOCK_ID_PATTERN,
    Chunk,
    ChunkMetadata,
    SourceType,
)
from backend.schemas.retrieval import (  # noqa: E402
    CANDIDATE_SCOPE_PATTERN,
    EMPLOYER_SCOPE_PATTERN,
    CorpusNamespace,
    CorpusScope,
    FilterField,
    MetadataCondition,
    RetrievalFilter,
    RetrievalQuery,
    RetrievalResult,
    RetrievedEvidence,
    VectorMatch,
)

from conftest import (  # noqa: E402
    BLOCK_ID,
    CANDIDATE_SCOPE,
    COMPATIBILITY,
    DOC_ID,
    PARSER,
    DeterministicEncoder,
    make_chunk,
    make_declared_generator,
    make_metadata,
    make_scope,
    make_store,
)

EMPLOYER_A = "employer-" + "a" * 32
EMPLOYER_B = "employer-" + "b" * 32
_EMPLOYER_A_SCOPE = CorpusNamespace(CorpusScope.EMPLOYER, employer_scope=EMPLOYER_A)
_EMPLOYER_B_SCOPE = CorpusNamespace(CorpusScope.EMPLOYER, employer_scope=EMPLOYER_B)
_CV_SCOPE = make_scope()


def _employer_chunk(
    text: str,
    *,
    document_id: str = DOC_ID,
    chunk_index: int = 0,
    section: str | None = "Culture",
) -> Chunk:
    """Build one synthetic employer Chunk with aligned block provenance."""
    return Chunk(
        document_id=document_id,
        source_type=SourceType.EMPLOYER,
        chunk_index=chunk_index,
        text=text,
        source_blocks=(f"{document_id}:b{chunk_index:04d}",),
        section=section,
        page_start=1,
        page_end=1,
    )


def test_employer_scope_pattern_and_namespace_validation() -> None:
    """Employer tokens are disjoint from CV tokens and mutually exclusive."""
    assert EMPLOYER_SCOPE_PATTERN.fullmatch(EMPLOYER_A)
    assert EMPLOYER_SCOPE_PATTERN.fullmatch(EMPLOYER_B)
    assert not EMPLOYER_SCOPE_PATTERN.fullmatch(CANDIDATE_SCOPE)
    assert not CANDIDATE_SCOPE_PATTERN.fullmatch(EMPLOYER_A)
    assert not EMPLOYER_SCOPE_PATTERN.fullmatch("employer-" + "A" * 32)

    scope = CorpusNamespace(CorpusScope.EMPLOYER, employer_scope=EMPLOYER_A)
    assert scope.is_implemented is True
    assert scope.candidate_scope is None
    assert scope.as_dict() == {"corpus": "employer"}
    assert scope.redacted_dict() == {"corpus": "employer"}
    assert EMPLOYER_A not in str(scope.as_dict())
    assert EMPLOYER_A not in str(scope.redacted_dict())

    # Positional compatibility with existing CV construction is unchanged.
    cv_scope = CorpusNamespace(CorpusScope.CV, CANDIDATE_SCOPE)
    assert cv_scope.employer_scope is None
    assert cv_scope.is_implemented is True
    assert cv_scope.as_dict() == {"corpus": "cv"}

    # Unscoped employer placeholder remains constructible but not usable.
    unscoped = CorpusNamespace(CorpusScope.EMPLOYER, None)
    assert unscoped.employer_scope is None

    with pytest.raises(ValueError, match="employer_scope"):
        CorpusNamespace(CorpusScope.CV, CANDIDATE_SCOPE, EMPLOYER_A)
    with pytest.raises(ValueError, match="candidate_scope"):
        CorpusNamespace(CorpusScope.EMPLOYER, CANDIDATE_SCOPE)
    with pytest.raises(ValueError, match="candidate_scope"):
        CorpusNamespace(CorpusScope.EMPLOYER, CANDIDATE_SCOPE, EMPLOYER_A)
    for bad_token in ("employer-" + "A" * 32, "employer-short", CANDIDATE_SCOPE):
        with pytest.raises(ValueError, match="employer_scope"):
            CorpusNamespace(CorpusScope.EMPLOYER, employer_scope=bad_token)
    for bad_token in (EMPLOYER_A, CANDIDATE_SCOPE):
        with pytest.raises(ValueError, match="reserved"):
            CorpusNamespace(CorpusScope.JOB_DESCRIPTION, employer_scope=bad_token)


@pytest.mark.parametrize(
    "invalid_scope",
    [
        None,
        EMPLOYER_A,
        _CV_SCOPE,
        CorpusNamespace(CorpusScope.EMPLOYER, None),
        CorpusNamespace(CorpusScope.JOB_DESCRIPTION, None),
    ],
    ids=["none", "raw_token", "cv_namespace", "unscoped_employer", "job_description"],
)
def test_require_employer_scope_rejects_invalid_namespaces(invalid_scope: Any) -> None:
    """Employer guard fails closed with sanitized InvalidScopeError."""
    with pytest.raises(InvalidScopeError) as exc:
        require_employer_scope(invalid_scope)
    assert exc.value.code is RetrievalErrorCode.INVALID_SCOPE
    assert str(exc.value) == "The retrieval corpus scope is invalid."
    assert EMPLOYER_A not in str(exc.value)

    tampered = CorpusNamespace(CorpusScope.EMPLOYER, employer_scope=EMPLOYER_A)
    object.__setattr__(tampered, "employer_scope", None)
    with pytest.raises(InvalidScopeError):
        require_employer_scope(tampered)
    with pytest.raises(InvalidScopeError):
        require_cv_scope(_EMPLOYER_A_SCOPE)


def test_corpus_scope_dispatch_preserves_exact_identity() -> None:
    """CV and employer guards stay distinct while shared dispatch accepts both."""
    assert require_cv_scope(_CV_SCOPE) is _CV_SCOPE
    assert require_employer_scope(_EMPLOYER_A_SCOPE) is _EMPLOYER_A_SCOPE
    assert require_corpus_scope(_CV_SCOPE) is _CV_SCOPE
    assert require_corpus_scope(_EMPLOYER_A_SCOPE) is _EMPLOYER_A_SCOPE
    with pytest.raises(InvalidScopeError):
        require_corpus_scope(CorpusNamespace(CorpusScope.JOB_DESCRIPTION, None))


def test_dual_token_tampering_is_rejected_by_scope_guards() -> None:
    """A namespace carrying both scope token types fails closed without leakage."""
    cv_with_employer_token = CorpusNamespace(CorpusScope.CV, CANDIDATE_SCOPE)
    object.__setattr__(cv_with_employer_token, "employer_scope", EMPLOYER_A)
    for guard in (require_cv_scope, require_corpus_scope):
        with pytest.raises(InvalidScopeError) as exc:
            guard(cv_with_employer_token)
        assert exc.value.code is RetrievalErrorCode.INVALID_SCOPE
        assert str(exc.value) == "The retrieval corpus scope is invalid."
        assert CANDIDATE_SCOPE not in str(exc.value)
        assert EMPLOYER_A not in str(exc.value)

    employer_with_cv_token = CorpusNamespace(
        CorpusScope.EMPLOYER, employer_scope=EMPLOYER_A
    )
    object.__setattr__(employer_with_cv_token, "candidate_scope", CANDIDATE_SCOPE)
    for guard in (require_employer_scope, require_corpus_scope):
        with pytest.raises(InvalidScopeError) as exc:
            guard(employer_with_cv_token)
        assert exc.value.code is RetrievalErrorCode.INVALID_SCOPE
        assert str(exc.value) == "The retrieval corpus scope is invalid."
        assert CANDIDATE_SCOPE not in str(exc.value)
        assert EMPLOYER_A not in str(exc.value)


def test_employer_retrieval_contract_acceptance_and_redaction() -> None:
    """Query, evidence, vector match, and result contracts accept employer corpora."""
    query = RetrievalQuery(
        text="Find company engineering culture.",
        scope=_EMPLOYER_A_SCOPE,
        top_k=5,
    )
    assert query.as_dict() == {
        "scope": {"corpus": "employer"},
        "top_k": 5,
        "filter": None,
    }
    assert EMPLOYER_A not in str(query.redacted_dict())

    chunk = _employer_chunk("Engineering handbook for platform teams.")
    metadata = chunk.to_metadata(PARSER)
    evidence = RetrievedEvidence(
        chunk=chunk,
        metadata=metadata,
        score=0.8,
        rank=1,
        corpus=CorpusScope.EMPLOYER,
    )
    match = VectorMatch(
        chunk_id=chunk.chunk_id,
        metadata=metadata,
        score=0.8,
        rank=1,
    )
    assert match.metadata.source_type == SourceType.EMPLOYER.value
    assert evidence.source_reference["document_id"] == DOC_ID
    assert evidence.source_reference["content_sha256"] == chunk.content_sha256

    result = RetrievalResult(
        scope=_EMPLOYER_A_SCOPE,
        compatibility=COMPATIBILITY,
        filter=None,
        top_k=5,
        evidence=(evidence,),
    )
    assert result.as_dict()["scope"] == {"corpus": "employer"}
    assert result.as_dict()["evidence"][0]["corpus"] == "employer"
    assert EMPLOYER_A not in str(result.redacted_dict())

    cv_chunk = make_chunk()
    cv_metadata = make_metadata(cv_chunk)
    with pytest.raises(ValueError, match="align"):
        RetrievedEvidence(
            chunk=cv_chunk,
            metadata=cv_metadata,
            score=0.8,
            rank=1,
            corpus=CorpusScope.EMPLOYER,
        )
    with pytest.raises(ValueError, match="align"):
        RetrievedEvidence(
            chunk=chunk,
            metadata=metadata,
            score=0.8,
            rank=1,
            corpus=CorpusScope.CV,
        )
    with pytest.raises(ValueError, match="corpus"):
        RetrievalResult(
            scope=_EMPLOYER_A_SCOPE,
            compatibility=COMPATIBILITY,
            filter=None,
            top_k=5,
            evidence=(
                RetrievedEvidence(
                    chunk=cv_chunk,
                    metadata=cv_metadata,
                    score=0.8,
                    rank=1,
                    corpus=CorpusScope.CV,
                ),
            ),
        )
    with pytest.raises(ValueError, match="reserved"):
        RetrievalQuery(
            text="Find company culture.",
            scope=CorpusNamespace(CorpusScope.EMPLOYER, None),
        )
    with pytest.raises(ValueError, match="reserved"):
        RetrievalResult(
            scope=CorpusNamespace(CorpusScope.EMPLOYER, None),
            compatibility=COMPATIBILITY,
            filter=None,
            top_k=5,
            evidence=(),
        )


def test_store_partition_isolation_and_source_type_enforcement() -> None:
    """Employer and CV partitions stay disjoint and source types match corpus."""
    store = InMemoryChunkVectorStore(COMPATIBILITY)
    encoder = DeterministicEncoder()
    query_vector = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    cv_chunk = make_chunk("Built REST services in Python.")
    cv_metadata = make_metadata(cv_chunk)
    cv_vectors = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    emp_chunk = _employer_chunk("Engineering handbook for platform teams.")
    emp_metadata = emp_chunk.to_metadata(PARSER)
    emp_vectors = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    cv_receipt = store.upsert(_CV_SCOPE, (cv_chunk,), cv_vectors, (cv_metadata,))
    emp_receipt = store.upsert(
        _EMPLOYER_A_SCOPE, (emp_chunk,), emp_vectors, (emp_metadata,)
    )
    assert cv_receipt.document_id == DOC_ID == emp_receipt.document_id

    cv_hits = store.search(query_vector, scope=_CV_SCOPE, top_k=10)
    emp_hits = store.search(query_vector, scope=_EMPLOYER_A_SCOPE, top_k=10)
    assert tuple(hit.chunk_id for hit in cv_hits) == (cv_chunk.chunk_id,)
    assert tuple(hit.chunk_id for hit in emp_hits) == (emp_chunk.chunk_id,)
    assert cv_hits[0].metadata.source_type == "cv"
    assert emp_hits[0].metadata.source_type == "employer"
    assert store.search(query_vector, scope=_EMPLOYER_B_SCOPE, top_k=10) == ()

    with pytest.raises(RetrievalFailedError):
        store.resolve(emp_receipt.indexed_chunk_ids, scope=_CV_SCOPE)
    with pytest.raises(RetrievalFailedError):
        store.resolve(cv_receipt.indexed_chunk_ids, scope=_EMPLOYER_A_SCOPE)
    with pytest.raises(EvidenceIntegrityError):
        store.upsert(_CV_SCOPE, (emp_chunk,), emp_vectors, (emp_metadata,))
    with pytest.raises(EvidenceIntegrityError):
        store.upsert(_EMPLOYER_A_SCOPE, (cv_chunk,), cv_vectors, (cv_metadata,))
    with pytest.raises(InvalidScopeError):
        store.search(query_vector, scope=CorpusNamespace(CorpusScope.EMPLOYER, None), top_k=5)
    with pytest.raises(InvalidScopeError):
        store.resolve(emp_receipt.indexed_chunk_ids, scope=EMPLOYER_A)

    # Failed cross-corpus upserts did not mutate either partition.
    assert tuple(
        hit.chunk_id for hit in store.search(query_vector, scope=_CV_SCOPE, top_k=10)
    ) == (cv_chunk.chunk_id,)
    assert tuple(
        hit.chunk_id
        for hit in store.search(query_vector, scope=_EMPLOYER_A_SCOPE, top_k=10)
    ) == (emp_chunk.chunk_id,)
    assert encoder.batches == []


def test_retriever_dispatches_scope_and_cross_corpus_isolation() -> None:
    """ChunkRetriever serves both corpora without mixing evidence or scope tokens."""
    encoder = DeterministicEncoder()
    generator = make_declared_generator(encoder=encoder)
    store = make_store()
    retriever = ChunkRetriever(embedder=generator, store=store)

    cv_chunk = make_chunk("Built REST services in Python.")
    cv_metadata = make_metadata(cv_chunk)
    emp_chunk = _employer_chunk("Engineering handbook for platform teams.")
    emp_metadata = emp_chunk.to_metadata(PARSER)
    cv_vectors = generator.embed((cv_chunk.text,), role="document")
    emp_vectors = generator.embed((emp_chunk.text,), role="document")
    store.upsert(_CV_SCOPE, (cv_chunk,), cv_vectors, (cv_metadata,))
    store.upsert(_EMPLOYER_A_SCOPE, (emp_chunk,), emp_vectors, (emp_metadata,))
    encoder.batches.clear()

    cv_result = retriever.retrieve(
        RetrievalQuery(
            text="Find Python REST experience.", scope=_CV_SCOPE, top_k=10
        )
    )
    emp_result = retriever.retrieve(
        RetrievalQuery(
            text="Find company engineering culture.",
            scope=_EMPLOYER_A_SCOPE,
            top_k=10,
        )
    )
    empty_result = retriever.retrieve(
        RetrievalQuery(
            text="Find company engineering culture.",
            scope=_EMPLOYER_B_SCOPE,
            top_k=10,
        )
    )
    assert [item.corpus for item in cv_result.evidence] == [CorpusScope.CV]
    assert cv_result.evidence[0].chunk.text == cv_chunk.text
    assert cv_result.scope is _CV_SCOPE
    assert [item.corpus for item in emp_result.evidence] == [CorpusScope.EMPLOYER]
    assert emp_result.evidence[0].chunk.text == emp_chunk.text
    assert emp_result.scope is _EMPLOYER_A_SCOPE
    assert empty_result.evidence == ()
    assert empty_result.scope is _EMPLOYER_B_SCOPE
    assert CANDIDATE_SCOPE not in str(emp_result.redacted_dict())
    assert EMPLOYER_A not in str(cv_result.redacted_dict())

    invalid_query = RetrievalQuery(text="Find company culture.", scope=_CV_SCOPE)
    object.__setattr__(invalid_query, "scope", CorpusNamespace(CorpusScope.EMPLOYER, None))
    batches_before = len(encoder.batches)
    with pytest.raises(InvalidScopeError):
        retriever.retrieve(invalid_query)
    assert len(encoder.batches) == batches_before


def test_source_type_employer_ingestion_metadata_compatibility() -> None:
    """Employer SourceType works with Chunk, ChunkMetadata, and filter validation."""
    chunk = _employer_chunk("Engineering handbook for platform teams.")
    assert chunk.source_type is SourceType.EMPLOYER
    assert BLOCK_ID_PATTERN.fullmatch(chunk.source_blocks[0])
    assert chunk.chunk_id.startswith("chk-")
    assert len(chunk.content_sha256) == 64
    metadata = chunk.to_metadata(PARSER)
    assert isinstance(metadata, ChunkMetadata)
    assert metadata.source_type == "employer"
    assert RetrievalFilter(
        (MetadataCondition(FilterField.SOURCE_TYPE, SourceType.EMPLOYER.value),)
    ).matches(metadata)
    with pytest.raises(ValueError, match="source_type"):
        ChunkMetadata(
            chunk_id=metadata.chunk_id,
            document_id=metadata.document_id,
            source_type="job_description",
            chunk_index=metadata.chunk_index,
            section=metadata.section,
            page_start=metadata.page_start,
            page_end=metadata.page_end,
            source_blocks=metadata.source_blocks,
            content_sha256=metadata.content_sha256,
            parser_name=PARSER.name,
            parser_version=PARSER.library_version,
        )
