"""Unit and contract-integration tests for Group 1 retrieval contracts."""

from __future__ import annotations

from dataclasses import replace

import pytest

from backend.schemas import (
    CANDIDATE_SCOPE_PATTERN,
    MAX_QUERY_CHARS,
    MAX_TOP_K,
    RETRIEVAL_SCHEMA_VERSION,
    ChunkMetadata,
    CorpusNamespace,
    CorpusScope,
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    EmbeddingIdentity,
    EmbeddingProfile,
    RetrievalQuery,
    RetrievalResult,
    RetrievedEvidence,
    SimilarityMetric,
    validate_embedding_compatibility,
)
from backend.schemas.ingestion import (
    BlockType,
    DocumentBlock,
    DocumentFormat,
    ParsedDocument,
    ParserIdentity,
    SourceType,
)
from backend.ingestion.chunking import chunk_document

from conftest import (
    BLOCK_ID,
    CANDIDATE_SCOPE,
    COMPATIBILITY,
    DOC_ID,
    FORMAT,
    IDENTITY,
    OTHER_BLOCK_ID,
    OTHER_DOC_ID,
    PARSER,
    make_chunk,
    make_compatibility,
    make_evidence,
    make_metadata,
    make_profile,
    make_query,
    make_result,
    make_scope,
)


def test_corpus_namespace_requires_opaque_server_owned_scope_for_cv() -> None:
    scope = make_scope()
    assert scope.is_implemented is True
    assert CANDIDATE_SCOPE_PATTERN.fullmatch(scope.candidate_scope or "")
    assert scope.as_dict() == {"corpus": "cv"}
    assert CANDIDATE_SCOPE not in str(scope.as_dict())
    assert CANDIDATE_SCOPE not in str(scope.redacted_dict())

    with pytest.raises(ValueError, match="candidate_scope"):
        CorpusNamespace(CorpusScope.CV)
    with pytest.raises(ValueError, match="candidate_scope"):
        CorpusNamespace(CorpusScope.CV, "caller-supplied-candidate-id")
    with pytest.raises(ValueError, match="candidate_scope"):
        CorpusNamespace(CorpusScope.CV, "scope-ABCDEF")


def test_reserved_corpora_are_distinct_and_have_no_evidence_pipeline() -> None:
    reserved = (CorpusNamespace(CorpusScope.JOB_DESCRIPTION),)
    for namespace in reserved:
        assert namespace.is_implemented is False
        assert namespace.candidate_scope is None
        assert namespace.employer_scope is None
        with pytest.raises(ValueError, match="reserved"):
            make_query(scope=namespace)
        with pytest.raises(ValueError, match="reserved"):
            make_evidence(corpus=namespace.corpus)
        with pytest.raises(ValueError, match="reserved"):
            make_result(scope=namespace)
    assert len({item.corpus.value for item in reserved} | {CorpusScope.CV.value, CorpusScope.EMPLOYER.value}) == 3

    for corpus in (*(namespace.corpus for namespace in reserved), CorpusScope.EMPLOYER):
        with pytest.raises(ValueError, match="candidate_scope"):
            CorpusNamespace(corpus, CANDIDATE_SCOPE)


def test_retrieval_query_validation_and_redaction() -> None:
    query = make_query()
    assert query.as_dict() == {
        "scope": {"corpus": "cv"},
        "top_k": 10,
        "filter": None,
    }
    assert "Find Python API experience." not in str(query.as_dict())
    assert CANDIDATE_SCOPE not in str(query.redacted_dict())

    for bad_text in ("", "   ", " leading", "trailing ", "double  space", "tab\ttext", "x\n"):
        with pytest.raises(ValueError):
            make_query(text=bad_text)
    with pytest.raises(ValueError):
        make_query(text="a" * (MAX_QUERY_CHARS + 1))
    for bad_k in (0, -1, True, MAX_TOP_K + 1, "10"):
        with pytest.raises(ValueError):
            make_query(top_k=bad_k)
    with pytest.raises(ValueError):
        make_query(filter="not-a-filter")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_query(scope="not-a-scope")  # type: ignore[arg-type]


def test_format_spec_and_descriptor_completeness() -> None:
    spec = EmbeddingFormatSpec("query: ", "passage: ", 512)
    assert spec.as_dict() == {
        "query_prefix": "query: ",
        "document_prefix": "passage: ",
        "max_tokens": 512,
    }
    with pytest.raises(ValueError):
        EmbeddingFormatSpec("bad\nprefix", "", 256)
    with pytest.raises(ValueError):
        EmbeddingFormatSpec("", "", 0)
    with pytest.raises(ValueError):
        EmbeddingFormatSpec("", "", True)  # type: ignore[arg-type]

    incomplete_compatibility = EmbeddingCompatibility(embedding=IDENTITY)
    incomplete_profile = EmbeddingProfile(embedding=IDENTITY)
    assert incomplete_compatibility.is_complete is False
    assert incomplete_profile.is_complete is False
    with pytest.raises(ValueError, match="incomplete"):
        validate_embedding_compatibility(incomplete_compatibility, make_profile())
    with pytest.raises(ValueError, match="incomplete"):
        validate_embedding_compatibility(COMPATIBILITY, incomplete_profile)

    for placeholder in ("unresolved", "LATEST", "main"):
        with pytest.raises(ValueError, match="resolved"):
            make_compatibility(embedding=EmbeddingIdentity("m", placeholder, 4))
        with pytest.raises(ValueError, match="resolved"):
            make_profile(embedding=EmbeddingIdentity("m", placeholder, 4))
    with pytest.raises(ValueError):
        make_compatibility(schema_version=0)
    with pytest.raises(ValueError):
        make_compatibility(l2_normalized="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_compatibility(metric="cosine")  # type: ignore[arg-type]


def test_compatibility_validates_every_field_individually() -> None:
    assert validate_embedding_compatibility(COMPATIBILITY, make_profile()) == COMPATIBILITY
    assert COMPATIBILITY.as_dict()["schema_version"] == RETRIEVAL_SCHEMA_VERSION

    mismatches = [
        ("model_id", {"embedding": EmbeddingIdentity("other", "rev-1", 4)}),
        ("revision", {"embedding": EmbeddingIdentity("stub-encoder", "rev-2", 4)}),
        ("dimension", {"embedding": EmbeddingIdentity("stub-encoder", "rev-1", 8)}),
        ("query_prefix", {"formatting": EmbeddingFormatSpec("query: ", "", 256)}),
        ("document_prefix", {"formatting": EmbeddingFormatSpec("", "passage: ", 256)}),
        ("max_tokens", {"formatting": EmbeddingFormatSpec("", "", 512)}),
        ("l2_normalized", {"l2_normalized": False}),
        ("metric", {"metric": SimilarityMetric.DOT_NORMALIZED}),
    ]
    for field_name, override in mismatches:
        with pytest.raises(ValueError, match=field_name):
            validate_embedding_compatibility(COMPATIBILITY, make_profile(**override))

    with pytest.raises(ValueError, match="model_id, revision"):
        validate_embedding_compatibility(
            COMPATIBILITY,
            make_profile(embedding=EmbeddingIdentity("other", "rev-2", 4)),
        )
    with pytest.raises(TypeError):
        validate_embedding_compatibility("bad", make_profile())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        validate_embedding_compatibility(COMPATIBILITY, "bad")  # type: ignore[arg-type]


def test_evidence_recomputes_content_sha256_against_chunk_and_metadata() -> None:
    evidence = make_evidence()
    assert evidence.document_id == DOC_ID
    assert evidence.chunk_id == evidence.chunk.chunk_id
    assert evidence.source_reference == {
        "document_id": DOC_ID,
        "source_blocks": [BLOCK_ID],
        "section": "Experience",
        "page_start": 1,
        "page_end": 2,
        "content_sha256": evidence.chunk.content_sha256,
    }
    assert "Built REST APIs in Python." in str(evidence.as_dict())
    assert "Built REST APIs in Python." not in str(evidence.redacted_dict())
    assert CANDIDATE_SCOPE not in str(evidence.as_dict())

    # Bypass Phase 6 constructor checks to simulate tampered hydrated inputs;
    # RetrievedEvidence must recompute the digest from the actual text.
    chunk = make_chunk()
    metadata = make_metadata(chunk)
    object.__setattr__(chunk, "content_sha256", "0" * 64)
    with pytest.raises(ValueError, match="content_sha256"):
        make_evidence(chunk=chunk, metadata=metadata)

    chunk = make_chunk()
    metadata = make_metadata(chunk)
    object.__setattr__(metadata, "content_sha256", "0" * 64)
    with pytest.raises(ValueError, match="content_sha256"):
        make_evidence(chunk=chunk, metadata=metadata)

    # Even identical forged digests on both records fail against the actual text.
    chunk = make_chunk()
    metadata = make_metadata(chunk)
    object.__setattr__(chunk, "content_sha256", "1" * 64)
    object.__setattr__(metadata, "content_sha256", "1" * 64)
    with pytest.raises(ValueError, match="content_sha256"):
        make_evidence(chunk=chunk, metadata=metadata)


def test_evidence_rejects_misalignment_and_invalid_provenance() -> None:
    chunk = make_chunk()
    metadata = make_metadata(chunk)
    with pytest.raises(ValueError, match="align"):
        make_evidence(chunk=make_chunk(), metadata=replace(metadata, chunk_index=1))
    with pytest.raises(ValueError, match="align"):
        make_evidence(chunk=make_chunk(), metadata=replace(metadata, document_id=OTHER_DOC_ID))
    # Employer source_type is valid metadata but cannot be attached to CV evidence.
    with pytest.raises(ValueError, match="align"):
        make_evidence(chunk=make_chunk(), metadata=replace(metadata, source_type="employer"))
    with pytest.raises(ValueError, match="source_blocks"):
        make_evidence(chunk=chunk, metadata=make_metadata(chunk, source_blocks=OTHER_BLOCK_ID))
    with pytest.raises(ValueError, match="score"):
        make_evidence(score=float("nan"))
    with pytest.raises(ValueError, match="score"):
        make_evidence(score=True)
    with pytest.raises(ValueError, match="rank"):
        make_evidence(rank=0)
    with pytest.raises(ValueError, match="source_sha256"):
        make_evidence(source_sha256="bad")
    with pytest.raises(ValueError, match="chunk"):
        make_evidence(chunk="not-a-chunk", metadata=metadata)  # type: ignore[arg-type]


def test_evidence_chunk_id_is_recomputed_from_document_index_and_text() -> None:
    chunk = make_chunk()
    metadata = make_metadata(chunk)
    forged_id = "chk-" + "0" * 16
    object.__setattr__(chunk, "chunk_id", forged_id)
    object.__setattr__(metadata, "chunk_id", forged_id)
    with pytest.raises(ValueError, match="chunk_id"):
        make_evidence(chunk=chunk, metadata=metadata)


def test_retrieval_result_ranking_and_sanitization() -> None:
    first = make_evidence(score=0.9, rank=1)
    second = make_evidence(
        chunk=make_chunk("Led database migrations.", chunk_index=1, source_blocks=(BLOCK_ID,)),
        score=0.7,
        rank=2,
    )
    result = make_result(evidence=(first, second), top_k=2)
    assert len(result.as_dict()["evidence"]) == 2
    assert CANDIDATE_SCOPE not in str(result.as_dict())
    assert CANDIDATE_SCOPE not in str(result.redacted_dict())
    assert "Built REST APIs in Python." in str(result.as_dict())
    assert "Built REST APIs in Python." not in str(result.redacted_dict())

    with pytest.raises(ValueError, match="sequential"):
        make_result(evidence=(replace(first, rank=2),))
    with pytest.raises(ValueError, match="duplicate chunk_id"):
        make_result(evidence=(first, replace(second, rank=2, chunk=first.chunk, metadata=first.metadata)))
    with pytest.raises(ValueError, match="non-increasing"):
        make_result(evidence=(first, replace(second, score=0.95)))
    with pytest.raises(ValueError, match="exceeds top_k"):
        make_result(evidence=(first, second), top_k=1)
    with pytest.raises(ValueError, match="complete"):
        make_result(compatibility=EmbeddingCompatibility(embedding=IDENTITY))
    with pytest.raises(ValueError, match="evidence"):
        make_result(evidence=("not-evidence",))  # type: ignore[arg-type]


def test_contracts_are_immutable_and_reuse_phase6_chunking() -> None:
    parsed = ParsedDocument(
        document_id=DOC_ID,
        source_type=SourceType.CV,
        format=DocumentFormat.PDF,
        source_sha256="a" * 64,
        parser=PARSER,
        blocks=(
            DocumentBlock(
                block_id=BLOCK_ID,
                index=0,
                text="Built REST APIs in Python.",
                block_type=BlockType.PARAGRAPH,
                section="Experience",
                page=1,
            ),
        ),
    )
    chunks = chunk_document(parsed)
    metadata = chunks[0].to_metadata(PARSER)
    evidence = make_evidence(chunk=chunks[0], metadata=metadata)
    result = make_result(evidence=(evidence,))

    assert isinstance(metadata, ChunkMetadata)
    assert evidence.source_reference["source_blocks"] == [BLOCK_ID]
    assert result.compatibility.embedding.revision == "rev-1"

    for record, attribute, value in (
        (make_scope(), "candidate_scope", "scope-" + "e" * 32),
        (make_query(), "top_k", 3),
        (COMPATIBILITY, "schema_version", 2),
        (evidence, "score", 0.1),
        (result, "top_k", 3),
    ):
        with pytest.raises(Exception):
            setattr(record, attribute, value)
