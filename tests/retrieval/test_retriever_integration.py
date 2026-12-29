"""Working integration tests for ChunkRetriever across Phases 6–7."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pytest

from backend.ingestion.config import EmbeddingConfig
from backend.ingestion.embeddings import (
    EmbeddingProfileConfig,
    build_embedding_generator,
)
from backend.ingestion.pipeline import DocumentIngestor
from backend.rag import ChunkRetriever
from backend.rag.adapters.in_memory import InMemoryChunkVectorStore
from backend.rag.errors import EmbeddingIncompatibleError, EvidenceIntegrityError
from backend.schemas.ingestion import DocumentFormat
from backend.schemas.retrieval import (
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    FilterField,
    MetadataCondition,
    RetrievalFilter,
    RetrievalQuery,
    SimilarityMetric,
)

from tests.ingestion.conftest import make_docx, make_pdf, request_for

from conftest import CANDIDATE_SCOPE, IDENTITY, DeterministicEncoder, make_scope

PREFIXED_FORMAT = EmbeddingFormatSpec(
    query_prefix="query: ", document_prefix="passage: ", max_tokens=256
)
PDF_BYTES = make_pdf(
    [["Experience", "Built REST services in Python.", "Led database migrations."]]
)
DOCX_BYTES = make_docx(
    [
        ("Skills", "Heading 1"),
        ("Python REST APIs and PostgreSQL.", None),
    ]
)
QUERY_TEXT = "Find Python REST experience."


def _setup(metric: SimilarityMetric, *, formatting=PREFIXED_FORMAT):
    encoder = DeterministicEncoder()
    generator = build_embedding_generator(
        IDENTITY,
        encoder,
        config=EmbeddingConfig(batch_size=2),
        profile_config=EmbeddingProfileConfig(formatting, True, metric),
    )
    store = InMemoryChunkVectorStore(
        EmbeddingCompatibility(
            embedding=generator.profile.embedding,
            formatting=generator.profile.formatting,
            l2_normalized=generator.profile.l2_normalized,
            metric=metric,
        )
    )
    retriever = ChunkRetriever(embedder=generator, store=store)
    return encoder, generator, store, retriever


def _ingest(generator, store, scope, pdf: bool):
    content = PDF_BYTES if pdf else DOCX_BYTES
    document_format = DocumentFormat.PDF if pdf else DocumentFormat.DOCX
    embedded = DocumentIngestor(embedder=generator).ingest_embedded(
        request_for(content, document_format)
    )
    store.upsert(scope, embedded.chunks, embedded.vectors, embedded.metadata)
    return embedded


@pytest.mark.parametrize("metric", [SimilarityMetric.COSINE, SimilarityMetric.DOT_NORMALIZED])
def test_full_ingestion_to_retrieval_workflow(metric: SimilarityMetric) -> None:
    encoder, generator, store, retriever = _setup(metric)
    scope = make_scope()
    pdf = _ingest(generator, store, scope, pdf=True)
    docx = _ingest(generator, store, scope, pdf=False)
    pdf_id, docx_id = pdf.document_id, docx.document_id

    result = retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope, top_k=10))
    assert result.evidence
    assert result.compatibility == store.compatibility
    assert [item.rank for item in result.evidence] == list(
        range(1, len(result.evidence) + 1)
    )
    scores = [item.score for item in result.evidence]
    assert scores == sorted(scores, reverse=True)
    assert {item.document_id for item in result.evidence} <= {pdf_id, docx_id}

    for item in result.evidence:
        actual_sha256 = hashlib.sha256(item.chunk.text.encode("utf-8")).hexdigest()
        assert item.chunk.content_sha256 == actual_sha256
        assert item.metadata.content_sha256 == actual_sha256
        assert item.source_reference["document_id"] == item.document_id
        assert item.source_reference["source_blocks"] == list(item.chunk.source_blocks)
        vector = store.stored_vector(item.chunk_id, scope=scope)
        assert not vector.flags.writeable
        assert np.allclose(np.linalg.norm(vector), 1.0)

    assert encoder.batches[0][0].startswith("passage: ")
    assert encoder.batches[-1] == ("query: " + QUERY_TEXT,)
    assert "Built REST services in Python." in str(result.as_dict())
    assert "Built REST services in Python." not in str(result.redacted_dict())
    assert CANDIDATE_SCOPE not in str(result.redacted_dict())


def test_all_allow_listed_filters_via_retriever() -> None:
    _, generator, store, retriever = _setup(SimilarityMetric.COSINE)
    scope = make_scope()
    embedded = _ingest(generator, store, scope, pdf=False)
    first_metadata = embedded.metadata[0].as_dict()
    assert first_metadata["section"]
    conditions = (
        MetadataCondition(FilterField.DOCUMENT_ID, embedded.document_id),
        MetadataCondition(FilterField.SOURCE_TYPE, "cv"),
        MetadataCondition(FilterField.SECTION, first_metadata["section"]),
        MetadataCondition(FilterField.CHUNK_INDEX, 0),
    )
    for condition in conditions:
        result = retriever.retrieve(
            RetrievalQuery(
                text=QUERY_TEXT,
                scope=scope,
                top_k=10,
                filter=RetrievalFilter((condition,)),
            )
        )
        assert result.evidence
        assert all(
            item.metadata.as_dict()[condition.field.value] == condition.value
            for item in result.evidence
        )

    conjunction = RetrievalFilter((conditions[0], conditions[2]))
    result = retriever.retrieve(
        RetrievalQuery(text=QUERY_TEXT, scope=scope, top_k=10, filter=conjunction)
    )
    assert result.evidence
    assert all(
        item.chunk.section == first_metadata["section"] for item in result.evidence
    )


def test_incompatible_profile_fails_before_embedding_and_search() -> None:
    encoder, generator, store, _ = _setup(SimilarityMetric.COSINE)
    bad_generator = build_embedding_generator(
        IDENTITY,
        encoder,
        profile_config=EmbeddingProfileConfig(
            EmbeddingFormatSpec("Q: ", "passage: ", 256), True, SimilarityMetric.COSINE
        ),
    )
    retriever = ChunkRetriever(embedder=bad_generator, store=store)
    with pytest.raises(EmbeddingIncompatibleError):
        retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=make_scope(), top_k=5))
    assert encoder.batches == []
    _ingest(generator, store, make_scope(), pdf=True)  # generator/store remain usable


def test_candidate_namespace_isolation_via_retriever() -> None:
    _, generator, store, retriever = _setup(SimilarityMetric.DOT_NORMALIZED)
    scope_a = make_scope()
    scope_b = make_scope(candidate_scope="scope-" + "e" * 32)
    _ingest(generator, store, scope_a, pdf=True)

    result = retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope_b, top_k=10))
    assert result.evidence == ()
    assert result.scope is scope_b
    assert CANDIDATE_SCOPE not in str(result.redacted_dict())


def test_corrupted_evidence_fails_integrity_via_service() -> None:
    _, generator, store, _ = _setup(SimilarityMetric.COSINE)
    scope = make_scope()
    _ingest(generator, store, scope, pdf=True)

    class _TamperingResolver:
        def resolve(self, chunk_ids, *, scope):
            chunks = store.resolve(chunk_ids, scope=scope)
            tampered = replace(chunks[0])
            object.__setattr__(tampered, "content_sha256", "0" * 64)
            return (tampered, *chunks[1:])

    retriever = ChunkRetriever(
        embedder=generator, store=store, resolver=_TamperingResolver()
    )
    with pytest.raises(EvidenceIntegrityError):
        retriever.retrieve(RetrievalQuery(text=QUERY_TEXT, scope=scope, top_k=10))
