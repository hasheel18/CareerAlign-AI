"""Pipeline orchestration and port-conformance tests with test doubles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.ingestion.config import ChunkingConfig, IngestionConfig
from backend.ingestion.errors import (
    EmbeddingFailedError,
    EmbeddingNotConfiguredError,
    ErrorCode,
    IndexingFailedError,
    IndexingNotConfiguredError,
    IngestionError,
    ParserError,
)
from backend.ingestion.parsers import build_parser
from backend.ingestion.pipeline import DocumentIngestor
from backend.ingestion.ports import (
    ChunkIndexSink,
    DocumentParser,
    EmbeddingGenerator,
)
from backend.schemas.ingestion import DocumentFormat, EmbeddedDocument

from conftest import (
    InMemoryChunkSink,
    ParserFactoryStub,
    StubEmbeddingGenerator,
    request_for,
)


def test_ingest_generates_server_ids_and_dispatches_formats(
    pdf_bytes: bytes, docx_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    ingestor = DocumentIngestor()
    pdf_result = ingestor.ingest(
        request_for(pdf_bytes, DocumentFormat.PDF, candidate_id="opaque-candidate")
    )
    docx_result = ingestor.ingest(request_for(docx_bytes, DocumentFormat.DOCX))
    assert pdf_result.document_id != docx_result.document_id
    assert pdf_result.document_id.startswith("doc-")
    assert pdf_result.indexed is False
    assert pdf_result.parser.name == "pypdf-pdf-parser"
    assert docx_result.parser.name == "python-docx-docx-parser"
    assert [warning.code.value for warning in pdf_result.warnings] == ["empty_page"]
    assert "opaque-candidate" not in str(pdf_result.as_dict())
    assert list(tmp_path.iterdir()) == []


def test_ingest_with_injected_embedding_and_sink(pdf_bytes: bytes) -> None:
    embedder = StubEmbeddingGenerator(dimension=4)
    sink = InMemoryChunkSink()
    ingestor = DocumentIngestor(
        chunking_config=ChunkingConfig(target_chars=60, overlap_chars=10),
        embedder=embedder,
        sink=sink,
    )
    result = ingestor.ingest(request_for(pdf_bytes, DocumentFormat.PDF))
    assert result.indexed is True
    assert result.embedding == embedder.identity
    assert result.receipt is not None
    assert result.receipt.document_id == result.document_id
    assert len(embedder.calls) == 1
    texts, role = embedder.calls[0]
    assert role == "document"
    assert len(texts) == result.chunk_count
    assert result.document_id in sink.records
    chunks, vectors, metadata = sink.records[result.document_id]
    assert vectors.shape == (result.chunk_count, 4)
    assert len(metadata) == len(chunks) == result.chunk_count
    assert all(item.document_id == result.document_id for item in metadata)
    assert all(item.chunk_id == chunk.chunk_id for item, chunk in zip(metadata, chunks))


def test_require_indexing_without_ports_fails_explicitly(pdf_bytes: bytes) -> None:
    with pytest.raises(IndexingNotConfiguredError) as exc:
        DocumentIngestor().ingest(request_for(pdf_bytes, DocumentFormat.PDF), require_indexing=True)
    assert exc.value.code == ErrorCode.INDEXING_NOT_CONFIGURED
    with pytest.raises(ValueError):
        DocumentIngestor(sink=InMemoryChunkSink())


def test_parser_embedding_and_sink_failures_are_sanitized(pdf_bytes: bytes) -> None:
    class FailingParser:
        identity = build_parser(DocumentFormat.PDF).identity
        supported_format = DocumentFormat.PDF

        def parse(self, document, config):
            raise RuntimeError("private CV text leaked from native parser")

    ingestor = DocumentIngestor(parsers=ParserFactoryStub({DocumentFormat.PDF: FailingParser()}))
    with pytest.raises(ParserError) as exc:
        ingestor.ingest(request_for(pdf_bytes, DocumentFormat.PDF))
    assert "private CV text" not in str(exc.value)
    assert exc.value.info.document_id.startswith("doc-")

    failing_embedder = StubEmbeddingGenerator(fail=True)
    with pytest.raises(EmbeddingFailedError) as exc:
        DocumentIngestor(embedder=failing_embedder, sink=InMemoryChunkSink()).ingest(
            request_for(pdf_bytes, DocumentFormat.PDF)
        )
    assert "secret-like" not in str(exc.value)

    invalid_vectors = np.array([[np.nan, 1.0, 2.0, 3.0]])
    with pytest.raises(EmbeddingFailedError):
        DocumentIngestor(
            embedder=StubEmbeddingGenerator(override=invalid_vectors),
            sink=InMemoryChunkSink(),
        ).ingest(request_for(pdf_bytes, DocumentFormat.PDF))

    with pytest.raises(IndexingFailedError) as exc:
        DocumentIngestor(
            embedder=StubEmbeddingGenerator(), sink=InMemoryChunkSink(fail=True)
        ).ingest(request_for(pdf_bytes, DocumentFormat.PDF))
    assert "private payload" not in str(exc.value)


def test_ingest_with_embedder_only_does_not_generate_vectors(pdf_bytes: bytes) -> None:
    embedder = StubEmbeddingGenerator()
    ingestor = DocumentIngestor(embedder=embedder)
    result = ingestor.ingest(request_for(pdf_bytes, DocumentFormat.PDF))
    assert result.indexed is False
    assert result.embedding is None
    assert result.receipt is None
    assert embedder.calls == []

    with pytest.raises(IndexingNotConfiguredError):
        ingestor.ingest(request_for(pdf_bytes, DocumentFormat.PDF), require_indexing=True)
    assert embedder.calls == []


def test_ingest_embedded_is_explicit_and_does_not_call_sink(pdf_bytes: bytes) -> None:
    embedder = StubEmbeddingGenerator(dimension=4)
    sink = InMemoryChunkSink()
    ingestor = DocumentIngestor(
        chunking_config=ChunkingConfig(target_chars=60, overlap_chars=10),
        embedder=embedder,
        sink=sink,
    )
    embedded = ingestor.ingest_embedded(request_for(pdf_bytes, DocumentFormat.PDF))
    assert isinstance(embedded, EmbeddedDocument)
    assert sink.records == {}
    assert len(embedder.calls) == 1
    assert embedded.embedding == embedder.identity
    assert embedded.vectors.shape == (embedded.as_dict()["chunk_count"], 4)
    assert not embedded.vectors.flags.writeable
    assert [item.chunk_id for item in embedded.metadata] == [
        chunk.chunk_id for chunk in embedded.chunks
    ]

    embedder_only = DocumentIngestor(embedder=StubEmbeddingGenerator())
    assert isinstance(
        embedder_only.ingest_embedded(request_for(pdf_bytes, DocumentFormat.PDF)),
        EmbeddedDocument,
    )


def test_ingest_embedded_requires_embedder(pdf_bytes: bytes) -> None:
    with pytest.raises(EmbeddingNotConfiguredError) as exc:
        DocumentIngestor().ingest_embedded(request_for(pdf_bytes, DocumentFormat.PDF))
    assert exc.value.code == ErrorCode.EMBEDDING_NOT_CONFIGURED
    with pytest.raises(ValueError):
        DocumentIngestor(sink=InMemoryChunkSink())


def test_port_conformance_with_test_doubles() -> None:
    assert isinstance(build_parser(DocumentFormat.PDF), DocumentParser)
    assert isinstance(StubEmbeddingGenerator(), EmbeddingGenerator)
    assert isinstance(InMemoryChunkSink(), ChunkIndexSink)
