"""Unit tests for production ingestion contracts."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from backend.schemas.ingestion import (
    BlockType,
    Chunk,
    ChunkMetadata,
    DocumentBlock,
    DocumentFormat,
    DocumentInput,
    DocumentRequest,
    EmbeddedDocument,
    EmbeddingIdentity,
    IndexingReceipt,
    IngestionResult,
    ParsedDocument,
    ParsingWarning,
    ParsingWarningCode,
    ParserIdentity,
    SourceType,
)

from conftest import request_for

DOC_ID = "doc-" + "a" * 32
BLOCK_ID = f"{DOC_ID}:b0000"


def test_request_rejects_server_owned_fields_and_invalid_values() -> None:
    with pytest.raises(TypeError):
        DocumentRequest(  # type: ignore[call-arg]
            document_id=DOC_ID,
            source_type=SourceType.CV,
            filename="cv.pdf",
            format=DocumentFormat.PDF,
            content=b"%PDF-1.7\n",
        )
    with pytest.raises(ValueError):
        DocumentRequest(SourceType.CV, "cv.pdf", "pdf", b"%PDF-1.7")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DocumentRequest(SourceType.CV, "cv.pdf", DocumentFormat.PDF, b"")
    with pytest.raises(ValueError):
        DocumentRequest(SourceType.CV, "cv.pdf", DocumentFormat.PDF, "text")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        request_for(b"%PDF-1.7", DocumentFormat.PDF, candidate_id="bad\x00id")
    with pytest.raises(ValueError):
        request_for(b"%PDF-1.7", DocumentFormat.PDF, filename="bad\nname.pdf")


def test_request_digest_and_sanitized_dict() -> None:
    request = request_for(b"%PDF-1.7\n", DocumentFormat.PDF, candidate_id="opaque-123")
    assert request.source_sha256 == hashlib.sha256(request.content).hexdigest()
    description = request.as_dict()
    assert description["source_sha256"] == request.source_sha256
    assert "content" not in description
    assert "candidate_id" not in description
    assert "opaque-123" not in str(description)


def test_document_input_computes_digest_and_rejects_spoofing() -> None:
    content = b"%PDF-1.7\n"
    document = DocumentInput(
        document_id=DOC_ID,
        source_type=SourceType.CV,
        filename="cv.pdf",
        format=DocumentFormat.PDF,
        content=content,
    )
    assert document.source_sha256 == hashlib.sha256(content).hexdigest()
    with pytest.raises(ValueError):
        DocumentInput(
            document_id=DOC_ID,
            source_type=SourceType.CV,
            filename="cv.pdf",
            format=DocumentFormat.PDF,
            content=content,
            source_sha256="0" * 64,
        )
    with pytest.raises(ValueError):
        DocumentInput(
            document_id="not-a-doc-id",
            source_type=SourceType.CV,
            filename="cv.pdf",
            format=DocumentFormat.PDF,
            content=content,
        )


def test_parsed_document_and_block_invariants() -> None:
    parser = ParserIdentity("test-parser", "1.0.0")
    block = DocumentBlock(
        block_id=BLOCK_ID,
        index=0,
        text="Built REST APIs in Python.",
        block_type=BlockType.PARAGRAPH,
        section="Experience",
        page=1,
    )
    parsed = ParsedDocument(
        document_id=DOC_ID,
        source_type=SourceType.CV,
        format=DocumentFormat.PDF,
        source_sha256="a" * 64,
        parser=parser,
        blocks=(block,),
        warnings=(ParsingWarning(ParsingWarningCode.EMPTY_PAGE, page=2),),
    )
    assert parsed.as_dict()["block_count"] == 1
    assert parsed.warnings[0].message == "A page contained no extractable text."
    with pytest.raises(ValueError):
        DocumentBlock(block_id=BLOCK_ID, index=0, text="bad\ttext", block_type=BlockType.PARAGRAPH)
    with pytest.raises(ValueError):
        ParsedDocument(
            document_id=DOC_ID,
            source_type=SourceType.CV,
            format=DocumentFormat.PDF,
            source_sha256="a" * 64,
            parser=parser,
            blocks=(),
        )
    with pytest.raises(ValueError):
        ParsedDocument(
            document_id=DOC_ID,
            source_type=SourceType.CV,
            format=DocumentFormat.PDF,
            source_sha256="a" * 64,
            parser=parser,
            blocks=(
                DocumentBlock(BLOCK_ID, 1, "text", BlockType.PARAGRAPH),
            ),
        )


def test_chunk_deterministic_identity_and_flat_metadata() -> None:
    parser = ParserIdentity("test-parser", "1.0.0")
    chunk = Chunk(
        document_id=DOC_ID,
        source_type=SourceType.CV,
        chunk_index=0,
        text="Built REST APIs in Python.",
        source_blocks=(BLOCK_ID,),
        section="Experience",
        page_start=1,
        page_end=2,
    )
    expected_id = "chk-" + hashlib.sha256(
        f"{DOC_ID}|0|{chunk.text}".encode("utf-8")
    ).hexdigest()[:16]
    assert chunk.chunk_id == expected_id
    assert chunk.content_sha256 == hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
    metadata = chunk.to_metadata(parser).as_dict()
    assert set(metadata) == {
        "chunk_id",
        "document_id",
        "source_type",
        "chunk_index",
        "section",
        "page_start",
        "page_end",
        "source_blocks",
        "content_sha256",
        "parser_name",
        "parser_version",
        "schema_version",
        "source_url",
    }
    assert all(isinstance(value, (str, int)) for value in metadata.values())
    assert metadata["source_url"] == ""
    assert metadata["source_blocks"] == BLOCK_ID
    assert metadata["page_end"] == 2
    with pytest.raises(ValueError):
        Chunk(
            document_id=DOC_ID,
            source_type=SourceType.CV,
            chunk_index=0,
            text="hello",
            source_blocks=(),
        )
    with pytest.raises(ValueError):
        ChunkMetadata(  # type: ignore[call-arg]
            chunk_id=chunk.chunk_id,
            document_id=DOC_ID,
            source_type="cv",
            chunk_index=0,
            section="",
            page_start=2,
            page_end=1,
            source_blocks=BLOCK_ID,
            content_sha256=chunk.content_sha256,
            parser_name="test-parser",
            parser_version="1.0.0",
        )


def test_ingestion_result_is_immutable_and_sanitized() -> None:
    result = IngestionResult(
        document_id=DOC_ID,
        source_sha256="a" * 64,
        parser=ParserIdentity("test-parser", "1.0.0"),
        chunk_count=1,
        warnings=(),
        indexed=False,
    )
    assert result.as_dict()["chunk_count"] == 1
    assert result.as_dict()["embedding"] is None
    assert result.as_dict()["receipt"] is None
    with pytest.raises(Exception):
        result.chunk_count = 2  # type: ignore[misc]


def test_ingestion_result_reports_embedding_and_receipt() -> None:
    identity = EmbeddingIdentity("injected", "rev-1", 3)
    chunk = Chunk(
        document_id=DOC_ID,
        source_type=SourceType.CV,
        chunk_index=0,
        text="Built REST APIs.",
        source_blocks=(BLOCK_ID,),
    )
    receipt = IndexingReceipt(DOC_ID, (chunk.chunk_id,), identity)
    result = IngestionResult(
        document_id=DOC_ID,
        source_sha256="a" * 64,
        parser=ParserIdentity("test-parser", "1.0.0"),
        chunk_count=1,
        warnings=(),
        indexed=True,
        embedding=identity,
        receipt=receipt,
    )
    assert result.as_dict()["embedding"] == identity.as_dict()
    assert result.as_dict()["receipt"] == receipt.as_dict()


def test_embedded_document_owns_defensive_read_only_vectors() -> None:
    parser = ParserIdentity("test-parser", "1.0.0")
    identity = EmbeddingIdentity("injected", "rev-1", 2)
    chunk = Chunk(
        document_id=DOC_ID,
        source_type=SourceType.CV,
        chunk_index=0,
        text="Built REST APIs.",
        source_blocks=(BLOCK_ID,),
    )
    metadata = chunk.to_metadata(parser)
    source = np.array([[0.25, 0.75]], dtype=np.float32)
    embedded = EmbeddedDocument(
        document_id=DOC_ID,
        source_sha256="a" * 64,
        parser=parser,
        embedding=identity,
        chunks=(chunk,),
        vectors=source,
        metadata=(metadata,),
    )
    source[0, 0] = 99.0
    assert embedded.vectors[0, 0] == 0.25
    assert embedded.vectors.dtype == np.float64
    assert not embedded.vectors.flags.writeable
    assert embedded.dimensions == 2
    summary = embedded.as_dict()
    assert summary["chunk_count"] == 1
    assert summary["embedding"] == identity.as_dict()
    assert "vectors" not in summary
    assert "Built REST APIs." not in str(summary)


def test_embedded_document_rejects_misalignment() -> None:
    parser = ParserIdentity("test-parser", "1.0.0")
    identity = EmbeddingIdentity("injected", "rev-1", 2)
    chunk = Chunk(
        document_id=DOC_ID,
        source_type=SourceType.CV,
        chunk_index=0,
        text="Built REST APIs.",
        source_blocks=(BLOCK_ID,),
    )
    metadata = chunk.to_metadata(parser)
    for vectors, metadata_tuple in (
        (np.ones((2, 2)), (metadata,)),
        (np.ones((1, 3)), (metadata,)),
        (np.ones((1, 2)), ()),
        (np.array([[np.nan, 1.0]]), (metadata,)),
    ):
        with pytest.raises(ValueError):
            EmbeddedDocument(
                document_id=DOC_ID,
                source_sha256="a" * 64,
                parser=parser,
                embedding=identity,
                chunks=(chunk,),
                vectors=vectors,
                metadata=metadata_tuple,
            )


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        " " * 10,
        "https://" + "a" * 2_100,
        "ftp://example.com/page",
        "file:///etc/passwd",
        "https://user:pass@example.com/page",
        "https://@example.com/page",
        "https://example.com/page#fragment",
        "https://example.com/\n",
        "https://example.com/\u202e",
        "https://example.com/\u00a0",
        "https://",
        123,
    ],
)
def test_source_url_validation_rejects_unsafe_values(bad_url: object) -> None:
    """All ingestion contracts reject unsafe or malformed source URLs."""
    with pytest.raises(ValueError, match="source_url"):
        DocumentRequest(
            source_type=SourceType.EMPLOYER,
            filename="page.html",
            format=DocumentFormat.HTML,
            content=b"<html><body>Hello</body></html>",
            source_url=bad_url,  # type: ignore[arg-type]
        )


def test_source_url_optional_defaults_and_metadata_propagation() -> None:
    """None is valid, and source_url flows into flat chunk metadata."""
    url = "https://careers.example.com/jobs?lang=en"
    request = DocumentRequest(
        source_type=SourceType.EMPLOYER,
        filename="jobs.html",
        format=DocumentFormat.HTML,
        content=b"<html><body>Hello</body></html>",
        source_url=url,
    )
    assert request.as_dict()["source_url"] == url
    document = DocumentInput(
        document_id=DOC_ID,
        source_type=request.source_type,
        filename=request.filename,
        format=request.format,
        content=request.content,
        source_url=request.source_url,
    )
    assert document.as_dict()["source_url"] == url
    chunk = Chunk(
        document_id=DOC_ID,
        source_type=SourceType.EMPLOYER,
        chunk_index=0,
        text="Hello",
        source_blocks=(BLOCK_ID,),
        source_url=url,
    )
    assert chunk.as_dict()["source_url"] == url
    assert chunk.to_metadata(ParserIdentity("test-parser", "1.0.0")).as_dict()[
        "source_url"
    ] == url
    with pytest.raises(ValueError, match="source_url"):
        ChunkMetadata(  # type: ignore[call-arg]
            chunk_id=chunk.chunk_id,
            document_id=DOC_ID,
            source_type="employer",
            chunk_index=0,
            section="",
            page_start=0,
            page_end=0,
            source_blocks=BLOCK_ID,
            content_sha256=chunk.content_sha256,
            parser_name="test-parser",
            parser_version="1.0.0",
            source_url="http://admin:secret@example.com/",
        )


def test_cv_documents_reject_non_none_source_url() -> None:
    """CV provenance never accepts a web source URL at any schema boundary."""
    url = "https://careers.example.com/jobs"
    with pytest.raises(ValueError, match="source_url"):
        DocumentRequest(
            source_type=SourceType.CV,
            filename="cv.pdf",
            format=DocumentFormat.PDF,
            content=b"%PDF-1.7\ncontent",
            source_url=url,
        )
    with pytest.raises(ValueError, match="source_url"):
        DocumentInput(
            document_id=DOC_ID,
            source_type=SourceType.CV,
            filename="cv.pdf",
            format=DocumentFormat.PDF,
            content=b"%PDF-1.7\ncontent",
            source_url=url,
        )
    # CV requests with no source URL remain valid.
    assert DocumentRequest(
        source_type=SourceType.CV,
        filename="cv.pdf",
        format=DocumentFormat.PDF,
        content=b"%PDF-1.7\ncontent",
    ).source_url is None


def test_chunk_metadata_empty_sentinel_round_trip() -> None:
    """ChunkMetadata.as_dict() can be reconstructed safely for both None and URLs."""
    parser = ParserIdentity("test-parser", "1.0.0")
    chunk = Chunk(
        document_id=DOC_ID,
        source_type=SourceType.EMPLOYER,
        chunk_index=0,
        text="Hello",
        source_blocks=(BLOCK_ID,),
    )
    empty_payload = chunk.to_metadata(parser).as_dict()
    assert empty_payload["source_url"] == ""
    reconstructed = ChunkMetadata(**empty_payload)
    assert reconstructed.source_url is None
    assert reconstructed.as_dict() == empty_payload

    url = "https://careers.example.com/openings"
    url_chunk = Chunk(
        document_id=DOC_ID,
        source_type=SourceType.EMPLOYER,
        chunk_index=0,
        text="Hello",
        source_blocks=(BLOCK_ID,),
        source_url=url,
    )
    url_payload = url_chunk.to_metadata(parser).as_dict()
    assert ChunkMetadata(**url_payload).source_url == url

    # Invalid non-empty source URLs are still rejected at ChunkMetadata.
    with pytest.raises(ValueError, match="source_url"):
        ChunkMetadata(**{**empty_payload, "source_url": "ftp://example.com/"})
    with pytest.raises(ValueError, match="source_url"):
        ChunkMetadata(**{**empty_payload, "source_url": "https://user:pw@example.com/"})


def test_block_id_pattern_accepts_five_or_more_digits() -> None:
    """Block IDs beyond 9,999 blocks remain deterministic and valid."""
    from backend.schemas.ingestion import DocumentBlock

    block = DocumentBlock(
        block_id=f"{DOC_ID}:b10000",
        index=10_000,
        text="Later block.",
        block_type=BlockType.PARAGRAPH,
    )
    assert block.block_id == f"{DOC_ID}:b10000"
    assert block.block_id.startswith(f"{DOC_ID}:b")
