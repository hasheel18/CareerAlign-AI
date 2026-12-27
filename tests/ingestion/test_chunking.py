"""Deterministic, section-aware chunking tests."""

from __future__ import annotations

import pytest

from backend.ingestion.chunking import chunk_document
from backend.ingestion.config import ChunkingConfig, IngestionConfig
from backend.ingestion.errors import ChunkingError
from backend.ingestion.parsers import build_parser
from backend.schemas.ingestion import (
    BlockType,
    DocumentBlock,
    DocumentFormat,
    DocumentInput,
    ParsedDocument,
    ParserIdentity,
    SourceType,
)

from conftest import make_pdf

DOC_ID = "doc-" + "c" * 32
PARSER = ParserIdentity("stub-parser", "1.0.0")


def _parsed_from_pdf(text: str) -> ParsedDocument:
    document = DocumentInput(
        document_id=DOC_ID,
        source_type=SourceType.CV,
        filename="cv.pdf",
        format=DocumentFormat.PDF,
        content=make_pdf([[text]]),
    )
    return build_parser(DocumentFormat.PDF).parse(document, IngestionConfig())


def _parsed_with_sections() -> ParsedDocument:
    blocks = (
        DocumentBlock(
            f"{DOC_ID}:b0000", 0, "Summary", BlockType.HEADING, "Summary", 1
        ),
        DocumentBlock(
            f"{DOC_ID}:b0001",
            1,
            "alpha beta gamma delta epsilon zeta eta theta",
            BlockType.PARAGRAPH,
            "Summary",
            1,
        ),
        DocumentBlock(
            f"{DOC_ID}:b0002", 2, "Experience", BlockType.HEADING, "Experience", 2
        ),
        DocumentBlock(
            f"{DOC_ID}:b0003",
            3,
            "iota kappa lambda mu nu xi omicron",
            BlockType.PARAGRAPH,
            "Experience",
            2,
        ),
    )
    return ParsedDocument(
        document_id=DOC_ID,
        source_type=SourceType.CV,
        format=DocumentFormat.PDF,
        source_sha256="a" * 64,
        parser=PARSER,
        blocks=blocks,
    )


def test_chunking_is_deterministic_and_respects_config() -> None:
    parsed = _parsed_with_sections()
    config = ChunkingConfig(target_chars=30, overlap_chars=10)
    first = chunk_document(parsed, config)
    second = chunk_document(parsed, config)
    assert [chunk.as_dict() for chunk in first] == [chunk.as_dict() for chunk in second]
    assert len(first) > 1
    different = chunk_document(parsed, ChunkingConfig(target_chars=1000, overlap_chars=0))
    assert len(different) < len(first)


def test_chunks_never_split_words_and_apply_overlap() -> None:
    parsed = _parsed_with_sections()
    chunks = chunk_document(parsed, ChunkingConfig(target_chars=30, overlap_chars=10))
    source_words = {
        word for block in parsed.blocks for word in block.text.split()
    }
    for chunk in chunks:
        assert all(word in source_words for word in chunk.text.split())
        assert len(chunk.source_blocks) >= 1
        assert all(block_id.startswith(DOC_ID) for block_id in chunk.source_blocks)
    overlap_words = set(chunks[0].text.split()) & set(chunks[1].text.split())
    assert overlap_words


def test_section_changes_flush_without_cross_section_chunks() -> None:
    parsed = _parsed_with_sections()
    chunks = chunk_document(parsed, ChunkingConfig(target_chars=1000, overlap_chars=150))
    assert len(chunks) == 2
    assert chunks[0].section == "Summary"
    assert chunks[1].section == "Experience"
    assert chunks[0].source_blocks == (f"{DOC_ID}:b0000", f"{DOC_ID}:b0001")
    assert chunks[1].source_blocks == (f"{DOC_ID}:b0002", f"{DOC_ID}:b0003")
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 1)
    assert (chunks[1].page_start, chunks[1].page_end) == (2, 2)
    metadata = chunks[0].to_metadata(PARSER).as_dict()
    assert metadata["section"] == "Summary"
    assert metadata["source_blocks"] == ",".join(chunks[0].source_blocks)


def test_default_chunking_traces_blocks_and_pages() -> None:
    text = "Built REST services in Python with FastAPI and PostgreSQL. " * 25
    parsed = _parsed_from_pdf(text)
    chunks = chunk_document(parsed)
    assert len(chunks) > 1
    assert all(chunk.section is None for chunk in chunks)
    assert all(chunk.page_start == 1 and chunk.page_end == 1 for chunk in chunks)
    all_block_ids = {block.block_id for block in parsed.blocks}
    assert all(set(chunk.source_blocks) <= all_block_ids for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_chunking_rejects_invalid_inputs() -> None:
    with pytest.raises(ChunkingError):
        chunk_document("not a parsed document")  # type: ignore[arg-type]
    with pytest.raises(ChunkingError):
        chunk_document(_parsed_with_sections(), "invalid-config")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ChunkingConfig(target_chars=100, overlap_chars=100)
