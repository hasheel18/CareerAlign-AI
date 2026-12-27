"""Synthetic document builders and port test doubles for ingestion tests.

All fixtures are generated in memory; no real candidate data, model weights,
network calls, or filesystem persistence are used.
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from collections.abc import Callable, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from docx import Document as DocxDocument
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from backend.ingestion.ports import (
    EmbeddingIdentity,
    EmbeddingRole,
    IndexingReceipt,
)
from backend.schemas.ingestion import Chunk, ChunkMetadata, DocumentFormat, DocumentRequest, SourceType


def make_pdf(pages: Sequence[Sequence[str]]) -> bytes:
    """Build a minimal valid PDF with page-wise text lines using standard fonts."""
    writer = PdfWriter()
    for lines in pages:
        page = writer.add_blank_page(width=612, height=792)
        operations = [b"BT", b"/F1 12 Tf", b"50 750 Td"]
        for index, line in enumerate(lines):
            if index:
                operations.append(b"0 -20 Td")
            operations.append(b"(" + line.encode("latin-1") + b") Tj")
        operations.append(b"ET")
        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(operations))
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {
                        NameObject("/F1"): DictionaryObject(
                            {
                                NameObject("/Type"): NameObject("/Font"),
                                NameObject("/Subtype"): NameObject("/Type1"),
                                NameObject("/BaseFont"): NameObject("/Helvetica"),
                            }
                        )
                    }
                )
            }
        )
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def make_docx(
    paragraphs: Sequence[tuple[str, str | None]],
    table_rows: Sequence[Sequence[str]] = (),
) -> bytes:
    """Build a synthetic DOCX with styled paragraphs and optional trailing table."""
    doc = DocxDocument()
    for text, style in paragraphs:
        doc.add_paragraph(text, style=style)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=max(len(row) for row in table_rows))
        for row_index, row in enumerate(table_rows):
            for col_index, value in enumerate(row):
                table.cell(row_index, col_index).text = value
    output = BytesIO()
    doc.save(output)
    return output.getvalue()


def make_zip(entries: dict[str, bytes], *, compression: int = zipfile.ZIP_DEFLATED) -> bytes:
    """Build a ZIP archive from explicit entry names and bytes."""
    output = BytesIO()
    with zipfile.ZipFile(output, "w", compression=compression) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return output.getvalue()


def minimal_docx_zip(
    *,
    extra_entries: dict[str, bytes] | None = None,
    omit: set[str] | None = None,
) -> bytes:
    """Return a minimal schema-valid OOXML package for archive-safety tests."""
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body>"
        "</w:document>"
    )
    entries = {
        "[Content_Types].xml": content_types.encode("utf-8"),
        "_rels/.rels": rels.encode("utf-8"),
        "word/document.xml": document_xml.encode("utf-8"),
    }
    if extra_entries:
        entries.update(extra_entries)
    if omit:
        for key in omit:
            entries.pop(key, None)
    return make_zip(entries)


def request_for(
    content: bytes,
    format: DocumentFormat,
    *,
    filename: str | None = None,
    candidate_id: str | None = None,
) -> DocumentRequest:
    """Build a CV DocumentRequest with a safe synthetic filename."""
    name = filename or ("sample.pdf" if format == DocumentFormat.PDF else "sample.docx")
    return DocumentRequest(
        source_type=SourceType.CV,
        filename=name,
        format=format,
        content=content,
        candidate_id=candidate_id,
    )


class StubEmbeddingGenerator:
    """Deterministic embedding test double with no model loading."""

    def __init__(
        self,
        *,
        dimension: int = 4,
        fail: bool = False,
        override: np.ndarray | None = None,
    ) -> None:
        self.identity = EmbeddingIdentity(
            model_id="stub-embedder", revision="test-1", dimension=dimension
        )
        self.calls: list[tuple[tuple[str, ...], EmbeddingRole]] = []
        self._fail = fail
        self._override = override

    def embed(self, texts: Sequence[str], *, role: EmbeddingRole) -> np.ndarray:
        self.calls.append((tuple(texts), role))
        if self._fail:
            raise RuntimeError("stub encoder failure with secret-like text")
        if self._override is not None:
            return self._override
        rows = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            rows.append([(digest[i % len(digest)] / 255.0) for i in range(self.identity.dimension)])
        return np.asarray(rows, dtype=np.float64)


class InMemoryChunkSink:
    """In-memory vector sink test double; no transactional claims."""

    def __init__(self, *, fail: bool = False) -> None:
        self.records: dict[str, tuple[tuple[Chunk, ...], np.ndarray, tuple[ChunkMetadata, ...]]] = {}
        self.deleted: list[str] = []
        self._fail = fail

    def upsert(
        self,
        document_id: str,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        metadata: Sequence[ChunkMetadata],
    ) -> IndexingReceipt:
        if self._fail:
            raise RuntimeError("stub sink failure with private payload")
        self.records[document_id] = (tuple(chunks), vectors.copy(), tuple(metadata))
        return IndexingReceipt(
            document_id=document_id,
            indexed_chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
            embedding=EmbeddingIdentity("stub-embedder", "test-1", vectors.shape[1]),
        )

    def delete(self, document_id: str) -> None:
        self.deleted.append(document_id)
        self.records.pop(document_id, None)


@pytest.fixture
def pdf_bytes() -> bytes:
    """Synthetic two-page CV PDF with a heading and an empty second page."""
    return make_pdf([["Summary", "Built REST services in Python."], []])


@pytest.fixture
def docx_bytes() -> bytes:
    """Synthetic DOCX CV with heading, paragraph, list item, and table row."""
    return make_docx(
        paragraphs=[
            ("Experience", "Heading 1"),
            ("Built REST services in Python.", None),
            ("Reviewed pull requests.", "List Bullet"),
        ],
        table_rows=[("Project", "Year")],
    )


class ParserFactoryStub:
    """Callable parser registry double supporting per-format overrides."""

    def __init__(self, parsers: dict[DocumentFormat, Any]) -> None:
        self.parsers = parsers
        self.requested: list[DocumentFormat] = []

    def __call__(self, format: DocumentFormat) -> Any:
        self.requested.append(format)
        try:
            return self.parsers[format]
        except KeyError as exc:
            raise LookupError("no parser") from exc


def stub_parser_factory(
    parser: Any, *, format: DocumentFormat = DocumentFormat.PDF
) -> Callable[[DocumentFormat], Any]:
    """Return a parser registry double that always returns ``parser``."""
    return ParserFactoryStub({format: parser})
