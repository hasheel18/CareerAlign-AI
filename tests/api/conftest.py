"""In-memory synthetic documents and FastAPI test client fixtures.

No real candidate data, model weights, network calls, or filesystem persistence
are used. Document builders mirror the minimal synthetic structures used by the
ingestion tests.
"""

from __future__ import annotations

import sys
import zipfile
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from docx import Document as DocxDocument
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from backend.api.main import create_app
from backend.ingestion.config import IngestionConfig
from backend.ingestion.pipeline import DocumentIngestor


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


def make_encrypted_pdf() -> bytes:
    """Build a password-protected PDF using pypdf."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("synthetic-password")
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


def make_zip(entries: dict[str, bytes]) -> bytes:
    """Build a ZIP archive from explicit entry names and bytes."""
    output = BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return output.getvalue()


def mark_zip_encrypted(archive_bytes: bytes) -> bytes:
    """Set the general-purpose encrypted bit in local and central headers."""
    data = bytearray(archive_bytes)
    local = data.find(b"PK\x03\x04")
    central = data.find(b"PK\x01\x02")
    assert local >= 0 and central >= 0
    data[local + 6] |= 0x1
    data[central + 8] |= 0x1
    return bytes(data)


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


@pytest.fixture
def api_config() -> IngestionConfig:
    """Default ingestion limits used by the API under test."""
    return IngestionConfig()


@pytest.fixture
def app(api_config: IngestionConfig):
    """FastAPI application with an isolated, no-embedder DocumentIngestor."""
    return create_app(DocumentIngestor(config=api_config), config=api_config)


@pytest.fixture
def client(app) -> TestClient:
    """Synchronous HTTP client bound to the test application."""
    return TestClient(app)


def post_upload(client: TestClient, content: bytes, filename: str):
    """POST one synthetic multipart file upload to the ingestion endpoint."""
    return client.post(
        "/api/v1/ingestion/documents",
        files={"file": (filename, content, "application/octet-stream")},
    )
