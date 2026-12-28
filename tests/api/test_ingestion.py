"""Valid and invalid document upload tests through the HTTP API."""

from __future__ import annotations

import hashlib
import re
from tempfile import SpooledTemporaryFile

import pytest
from fastapi.testclient import TestClient
from starlette.formparsers import MultiPartParser

from backend.api.main import create_app
from backend.ingestion.config import IngestionConfig
from backend.ingestion.pipeline import DocumentIngestor

from conftest import (
    make_encrypted_pdf,
    make_zip,
    mark_zip_encrypted,
    post_upload,
)

_DOC_ID_PATTERN = re.compile(r"^doc-[0-9a-f]{32}$")
_UNACCEPTED_FIELD_VALUE = "opaque-unaccepted-field-value"


def test_valid_pdf_upload_returns_sanitized_summary(pdf_bytes: bytes, client: TestClient) -> None:
    response = post_upload(client, pdf_bytes, "sample.pdf")
    assert response.status_code == 200
    payload = response.json()
    assert _DOC_ID_PATTERN.fullmatch(payload["document_id"])
    assert payload["source_sha256"] == hashlib.sha256(pdf_bytes).hexdigest()
    assert payload["parser"]["name"] == "pypdf-pdf-parser"
    assert payload["chunk_count"] >= 1
    assert payload["indexed"] is False
    assert payload["embedding"] is None
    assert payload["receipt"] is None
    assert [warning["code"] for warning in payload["warnings"]] == ["empty_page"]
    assert "Built REST services" not in response.text
    assert "content" not in payload


def test_valid_docx_upload_returns_sanitized_summary(docx_bytes: bytes, client: TestClient) -> None:
    response = post_upload(client, docx_bytes, "sample.docx")
    assert response.status_code == 200
    payload = response.json()
    assert _DOC_ID_PATTERN.fullmatch(payload["document_id"])
    assert payload["source_sha256"] == hashlib.sha256(docx_bytes).hexdigest()
    assert payload["parser"]["name"] == "python-docx-docx-parser"
    assert payload["chunk_count"] >= 1
    assert payload["indexed"] is False
    assert "Built REST services" not in response.text
    assert "Project | Year" not in response.text


def test_extension_matching_is_case_insensitive(pdf_bytes: bytes, client: TestClient) -> None:
    assert post_upload(client, pdf_bytes, "SAMPLE.PDF").status_code == 200


def test_unaccepted_multipart_fields_are_not_used_or_echoed(
    pdf_bytes: bytes, client: TestClient
) -> None:
    response = client.post(
        "/api/v1/ingestion/documents",
        data={"candidate_id": _UNACCEPTED_FIELD_VALUE, "source_type": "employer"},
        files={"file": ("sample.pdf", pdf_bytes, "application/octet-stream")},
    )
    assert response.status_code == 200
    assert _UNACCEPTED_FIELD_VALUE not in response.text
    assert "employer" not in response.text


def test_empty_file_is_rejected_with_sanitized_error(client: TestClient) -> None:
    response = post_upload(client, b"", "empty.pdf")
    assert response.status_code == 400
    assert response.json()["error"] == {
        "code": "invalid_input",
        "stage": "validation",
        "message": "The document request is invalid.",
        "document_id": None,
    }


@pytest.mark.parametrize("filename", ["cv.txt", "cv.exe", "cv", "cv.pdf.zip"])
def test_unsupported_extension_is_rejected(
    pdf_bytes: bytes, client: TestClient, filename: str
) -> None:
    response = post_upload(client, pdf_bytes, filename)
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_format"
    assert response.json()["error"]["stage"] == "validation"


@pytest.mark.parametrize(
    ("content_kind", "filename"),
    [
        ("pdf", "mismatched.docx"),
        ("docx", "mismatched.pdf"),
        ("text", "mismatched.pdf"),
        ("text", "mismatched.docx"),
    ],
)
def test_mismatched_content_is_rejected_by_pipeline_validation(
    content_kind: str,
    filename: str,
    client: TestClient,
    docx_bytes: bytes,
    pdf_bytes: bytes,
) -> None:
    content = {"pdf": pdf_bytes, "docx": docx_bytes, "text": b"plain text content"}[
        content_kind
    ]
    response = post_upload(client, content, filename)
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "format_mismatch"


def test_oversized_upload_enforces_ten_megabyte_limit(client: TestClient) -> None:
    oversized = b"%PDF-1.7\n" + b"A" * (10 * 1024 * 1024)
    response = post_upload(client, oversized, "large.pdf")
    assert response.status_code == 413
    assert response.json()["error"] == {
        "code": "file_too_large",
        "stage": "validation",
        "message": "The document exceeds the configured size limit.",
        "document_id": None,
    }


def test_content_length_guard_rejects_before_multipart_parsing(client: TestClient) -> None:
    response = client.post(
        "/api/v1/ingestion/documents",
        headers={"Content-Length": str(10 * 1024 * 1024 + 1024 * 1024)},
        files={"file": ("never-parsed.pdf", b"%PDF-1.7\n", "application/octet-stream")},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"


def test_near_limit_upload_with_multipart_overhead_is_not_rejected_early(
    pdf_bytes: bytes,
) -> None:
    # File is under the limit, but Content-Length exceeds it due to multipart framing.
    config = IngestionConfig(max_file_bytes=1000)
    client = TestClient(create_app(DocumentIngestor(config=config), config=config))
    assert len(pdf_bytes) < config.max_file_bytes
    response = post_upload(client, pdf_bytes, "near_limit.pdf")
    assert response.status_code == 200
    assert response.json()["source_sha256"] == hashlib.sha256(pdf_bytes).hexdigest()


def test_bounded_read_uses_configured_limit_while_streaming() -> None:
    config = IngestionConfig(max_file_bytes=2048)
    client = TestClient(create_app(DocumentIngestor(config=config), config=config))
    response = post_upload(client, b"%PDF-1.7\n" + b"A" * 3000, "chunked.pdf")
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"


@pytest.mark.parametrize("expected_status", [200, 413])
def test_multipart_spooled_temporary_files_are_closed(
    monkeypatch: pytest.MonkeyPatch,
    pdf_bytes: bytes,
    expected_status: int,
) -> None:
    monkeypatch.setattr(MultiPartParser, "spool_max_size", 1)
    spools: list[SpooledTemporaryFile[bytes]] = []
    original_close = SpooledTemporaryFile.close

    def tracking_close(self: SpooledTemporaryFile[bytes]) -> None:
        spools.append(self)
        original_close(self)

    monkeypatch.setattr(SpooledTemporaryFile, "close", tracking_close)
    config = IngestionConfig(max_file_bytes=2048)
    client = TestClient(create_app(DocumentIngestor(config=config), config=config))
    content = pdf_bytes if expected_status == 200 else b"%PDF-1.7\n" + b"A" * 3000
    response = post_upload(client, content, "spooled.pdf")
    assert response.status_code == expected_status
    assert spools
    assert all(spool.closed for spool in spools)


def test_corrupt_pdf_is_rejected(client: TestClient) -> None:
    response = post_upload(client, b"%PDF-1.7\nnot a valid pdf", "corrupt.pdf")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "corrupt_document"
    assert response.json()["error"]["stage"] == "parsing"


def test_corrupt_docx_missing_required_part_is_rejected(client: TestClient) -> None:
    archive = make_zip(
        {
            "[Content_Types].xml": b"<Types>",
            "_rels/.rels": b"<Relationships>",
        }
    )
    response = post_upload(client, archive, "corrupt.docx")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "corrupt_document"


def test_corrupt_docx_malformed_xml_is_rejected(client: TestClient) -> None:
    archive = make_zip(
        {
            "[Content_Types].xml": b"<Types>",
            "_rels/.rels": b"<Relationships>",
            "word/document.xml": b"<broken",
        }
    )
    response = post_upload(client, archive, "corrupt.docx")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "corrupt_document"


def test_encrypted_pdf_is_rejected(client: TestClient) -> None:
    response = post_upload(client, make_encrypted_pdf(), "protected.pdf")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "encrypted_document"


def test_encrypted_docx_archive_is_rejected(docx_bytes: bytes, client: TestClient) -> None:
    response = post_upload(client, mark_zip_encrypted(docx_bytes), "protected.docx")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsafe_archive"


def test_invalid_filename_is_rejected_safely(pdf_bytes: bytes, client: TestClient) -> None:
    response = post_upload(client, pdf_bytes, "../outside.pdf")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_input"


def test_missing_file_returns_sanitized_error(client: TestClient) -> None:
    response = client.post("/api/v1/ingestion/documents")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_unsupported_http_method_returns_sanitized_error(client: TestClient) -> None:
    response = client.get("/api/v1/ingestion/documents")
    assert response.status_code == 405
    assert response.json()["error"]["code"] == "http_error"
