"""Sanitized error mapping and non-leakage tests."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.ingestion.errors import EmbeddingFailedError, IndexingNotConfiguredError

from conftest import make_pdf, post_upload

_SECRET_MARKER = "CONFIDENTIAL_CV_MARKER"
_PRIVATE_FILENAME = "private_cv_name.pdf"
_FAKE_LOCAL_PATH = "C:\\Users\\ASUS\\Desktop\\private_cv.pdf"


class FailingIngestor:
    """Ingestor double that exposes raw exception text when called."""

    def __init__(self, exception: Exception) -> None:
        self._exception = exception

    def ingest(self, request) -> None:  # noqa: ANN001, ARG002
        raise self._exception


@pytest.mark.parametrize(
    ("exception", "expected_status", "expected_code"),
    [
        (
            IndexingNotConfiguredError(document_id="doc-" + "a" * 32),
            503,
            "indexing_not_configured",
        ),
        (
            EmbeddingFailedError(document_id="doc-" + "b" * 32),
            500,
            "embedding_failed",
        ),
    ],
)
def test_ingestion_error_info_maps_to_safe_status_and_body(
    exception: Exception, expected_status: int, expected_code: str
) -> None:
    client = TestClient(create_app(FailingIngestor(exception)))
    response = post_upload(client, make_pdf([["Summary"]]), "cv.pdf")
    assert response.status_code == expected_status
    body = response.json()["error"]
    assert body["code"] == expected_code
    assert body["message"] == str(exception)
    assert "Traceback" not in response.text


def test_unexpected_exception_returns_fixed_message_and_logs_no_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = TestClient(
        create_app(
            FailingIngestor(
                RuntimeError(f"{_SECRET_MARKER} from {_FAKE_LOCAL_PATH}")
            )
        )
    )
    with caplog.at_level(logging.DEBUG):
        response = post_upload(
            client,
            make_pdf([[f"{_SECRET_MARKER} in document text"]]),
            _PRIVATE_FILENAME,
        )
    assert response.status_code == 500
    assert response.json()["error"] == {
        "code": "internal_error",
        "stage": "api",
        "message": "An unexpected error occurred.",
        "document_id": None,
    }
    for sensitive in (
        _SECRET_MARKER,
        _PRIVATE_FILENAME,
        _FAKE_LOCAL_PATH,
        "Traceback",
        "RuntimeError",
    ):
        assert sensitive not in response.text
        assert sensitive not in caplog.text


def test_error_responses_never_leak_filenames_or_document_text(
    pdf_bytes: bytes, docx_bytes: bytes, client: TestClient
) -> None:
    marker_pdf = make_pdf([[f"{_SECRET_MARKER} in CV"], []])
    cases = [
        (b"", "empty.pdf"),
        (pdf_bytes, "wrong.docx"),
        (docx_bytes, "wrong.pdf"),
        (b"%PDF-1.7\nnot a valid pdf", "corrupt.pdf"),
        (b"anything", "notes.txt"),
        (marker_pdf, _PRIVATE_FILENAME),
    ]
    for content, filename in cases:
        response = post_upload(client, content, filename)
        assert response.status_code in {200, 400, 415}
        for sensitive in (_SECRET_MARKER, _FAKE_LOCAL_PATH):
            assert sensitive not in response.text
