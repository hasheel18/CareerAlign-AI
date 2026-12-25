"""Validation, archive-safety, and sanitized-error tests."""

from __future__ import annotations

import stat
import warnings
import zipfile
from io import BytesIO

import numpy as np
import pytest

from backend.ingestion.config import IngestionConfig
from backend.ingestion.errors import (
    CorruptDocumentError,
    EmbeddingFailedError,
    ErrorCode,
    InvalidDocumentError,
    UnsafeArchiveError,
    UnsupportedFormatError,
)
from backend.ingestion.ports import EmbeddingIdentity
from backend.ingestion.validation import (
    normalize_text,
    validate_block_text,
    validate_docx_archive,
    validate_document_request,
    validate_embedding_vectors,
    validate_magic_bytes,
)
from backend.schemas.ingestion import DocumentFormat

from conftest import make_zip, minimal_docx_zip, request_for


def _zip_with_info(
    name: str,
    data: bytes,
    *,
    flag_bits: int = 0,
    external_attr: int = 0,
) -> bytes:
    info = zipfile.ZipInfo(name)
    info.flag_bits |= flag_bits
    info.external_attr = external_attr
    info.compress_type = zipfile.ZIP_STORED
    output = BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr(info, data)
    return output.getvalue()


def test_document_request_validation() -> None:
    config = IngestionConfig(max_file_bytes=16, max_filename_length=20, max_candidate_id_length=8)
    content = b"%PDF-1.7\n"
    validate_document_request(request_for(content, DocumentFormat.PDF), config)
    with pytest.raises(InvalidDocumentError) as exc:
        validate_document_request(request_for(b"x" * 17, DocumentFormat.PDF), config)
    assert exc.value.code == ErrorCode.FILE_TOO_LARGE
    with pytest.raises(InvalidDocumentError):
        validate_document_request(
            request_for(content, DocumentFormat.PDF, filename="../cv.pdf"), config
        )
    with pytest.raises(InvalidDocumentError):
        validate_document_request(
            request_for(content, DocumentFormat.PDF, filename="C:cv.pdf"), config
        )
    with pytest.raises(InvalidDocumentError):
        validate_document_request(
            request_for(content, DocumentFormat.PDF, candidate_id="too-long-id"), config
        )


def test_magic_bytes_mismatch() -> None:
    with pytest.raises(InvalidDocumentError) as exc:
        validate_magic_bytes(b"not a pdf", DocumentFormat.PDF)
    assert exc.value.code == ErrorCode.FORMAT_MISMATCH
    with pytest.raises(InvalidDocumentError):
        validate_magic_bytes(b"%PDF-1.7", DocumentFormat.DOCX)
    validate_magic_bytes(b"%PDF-1.7\n", DocumentFormat.PDF)
    validate_magic_bytes(minimal_docx_zip(), DocumentFormat.DOCX)


def test_text_normalization_and_control_characters() -> None:
    assert normalize_text("  Hello\r\n\t  world\x00  ") == "Hello world"
    config = IngestionConfig(max_text_chars=5)
    assert validate_block_text("  a  b  ", config) == "a b"
    with pytest.raises(ValueError):
        validate_block_text("   ", config)
    with pytest.raises(ValueError):
        validate_block_text("too long", config)


def test_docx_missing_or_malformed_required_parts() -> None:
    config = IngestionConfig()
    with pytest.raises(CorruptDocumentError):
        validate_docx_archive(minimal_docx_zip(omit={"word/document.xml"}), config)
    with pytest.raises(CorruptDocumentError):
        validate_docx_archive(
            minimal_docx_zip(extra_entries={"word/document.xml": b"<broken"}), config
        )
    with pytest.raises(InvalidDocumentError):
        validate_docx_archive(b"PK\x03\x04not-a-zip", config)


def _mark_encrypted(archive_bytes: bytes) -> bytes:
    """Set the general-purpose encrypted bit in local and central headers."""
    data = bytearray(archive_bytes)
    local = data.find(b"PK\x03\x04")
    central = data.find(b"PK\x01\x02")
    assert local >= 0 and central >= 0
    data[local + 6] |= 0x1
    data[central + 8] |= 0x1
    return bytes(data)


def test_docx_rejects_unsafe_archive_structures() -> None:
    config = IngestionConfig()
    with pytest.raises(UnsafeArchiveError):
        validate_docx_archive(_zip_with_info("/absolute.xml", b"<a/>"), config)
    with pytest.raises(UnsafeArchiveError):
        validate_docx_archive(_zip_with_info("../escape.xml", b"<a/>"), config)
    with pytest.raises(UnsafeArchiveError):
        validate_docx_archive(make_zip({"word//evil.xml": b"<a/>"}), config)
    with pytest.raises(UnsafeArchiveError):
        validate_docx_archive(_mark_encrypted(minimal_docx_zip()), config)
    with pytest.raises(UnsafeArchiveError):
        validate_docx_archive(
            _zip_with_info(
                "word/link.xml",
                b"<a/>",
                external_attr=(stat.S_IFLNK | 0o777) << 16,
            ),
            config,
        )

    duplicate = BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(duplicate, "w") as archive:
            archive.writestr("[Content_Types].xml", b"<Types/>")
            archive.writestr("[Content_Types].xml", b"<Types/>")
    with pytest.raises(UnsafeArchiveError):
        validate_docx_archive(duplicate.getvalue(), config)


def test_docx_enforces_archive_resource_limits() -> None:
    base = minimal_docx_zip()
    with pytest.raises(UnsafeArchiveError):
        validate_docx_archive(base, IngestionConfig(max_docx_entries=2))
    with pytest.raises(UnsafeArchiveError):
        validate_docx_archive(base, IngestionConfig(max_docx_entry_bytes=10))
    with pytest.raises(UnsafeArchiveError):
        validate_docx_archive(
            base, IngestionConfig(max_docx_entry_bytes=100, max_docx_uncompressed_bytes=100)
        )

    bomb = make_zip(
        {
            "[Content_Types].xml": b"<Types/>",
            "_rels/.rels": b"<Relationships/>",
            "word/document.xml": b"A" * 20_000,
        }
    )
    with pytest.raises(UnsafeArchiveError):
        validate_docx_archive(
            bomb,
            IngestionConfig(
                min_docx_compressed_bytes_for_ratio=50, max_docx_compression_ratio=10.0
            ),
        )


def test_docx_rejects_macro_parts() -> None:
    with pytest.raises(UnsupportedFormatError) as exc:
        validate_docx_archive(
            minimal_docx_zip(extra_entries={"word/vbaProject.bin": b"macro"}),
            IngestionConfig(),
        )
    assert exc.value.code == ErrorCode.UNSUPPORTED_DOCUMENT_FEATURE


def test_embedding_vector_validation() -> None:
    identity = EmbeddingIdentity("stub", "1", 3)
    validate_embedding_vectors(np.ones((2, 3)), 2, identity)
    for invalid in (np.ones(3), np.ones((1, 3)), np.ones((2, 4)), np.array([[1, np.nan, 1]])):
        with pytest.raises(EmbeddingFailedError):
            validate_embedding_vectors(invalid, 2, identity)
