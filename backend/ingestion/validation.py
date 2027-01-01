"""Input, archive-safety, text, and vector validation helpers.

All validators raise sanitized ``IngestionError`` subclasses; they never
include uploaded bytes, document text, or local paths in error messages.
Extracted text is treated strictly as untrusted data.
"""

from __future__ import annotations

import re
import stat
import zipfile
import zlib
from io import BytesIO
from pathlib import PurePosixPath
from xml.etree import ElementTree

import numpy as np

from backend.schemas.ingestion import (
    DocumentFormat,
    DocumentRequest,
    EmbeddingIdentity,
)

from .config import IngestionConfig
from .errors import (
    CorruptDocumentError,
    EmbeddingFailedError,
    ErrorCode,
    InvalidDocumentError,
    UnsafeArchiveError,
    UnsupportedFormatError,
)

_REQUIRED_DOCX_ENTRIES = ("[Content_Types].xml", "_rels/.rels", "word/document.xml")
# Full-content C-speed scan: C0 controls and DEL are never valid in HTML, while
# tab, LF, form feed, and CR remain allowed as whitespace.
_HTML_CONTROL_BYTES = re.compile(rb"[\x00-\x08\x0b\x0e-\x1f\x7f]")


def normalize_text(value: str) -> str:
    """Normalize untrusted extracted text to single-spaced, control-free prose."""
    if not isinstance(value, str):
        raise ValueError("text must be a string")
    cleaned = "".join(" " if ord(char) < 32 or ord(char) == 127 else char for char in value)
    return " ".join(cleaned.split())


def validate_document_request(
    request: DocumentRequest,
    config: IngestionConfig,
    *,
    document_id: str | None = None,
) -> None:
    """Validate request size, filename safety, and opaque candidate ID."""
    if not isinstance(request, DocumentRequest):
        raise InvalidDocumentError(document_id=document_id)
    if not request.content:
        raise InvalidDocumentError(document_id=document_id)
    if len(request.content) > config.max_file_bytes:
        raise InvalidDocumentError(ErrorCode.FILE_TOO_LARGE, document_id=document_id)

    filename = request.filename
    if (
        len(filename) > config.max_filename_length
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
        or (len(filename) > 1 and filename[1] == ":")
    ):
        raise InvalidDocumentError(document_id=document_id)

    if request.candidate_id is not None:
        candidate_id = request.candidate_id
        if (
            not isinstance(candidate_id, str)
            or not candidate_id.strip()
            or len(candidate_id) > config.max_candidate_id_length
            or any(ord(char) < 32 or ord(char) == 127 for char in candidate_id)
        ):
            raise InvalidDocumentError(document_id=document_id)


def validate_magic_bytes(
    content: bytes,
    expected: DocumentFormat,
    *,
    document_id: str | None = None,
) -> None:
    """Verify that file bytes match the declared container format."""
    if not isinstance(content, bytes):
        raise InvalidDocumentError(document_id=document_id)
    if expected == DocumentFormat.PDF:
        if not content.startswith(b"%PDF-"):
            raise InvalidDocumentError(ErrorCode.FORMAT_MISMATCH, document_id=document_id)
        return
    if expected == DocumentFormat.DOCX:
        if not content.startswith(b"PK\x03\x04") or not zipfile.is_zipfile(BytesIO(content)):
            raise InvalidDocumentError(ErrorCode.FORMAT_MISMATCH, document_id=document_id)
        return
    if expected == DocumentFormat.HTML:
        if (
            content.startswith((b"%PDF-", b"PK\x03\x04"))
            or _HTML_CONTROL_BYTES.search(content) is not None
            or b"<" not in content
            or b">" not in content
        ):
            raise InvalidDocumentError(ErrorCode.FORMAT_MISMATCH, document_id=document_id)
        return
    raise UnsupportedFormatError(document_id=document_id)


def validate_block_text(value: str, config: IngestionConfig) -> str:
    """Return normalized, non-empty text within the configured character limit."""
    text = normalize_text(value)
    if not text:
        raise ValueError("extracted text is empty")
    if len(text) > config.max_text_chars:
        raise ValueError("extracted text exceeds the character limit")
    return text


def validate_docx_archive(
    content: bytes,
    config: IngestionConfig,
    *,
    document_id: str | None = None,
) -> None:
    """Validate DOCX package structure and enforce archive-safety limits.

    Checks run before ``python-docx`` opens the archive so unsafe containers are
    rejected without relying on the parser's own zip handling.
    """
    validate_magic_bytes(content, DocumentFormat.DOCX, document_id=document_id)
    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            infos = archive.infolist()
            if len(infos) > config.max_docx_entries:
                raise UnsafeArchiveError(document_id=document_id)

            seen: set[str] = set()
            total_uncompressed = 0
            total_compressed = 0
            for info in infos:
                name = info.filename
                lowered = name.lower()
                if name in seen:
                    raise UnsafeArchiveError(document_id=document_id)
                seen.add(name)
                if (
                    not name
                    or name.startswith("/")
                    or "\\" in name
                    or "//" in name
                    or ".." in PurePosixPath(name).parts
                    or ":" in PurePosixPath(name).parts[0]
                ):
                    raise UnsafeArchiveError(document_id=document_id)
                if info.flag_bits & 0x1:
                    raise UnsafeArchiveError(document_id=document_id)
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise UnsafeArchiveError(document_id=document_id)
                if lowered.endswith("vbaproject.bin") or lowered.startswith("word/vba"):
                    raise UnsupportedFormatError(
                        ErrorCode.UNSUPPORTED_DOCUMENT_FEATURE, document_id=document_id
                    )
                if info.file_size > config.max_docx_entry_bytes:
                    raise UnsafeArchiveError(document_id=document_id)
                total_uncompressed += info.file_size
                total_compressed += info.compress_size
                if total_uncompressed > config.max_docx_uncompressed_bytes:
                    raise UnsafeArchiveError(document_id=document_id)
                if (
                    not info.is_dir()
                    and info.compress_size >= config.min_docx_compressed_bytes_for_ratio
                    and info.file_size / info.compress_size > config.max_docx_compression_ratio
                ):
                    raise UnsafeArchiveError(document_id=document_id)

            if (
                total_compressed >= config.min_docx_compressed_bytes_for_ratio
                and total_uncompressed / total_compressed > config.max_docx_compression_ratio
            ):
                raise UnsafeArchiveError(document_id=document_id)

            missing = [entry for entry in _REQUIRED_DOCX_ENTRIES if entry not in seen]
            if missing:
                raise CorruptDocumentError(document_id=document_id)

            for entry in _REQUIRED_DOCX_ENTRIES:
                try:
                    ElementTree.fromstring(archive.read(entry))
                except (ElementTree.ParseError, zipfile.BadZipFile, zlib.error, OSError, ValueError):
                    raise CorruptDocumentError(document_id=document_id) from None
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, OSError, ValueError):
        raise CorruptDocumentError(document_id=document_id) from None


def validate_embedding_vectors(
    vectors: np.ndarray,
    expected_count: int,
    identity: EmbeddingIdentity,
    *,
    document_id: str | None = None,
) -> None:
    """Validate vector count, dimension, numeric type, and finiteness."""
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
        raise EmbeddingFailedError(document_id=document_id)
    if vectors.shape[0] != expected_count or vectors.shape[1] != identity.dimension:
        raise EmbeddingFailedError(document_id=document_id)
    if np.iscomplexobj(vectors) or not np.issubdtype(vectors.dtype, np.number):
        raise EmbeddingFailedError(document_id=document_id)
    if not np.all(np.isfinite(vectors)):
        raise EmbeddingFailedError(document_id=document_id)
