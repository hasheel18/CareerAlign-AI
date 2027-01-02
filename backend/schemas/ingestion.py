"""Production ingestion contracts for CareerAlign AI.

These contracts are deliberately independent of the benchmark schemas under
``experiments/`` and of any concrete parser, embedding model, or vector store.
Records are immutable and validate their own invariants so malformed data fails
at construction time rather than inside downstream retrieval or agent logic.

Extracted document text is untrusted data. Contracts carry it as plain strings
only; no contract executes, interprets, or scores document content.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from urllib.parse import urlsplit

import numpy as np

DOCUMENT_ID_PATTERN = re.compile(r"^doc-[0-9a-f]{32}$")
BLOCK_ID_PATTERN = re.compile(r"^doc-[0-9a-f]{32}:b\d{4,}$")
CHUNK_ID_PATTERN = re.compile(r"^chk-[0-9a-f]{16}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
SCHEMA_VERSION = 1

MAX_SECTION_CHARS = 200
MAX_TEXT_CHARS = 2_000_000
MAX_SOURCE_URL_CHARS = 2_048
_ALLOWED_SOURCE_URL_SCHEMES = frozenset({"http", "https"})


class SourceType(str, Enum):
    """Origin classification of an ingested document.

    Employer information is never labeled ``CV`` because it is not evidence of
    candidate experience. Job-description sources remain reserved.
    """

    CV = "cv"
    EMPLOYER = "employer"


class DocumentFormat(str, Enum):
    """Supported container formats for ingestion."""

    PDF = "pdf"
    DOCX = "docx"
    HTML = "html"


class BlockType(str, Enum):
    """Coarse structural role of one extracted block."""

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE_ROW = "table_row"


class ParsingWarningCode(str, Enum):
    """Extraction-quality warnings with fixed, safe messages."""

    EMPTY_PAGE = "empty_page"

    @property
    def message(self) -> str:
        """Return the fixed safe description for this warning code."""
        return _WARNING_MESSAGES[self]


_WARNING_MESSAGES: dict[ParsingWarningCode, str] = {
    ParsingWarningCode.EMPTY_PAGE: "A page contained no extractable text.",
}


def _require_str(value: Any, label: str, max_length: int | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if max_length is not None and len(value) > max_length:
        raise ValueError(f"{label} exceeds {max_length} characters")
    return value


def _require_no_control_chars(value: str, label: str) -> str:
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{label} must not contain control characters")
    return value


def _require_int(value: Any, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _require_text(value: Any, label: str) -> str:
    text = _require_str(value, label, MAX_TEXT_CHARS)
    _require_no_control_chars(text, label)
    if text != text.strip() or "  " in text or "\t" in text:
        raise ValueError(f"{label} must be normalized whitespace")
    return text


def _require_optional_text(value: Any, label: str, max_length: int) -> str | None:
    if value is None:
        return None
    text = _require_str(value, label, max_length)
    _require_no_control_chars(text, label)
    if text != text.strip():
        raise ValueError(f"{label} must be stripped")
    return text


def _validate_source_url(value: Any) -> str | None:
    """Validate an optional public source URL without resolving or fetching it."""
    if value is None:
        return None
    if not isinstance(value, str) or not value or len(value) > MAX_SOURCE_URL_CHARS:
        raise ValueError(f"source_url must be a non-empty string <= {MAX_SOURCE_URL_CHARS} characters")
    if any(
        ord(char) < 33
        or ord(char) == 127
        or unicodedata.category(char)[0] in {"C", "Z"}
        for char in value
    ):
        raise ValueError("source_url must not contain control, format, or whitespace characters")
    try:
        parsed = urlsplit(value)
    except ValueError:
        raise ValueError("source_url is invalid") from None
    if parsed.scheme.lower() not in _ALLOWED_SOURCE_URL_SCHEMES:
        raise ValueError("source_url must use http or https")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("source_url must not contain credentials")
    if parsed.fragment or "#" in value:
        raise ValueError("source_url must not contain a fragment")
    if not parsed.hostname:
        raise ValueError("source_url must contain a hostname")
    return value


def _require_no_cv_source_url(
    source_type: SourceType | str, source_url: str | None
) -> None:
    """CV evidence comes only from the original CV, never from a web URL."""
    if source_type == SourceType.CV and source_url is not None:
        raise ValueError("source_url is not allowed for CV documents")


@dataclass(frozen=True)
class DocumentRequest:
    """Caller-supplied upload request. Document identity is server-assigned."""

    source_type: SourceType
    filename: str
    format: DocumentFormat
    content: bytes
    candidate_id: str | None = None
    source_url: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source_type, SourceType):
            raise ValueError("source_type must be a SourceType")
        if not isinstance(self.format, DocumentFormat):
            raise ValueError("format must be a DocumentFormat")
        if isinstance(self.content, (str, bytearray, memoryview)) or not isinstance(
            self.content, bytes
        ):
            raise ValueError("content must be immutable bytes")
        if not self.content:
            raise ValueError("content must not be empty")
        _require_str(self.filename, "filename")
        _require_no_control_chars(self.filename, "filename")
        if self.candidate_id is not None:
            _require_str(self.candidate_id, "candidate_id", 128)
            _require_no_control_chars(self.candidate_id, "candidate_id")
        _validate_source_url(self.source_url)
        _require_no_cv_source_url(self.source_type, self.source_url)

    @property
    def source_sha256(self) -> str:
        """Return the SHA-256 digest of the raw uploaded bytes."""
        return hashlib.sha256(self.content).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        """Return a sanitized description excluding content and candidate ID."""
        return {
            "source_type": self.source_type.value,
            "filename": self.filename,
            "format": self.format.value,
            "byte_length": len(self.content),
            "source_sha256": self.source_sha256,
            "source_url": self.source_url,
        }


@dataclass(frozen=True)
class DocumentInput:
    """Validated, server-owned input passed to parsers.

    ``document_id`` is generated by ``DocumentIngestor`` and ``source_sha256``
    is always computed from ``content`` so callers cannot assert an identity or
    digest that does not match the bytes being parsed.
    """

    document_id: str
    source_type: SourceType
    filename: str
    format: DocumentFormat
    content: bytes
    source_sha256: str = field(default="")
    source_url: str | None = None

    def __post_init__(self) -> None:
        if not DOCUMENT_ID_PATTERN.fullmatch(self.document_id):
            raise ValueError("document_id must match doc-<32 lowercase hex chars>")
        # Reuse DocumentRequest validation on the caller-owned fields.
        DocumentRequest(
            source_type=self.source_type,
            filename=self.filename,
            format=self.format,
            content=self.content,
        )
        actual = hashlib.sha256(self.content).hexdigest()
        if self.source_sha256 and (not SHA256_PATTERN.fullmatch(self.source_sha256) or self.source_sha256 != actual):
            raise ValueError("source_sha256 does not match content")
        _validate_source_url(self.source_url)
        _require_no_cv_source_url(self.source_type, self.source_url)
        object.__setattr__(self, "source_sha256", actual)

    def as_dict(self) -> dict[str, Any]:
        """Return a sanitized description excluding raw content."""
        return {
            "document_id": self.document_id,
            "source_type": self.source_type.value,
            "filename": self.filename,
            "format": self.format.value,
            "byte_length": len(self.content),
            "source_sha256": self.source_sha256,
            "source_url": self.source_url,
        }


@dataclass(frozen=True)
class ParserIdentity:
    """Identity of the parser that produced a ``ParsedDocument``."""

    name: str
    library_version: str
    contract_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_str(self.name, "name", 100)
        _require_str(self.library_version, "library_version", 100)
        _require_int(self.contract_version, "contract_version", 1)

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description of the parser identity."""
        return {
            "name": self.name,
            "library_version": self.library_version,
            "contract_version": self.contract_version,
        }


@dataclass(frozen=True)
class ParsingWarning:
    """Safe, extraction-quality warning with no document-derived text."""

    code: ParsingWarningCode
    page: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.code, ParsingWarningCode):
            raise ValueError("code must be a ParsingWarningCode")
        if self.page is not None:
            _require_int(self.page, "page", 1)

    @property
    def message(self) -> str:
        """Return the fixed safe description for this warning."""
        return self.code.message

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable warning record."""
        return {"code": self.code.value, "message": self.message, "page": self.page}


@dataclass(frozen=True)
class DocumentBlock:
    """One ordered, normalized text block extracted from a document."""

    block_id: str
    index: int
    text: str
    block_type: BlockType
    section: str | None = None
    page: int | None = None

    def __post_init__(self) -> None:
        if not BLOCK_ID_PATTERN.fullmatch(self.block_id):
            raise ValueError("block_id must match doc-<32 hex>:b<4 or more digits>")
        _require_int(self.index, "index")
        _require_text(self.text, "text")
        if not isinstance(self.block_type, BlockType):
            raise ValueError("block_type must be a BlockType")
        _require_optional_text(self.section, "section", MAX_SECTION_CHARS)
        if self.page is not None:
            _require_int(self.page, "page", 1)

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description of the block."""
        return {
            "block_id": self.block_id,
            "index": self.index,
            "text": self.text,
            "block_type": self.block_type.value,
            "section": self.section,
            "page": self.page,
        }


@dataclass(frozen=True)
class ParsedDocument:
    """Validated parser output: ordered blocks plus extraction warnings."""

    document_id: str
    source_type: SourceType
    format: DocumentFormat
    source_sha256: str
    parser: ParserIdentity
    blocks: tuple[DocumentBlock, ...]
    warnings: tuple[ParsingWarning, ...] = ()
    source_url: str | None = None

    def __post_init__(self) -> None:
        if not DOCUMENT_ID_PATTERN.fullmatch(self.document_id):
            raise ValueError("document_id must match doc-<32 lowercase hex chars>")
        if not isinstance(self.source_type, SourceType):
            raise ValueError("source_type must be a SourceType")
        if not isinstance(self.format, DocumentFormat):
            raise ValueError("format must be a DocumentFormat")
        if not SHA256_PATTERN.fullmatch(self.source_sha256):
            raise ValueError("source_sha256 must be 64 lowercase hex characters")
        if not isinstance(self.parser, ParserIdentity):
            raise ValueError("parser must be a ParserIdentity")
        if isinstance(self.blocks, (str, bytes)) or not isinstance(self.blocks, tuple):
            raise ValueError("blocks must be a tuple")
        if not self.blocks:
            raise ValueError("blocks must not be empty")
        seen: set[str] = set()
        for expected_index, block in enumerate(self.blocks):
            if not isinstance(block, DocumentBlock):
                raise ValueError("every block must be a DocumentBlock")
            if block.block_id != f"{self.document_id}:b{expected_index:04d}":
                raise ValueError("block IDs must match document_id and sequential index")
            if block.index != expected_index:
                raise ValueError("block indexes must be sequential from 0")
            if block.block_id in seen:
                raise ValueError("duplicate block_id")
            seen.add(block.block_id)
        if isinstance(self.warnings, (str, bytes)) or not isinstance(self.warnings, tuple):
            raise ValueError("warnings must be a tuple")
        if any(not isinstance(warning, ParsingWarning) for warning in self.warnings):
            raise ValueError("every warning must be a ParsingWarning")
        _validate_source_url(self.source_url)
        _require_no_cv_source_url(self.source_type, self.source_url)

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description of the parsed document."""
        return {
            "document_id": self.document_id,
            "source_type": self.source_type.value,
            "format": self.format.value,
            "source_sha256": self.source_sha256,
            "parser": self.parser.as_dict(),
            "block_count": len(self.blocks),
            "warnings": [warning.as_dict() for warning in self.warnings],
            "source_url": self.source_url,
        }


def _content_digest(document_id: str, chunk_index: int, text: str) -> str:
    payload = f"{document_id}|{chunk_index}|{text}".encode("utf-8")
    return "chk-" + hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class Chunk:
    """One embedding unit with deterministic ID and block-level provenance."""

    document_id: str
    source_type: SourceType
    chunk_index: int
    text: str
    source_blocks: tuple[str, ...]
    section: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    chunk_id: str = field(default="")
    content_sha256: str = field(default="")
    source_url: str | None = None

    def __post_init__(self) -> None:
        if not DOCUMENT_ID_PATTERN.fullmatch(self.document_id):
            raise ValueError("document_id must match doc-<32 lowercase hex chars>")
        if not isinstance(self.source_type, SourceType):
            raise ValueError("source_type must be a SourceType")
        _require_int(self.chunk_index, "chunk_index")
        _require_text(self.text, "text")
        if isinstance(self.source_blocks, (str, bytes)) or not isinstance(
            self.source_blocks, tuple
        ):
            raise ValueError("source_blocks must be a tuple")
        if not self.source_blocks or len(set(self.source_blocks)) != len(self.source_blocks):
            raise ValueError("source_blocks must be a non-empty tuple of unique block IDs")
        if any(
            not BLOCK_ID_PATTERN.fullmatch(block_id)
            or not block_id.startswith(f"{self.document_id}:b")
            for block_id in self.source_blocks
        ):
            raise ValueError("source_blocks contain an invalid block ID")
        _require_optional_text(self.section, "section", MAX_SECTION_CHARS)
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("page_start and page_end must both be set or both be None")
        if self.page_start is not None:
            _require_int(self.page_start, "page_start", 1)
            _require_int(self.page_end, "page_end", self.page_start)  # type: ignore[arg-type]

        expected_id = _content_digest(self.document_id, self.chunk_index, self.text)
        if self.chunk_id and self.chunk_id != expected_id:
            raise ValueError("chunk_id does not match document_id, chunk_index, and text")
        if self.content_sha256 and self.content_sha256 != hashlib.sha256(
            self.text.encode("utf-8")
        ).hexdigest():
            raise ValueError("content_sha256 does not match text")
        _validate_source_url(self.source_url)
        _require_no_cv_source_url(self.source_type, self.source_url)
        object.__setattr__(self, "chunk_id", expected_id)
        object.__setattr__(
            self, "content_sha256", hashlib.sha256(self.text.encode("utf-8")).hexdigest()
        )

    def to_metadata(self, parser: ParserIdentity) -> ChunkMetadata:
        """Return flat, backend-portable metadata for this chunk."""
        return ChunkMetadata(
            chunk_id=self.chunk_id,
            document_id=self.document_id,
            source_type=self.source_type.value,
            chunk_index=self.chunk_index,
            section=self.section or "",
            page_start=self.page_start or 0,
            page_end=self.page_end or 0,
            source_blocks=",".join(self.source_blocks),
            content_sha256=self.content_sha256,
            parser_name=parser.name,
            parser_version=parser.library_version,
            schema_version=SCHEMA_VERSION,
            source_url=self.source_url,
        )

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description of the chunk."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source_type": self.source_type.value,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "source_blocks": list(self.source_blocks),
            "section": self.section,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "content_sha256": self.content_sha256,
            "source_url": self.source_url,
        }


@dataclass(frozen=True)
class ChunkMetadata:
    """Flat scalar metadata record carried alongside a chunk vector.

    ``page_start`` and ``page_end`` use ``0`` to mean unknown; ``section`` uses
    ``""`` to mean unknown. ``source_blocks`` is a comma-separated string of
    ``DocumentBlock.block_id`` values for cross-backend payload portability.
    """

    chunk_id: str
    document_id: str
    source_type: str
    chunk_index: int
    section: str
    page_start: int
    page_end: int
    source_blocks: str
    content_sha256: str
    parser_name: str
    parser_version: str
    schema_version: int = SCHEMA_VERSION
    source_url: str | None = None

    def __post_init__(self) -> None:
        if not CHUNK_ID_PATTERN.fullmatch(self.chunk_id):
            raise ValueError("chunk_id must match chk-<16 lowercase hex chars>")
        if not DOCUMENT_ID_PATTERN.fullmatch(self.document_id):
            raise ValueError("document_id must match doc-<32 lowercase hex chars>")
        if self.source_type not in {item.value for item in SourceType}:
            raise ValueError("source_type is invalid")
        _require_int(self.chunk_index, "chunk_index")
        _require_int(self.page_start, "page_start")
        _require_int(self.page_end, "page_end", self.page_start)
        if not isinstance(self.section, str) or len(self.section) > MAX_SECTION_CHARS:
            raise ValueError("section must be a string within the section length limit")
        _require_no_control_chars(self.section, "section")
        _require_str(self.source_blocks, "source_blocks")
        if not SHA256_PATTERN.fullmatch(self.content_sha256):
            raise ValueError("content_sha256 must be 64 lowercase hex characters")
        _require_str(self.parser_name, "parser_name", 100)
        _require_str(self.parser_version, "parser_version", 100)
        _require_int(self.schema_version, "schema_version", 1)
        if self.source_url == "":
            # as_dict() uses "" as the flat-payload sentinel for no source URL.
            object.__setattr__(self, "source_url", None)
        else:
            _validate_source_url(self.source_url)
        _require_no_cv_source_url(self.source_type, self.source_url)

    def as_dict(self) -> dict[str, str | int]:
        """Return a flat mapping of scalar values suitable for vector payloads."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source_type": self.source_type,
            "chunk_index": self.chunk_index,
            "section": self.section,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "source_blocks": self.source_blocks,
            "content_sha256": self.content_sha256,
            "parser_name": self.parser_name,
            "parser_version": self.parser_version,
            "schema_version": self.schema_version,
            "source_url": self.source_url or "",
        }


@dataclass(frozen=True)
class EmbeddingIdentity:
    """Identity of an embedding configuration recorded with indexed chunks."""

    model_id: str
    revision: str
    dimension: int

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(self.revision, str) or not self.revision.strip():
            raise ValueError("revision must be a non-empty string")
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) or self.dimension < 1:
            raise ValueError("dimension must be a positive integer")

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description of the embedding configuration."""
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "dimension": self.dimension,
        }


@dataclass(frozen=True)
class IndexingReceipt:
    """Result reported by a vector storage sink for one document.

    A receipt confirms the sink's own reported operation only. It is not proof
    of a transactional commit or of idempotent re-ingestion.
    """

    document_id: str
    indexed_chunk_ids: tuple[str, ...]
    embedding: EmbeddingIdentity

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise ValueError("document_id must be a non-empty string")
        if isinstance(self.indexed_chunk_ids, (str, bytes)) or not isinstance(
            self.indexed_chunk_ids, tuple
        ):
            raise ValueError("indexed_chunk_ids must be a tuple")
        if not isinstance(self.embedding, EmbeddingIdentity):
            raise ValueError("embedding must be an EmbeddingIdentity")

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description of the sink receipt."""
        return {
            "document_id": self.document_id,
            "indexed_chunk_ids": list(self.indexed_chunk_ids),
            "embedding": self.embedding.as_dict(),
        }


@dataclass(frozen=True)
class EmbeddedDocument:
    """In-memory embedding handoff with defensive, read-only vectors.

    Owns an independent float64 copy of the supplied array so later mutation of
    the caller's array cannot alter the record. No persistence is performed.
    """

    document_id: str
    source_sha256: str
    parser: ParserIdentity
    embedding: EmbeddingIdentity
    chunks: tuple[Chunk, ...]
    vectors: np.ndarray
    metadata: tuple[ChunkMetadata, ...]

    def __post_init__(self) -> None:
        if not DOCUMENT_ID_PATTERN.fullmatch(self.document_id):
            raise ValueError("document_id must match doc-<32 lowercase hex chars>")
        if not SHA256_PATTERN.fullmatch(self.source_sha256):
            raise ValueError("source_sha256 must be 64 lowercase hex characters")
        if not isinstance(self.parser, ParserIdentity):
            raise ValueError("parser must be a ParserIdentity")
        if not isinstance(self.embedding, EmbeddingIdentity):
            raise ValueError("embedding must be an EmbeddingIdentity")
        if isinstance(self.chunks, (str, bytes)) or not isinstance(self.chunks, tuple):
            raise ValueError("chunks must be a tuple")
        if not self.chunks:
            raise ValueError("chunks must not be empty")
        if isinstance(self.metadata, (str, bytes)) or not isinstance(self.metadata, tuple):
            raise ValueError("metadata must be a tuple")
        if len(self.metadata) != len(self.chunks):
            raise ValueError("metadata must align with chunks")
        for index, (chunk, metadata) in enumerate(zip(self.chunks, self.metadata)):
            if not isinstance(chunk, Chunk) or not isinstance(metadata, ChunkMetadata):
                raise ValueError("chunks and metadata must contain validated records")
            if chunk.document_id != self.document_id or chunk.chunk_index != index:
                raise ValueError("chunks must align with document_id and sequential index")
            if (
                metadata.document_id != self.document_id
                or metadata.chunk_id != chunk.chunk_id
                or metadata.chunk_index != index
            ):
                raise ValueError("metadata must align with its corresponding chunk")

        if not isinstance(self.vectors, np.ndarray) or self.vectors.ndim != 2:
            raise ValueError("vectors must be a 2-D array")
        if self.vectors.shape[0] != len(self.chunks) or self.vectors.shape[1] != self.embedding.dimension:
            raise ValueError("vectors must align with chunks and embedding dimension")
        if np.iscomplexobj(self.vectors) or not np.issubdtype(self.vectors.dtype, np.number):
            raise ValueError("vectors must contain real numeric values")
        matrix = np.array(self.vectors, dtype=np.float64, copy=True, order="C")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("vectors must contain finite values")
        matrix.setflags(write=False)
        object.__setattr__(self, "vectors", matrix)

    @property
    def dimensions(self) -> int:
        """Return the embedding dimension."""
        return int(self.vectors.shape[1])

    def as_dict(self) -> dict[str, Any]:
        """Return a sanitized summary excluding vectors and chunk text."""
        return {
            "document_id": self.document_id,
            "source_sha256": self.source_sha256,
            "parser": self.parser.as_dict(),
            "embedding": self.embedding.as_dict(),
            "chunk_count": len(self.chunks),
            "dimensions": self.dimensions,
        }


@dataclass(frozen=True)
class IngestionResult:
    """Summary of one completed ingestion run (no document text or bytes)."""

    document_id: str
    source_sha256: str
    parser: ParserIdentity
    chunk_count: int
    warnings: tuple[ParsingWarning, ...]
    indexed: bool
    embedding: EmbeddingIdentity | None = None
    receipt: IndexingReceipt | None = None

    def __post_init__(self) -> None:
        if not DOCUMENT_ID_PATTERN.fullmatch(self.document_id):
            raise ValueError("document_id must match doc-<32 lowercase hex chars>")
        if not SHA256_PATTERN.fullmatch(self.source_sha256):
            raise ValueError("source_sha256 must be 64 lowercase hex characters")
        if not isinstance(self.parser, ParserIdentity):
            raise ValueError("parser must be a ParserIdentity")
        _require_int(self.chunk_count, "chunk_count", 1)
        if not isinstance(self.indexed, bool):
            raise ValueError("indexed must be a bool")
        if isinstance(self.warnings, (str, bytes)) or not isinstance(self.warnings, tuple):
            raise ValueError("warnings must be a tuple")
        if any(not isinstance(warning, ParsingWarning) for warning in self.warnings):
            raise ValueError("every warning must be a ParsingWarning")
        if self.embedding is not None and not isinstance(self.embedding, EmbeddingIdentity):
            raise ValueError("embedding must be an EmbeddingIdentity or None")
        if self.receipt is not None and not isinstance(self.receipt, IndexingReceipt):
            raise ValueError("receipt must be an IndexingReceipt or None")

    def as_dict(self) -> dict[str, Any]:
        """Return a sanitized summary suitable for logs or responses."""
        return {
            "document_id": self.document_id,
            "source_sha256": self.source_sha256,
            "parser": self.parser.as_dict(),
            "chunk_count": self.chunk_count,
            "warnings": [warning.as_dict() for warning in self.warnings],
            "indexed": self.indexed,
            "embedding": None if self.embedding is None else self.embedding.as_dict(),
            "receipt": None if self.receipt is None else self.receipt.as_dict(),
        }
