"""PDF extraction parser backed by pypdf.

Extracted text is untrusted data. Heading detection is intentionally limited
to simple, deterministic typographic cues; no text is rewritten, inferred, or
interpreted as instructions. Scanned or image-only PDFs fail explicitly because
OCR is out of scope.
"""

from __future__ import annotations

import re
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

from backend.schemas.ingestion import (
    MAX_SECTION_CHARS,
    BlockType,
    DocumentBlock,
    DocumentFormat,
    DocumentInput,
    ParsedDocument,
    ParserIdentity,
    ParsingWarning,
    ParsingWarningCode,
)

from ..config import IngestionConfig
from ..errors import (
    CorruptDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
    ErrorCode,
    IngestionError,
    InvalidDocumentError,
    ParserError,
)
from ..validation import normalize_text, validate_block_text, validate_magic_bytes

_NUMBERED_HEADING = re.compile(r"^\d+(?:\.\d+)*\.?\s+\S")


def _library_version() -> str:
    try:
        return version("pypdf")
    except PackageNotFoundError:
        return "unknown"


def _classify_heading(line: str) -> bool:
    if len(line) > MAX_SECTION_CHARS:
        return False
    if _NUMBERED_HEADING.match(line) or line.endswith(":"):
        return True
    return len(line) >= 3 and line.isupper() and any(char.isalpha() for char in line)


class PdfParser:
    """Extract ordered, normalized blocks from a PDF document."""

    def __init__(self) -> None:
        self._identity = ParserIdentity(
            name="pypdf-pdf-parser", library_version=_library_version()
        )

    @property
    def identity(self) -> ParserIdentity:
        """Return the parser identity recorded on parsed output."""
        return self._identity

    @property
    def supported_format(self) -> DocumentFormat:
        """Return the PDF format identifier."""
        return DocumentFormat.PDF

    def parse(self, document: DocumentInput, config: IngestionConfig) -> ParsedDocument:
        """Parse ``document`` into normalized page-aware blocks."""
        validate_magic_bytes(document.content, self.supported_format, document_id=document.document_id)
        try:
            reader = PdfReader(BytesIO(document.content), strict=True)
        except FileNotDecryptedError as exc:
            raise EncryptedDocumentError(document_id=document.document_id) from exc
        except PdfReadError as exc:
            raise CorruptDocumentError(document_id=document.document_id) from exc
        except IngestionError:
            raise
        except Exception as exc:
            raise ParserError(document_id=document.document_id) from exc

        if reader.is_encrypted:
            raise EncryptedDocumentError(document_id=document.document_id)
        if len(reader.pages) > config.max_pdf_pages:
            raise InvalidDocumentError(
                ErrorCode.PAGE_LIMIT_EXCEEDED, document_id=document.document_id
            )

        blocks: list[DocumentBlock] = []
        warnings: list[ParsingWarning] = []
        total_chars = 0
        section: str | None = None
        try:
            for page_number, page in enumerate(reader.pages, start=1):
                try:
                    raw_text = page.extract_text() or ""
                except FileNotDecryptedError as exc:
                    raise EncryptedDocumentError(document_id=document.document_id) from exc
                except Exception as exc:
                    raise ParserError(document_id=document.document_id) from exc

                lines = [normalize_text(line) for line in raw_text.splitlines()]
                lines = [line for line in lines if line]
                if not lines:
                    warnings.append(
                        ParsingWarning(code=ParsingWarningCode.EMPTY_PAGE, page=page_number)
                    )
                    continue

                for line in lines:
                    total_chars += len(line)
                    if total_chars > config.max_text_chars:
                        raise InvalidDocumentError(
                            ErrorCode.TEXT_LIMIT_EXCEEDED, document_id=document.document_id
                        )
                    text = validate_block_text(line, config)
                    is_heading = _classify_heading(text)
                    if is_heading:
                        section = text
                    block_index = len(blocks)
                    blocks.append(
                        DocumentBlock(
                            block_id=f"{document.document_id}:b{block_index:04d}",
                            index=block_index,
                            text=text,
                            block_type=BlockType.HEADING if is_heading else BlockType.PARAGRAPH,
                            section=section,
                            page=page_number,
                        )
                    )
        except IngestionError:
            raise
        except Exception as exc:
            raise ParserError(document_id=document.document_id) from exc

        if not blocks:
            raise EmptyDocumentError(document_id=document.document_id)
        return ParsedDocument(
            document_id=document.document_id,
            source_type=document.source_type,
            format=document.format,
            source_sha256=document.source_sha256,
            parser=self._identity,
            blocks=tuple(blocks),
            warnings=tuple(warnings),
        )
