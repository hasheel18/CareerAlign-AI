"""DOCX extraction parser backed by python-docx.

The OOXML package is validated for structure and archive safety before it is
opened by ``python-docx``. Paragraphs and tables are emitted in document order;
page numbers are unavailable without a layout engine and remain ``None``.
Extracted text is treated strictly as untrusted data.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from io import BytesIO

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from backend.schemas.ingestion import (
    BlockType,
    DocumentBlock,
    DocumentFormat,
    DocumentInput,
    ParsedDocument,
    ParserIdentity,
)

from ..config import IngestionConfig
from ..errors import (
    EmptyDocumentError,
    ErrorCode,
    IngestionError,
    InvalidDocumentError,
    ParserError,
)
from ..validation import normalize_text, validate_block_text, validate_docx_archive


def _library_version() -> str:
    try:
        return version("python-docx")
    except PackageNotFoundError:
        return "unknown"


def _style_name(paragraph: Paragraph) -> str:
    style = paragraph.style
    return style.name.lower() if style is not None and style.name else ""


def _classify_paragraph(style: str) -> BlockType | None:
    if "heading" in style or style in {"title", "subtitle"}:
        return BlockType.HEADING
    if "list" in style:
        return BlockType.LIST_ITEM
    return BlockType.PARAGRAPH


class DocxParser:
    """Extract ordered, normalized blocks from a DOCX document."""

    def __init__(self) -> None:
        self._identity = ParserIdentity(
            name="python-docx-docx-parser", library_version=_library_version()
        )

    @property
    def identity(self) -> ParserIdentity:
        """Return the parser identity recorded on parsed output."""
        return self._identity

    @property
    def supported_format(self) -> DocumentFormat:
        """Return the DOCX format identifier."""
        return DocumentFormat.DOCX

    def parse(self, document: DocumentInput, config: IngestionConfig) -> ParsedDocument:
        """Parse ``document`` into normalized paragraph and table-row blocks."""
        validate_docx_archive(
            document.content, config, document_id=document.document_id
        )
        try:
            docx_document = DocxDocument(BytesIO(document.content))
        except IngestionError:
            raise
        except Exception as exc:
            raise ParserError(document_id=document.document_id) from exc

        blocks: list[DocumentBlock] = []
        total_chars = 0
        section: str | None = None
        try:
            for child in docx_document.element.body.iterchildren():
                if isinstance(child, CT_P):
                    paragraph = Paragraph(child, docx_document)
                    raw = paragraph.text
                    if not raw or not raw.strip():
                        continue
                    total_chars += len(raw)
                    if total_chars > config.max_text_chars:
                        raise InvalidDocumentError(
                            ErrorCode.TEXT_LIMIT_EXCEEDED, document_id=document.document_id
                        )
                    text = validate_block_text(raw, config)
                    block_type = _classify_paragraph(_style_name(paragraph))
                    if block_type == BlockType.HEADING:
                        section = text
                    blocks.append(
                        self._make_block(
                            document.document_id,
                            len(blocks),
                            text,
                            block_type,
                            section,
                        )
                    )
                elif isinstance(child, CT_Tbl):
                    table = Table(child, docx_document)
                    for row in table.rows:
                        cells = [
                            normalize_text(cell.text)
                            for cell in row.cells
                            if normalize_text(cell.text)
                        ]
                        if not cells:
                            continue
                        raw = " | ".join(cells)
                        total_chars += len(raw)
                        if total_chars > config.max_text_chars:
                            raise InvalidDocumentError(
                                ErrorCode.TEXT_LIMIT_EXCEEDED, document_id=document.document_id
                            )
                        blocks.append(
                            self._make_block(
                                document.document_id,
                                len(blocks),
                                validate_block_text(raw, config),
                                BlockType.TABLE_ROW,
                                section,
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
            warnings=(),
        )

    @staticmethod
    def _make_block(
        document_id: str,
        index: int,
        text: str,
        block_type: BlockType,
        section: str | None,
    ) -> DocumentBlock:
        return DocumentBlock(
            block_id=f"{document_id}:b{index:04d}",
            index=index,
            text=text,
            block_type=block_type,
            section=section,
            page=None,
        )
