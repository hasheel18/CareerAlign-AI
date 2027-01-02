"""Lazy parser registry for supported document formats.

Concrete parser modules are imported only when a format is requested so that
importing ``backend.ingestion`` loads no native or third-party parsing library.
"""

from __future__ import annotations

from collections.abc import Callable

from backend.schemas.ingestion import DocumentFormat

from ..ports import DocumentParser

PARSER_NAMES: tuple[str, ...] = ("pdf", "docx", "html")

__all__ = ["PARSER_NAMES", "build_parser"]


def _build_pdf_parser() -> DocumentParser:
    from .pdf import PdfParser

    return PdfParser()


def _build_docx_parser() -> DocumentParser:
    from .docx import DocxParser

    return DocxParser()


def _build_html_parser() -> DocumentParser:
    from .html import HtmlParser

    return HtmlParser()


_FACTORIES: dict[DocumentFormat, Callable[[], DocumentParser]] = {
    DocumentFormat.PDF: _build_pdf_parser,
    DocumentFormat.DOCX: _build_docx_parser,
    DocumentFormat.HTML: _build_html_parser,
}


def build_parser(format: DocumentFormat) -> DocumentParser:
    """Return a new parser instance for ``format``."""
    if not isinstance(format, DocumentFormat):
        raise ValueError("format must be a DocumentFormat")
    try:
        return _FACTORIES[format]()
    except KeyError as exc:
        raise ValueError(f"unsupported document format: {format}") from exc
