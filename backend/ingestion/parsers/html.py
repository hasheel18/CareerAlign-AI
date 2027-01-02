"""Standard-library HTML extraction parser.

HTML is untrusted data: this parser builds no DOM, executes no scripts, resolves
no character-reference DTDs, and makes no network requests. Only headings,
paragraphs, blockquotes, and list items outside excluded elements become plain
text blocks. UTF-8 is decoded with replacement so malformed bytes never fail
open into partial binary content.
"""

from __future__ import annotations

import platform
from html.parser import HTMLParser

from backend.schemas.ingestion import (
    MAX_SECTION_CHARS,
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
from ..validation import normalize_text, validate_block_text, validate_magic_bytes

_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_PARAGRAPH_TAGS = frozenset({"p", "blockquote", "dd", "dt"})
_LIST_ITEM_TAGS = frozenset({"li"})
_CONTENT_TAGS = _HEADING_TAGS | _PARAGRAPH_TAGS | _LIST_ITEM_TAGS
_EXCLUDED_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "template",
        "iframe",
        "svg",
        "canvas",
        "object",
        "embed",
        "applet",
        "math",
        "head",
        "nav",
        "header",
        "footer",
        "aside",
        "form",
        "button",
        "input",
        "select",
        "textarea",
        "audio",
        "video",
        "picture",
        "frameset",
        "noframes",
    }
)
_VOID_TAGS = frozenset(
    {"input", "embed", "area", "base", "col", "hr", "img", "link", "meta", "param", "source", "track", "wbr"}
)
# HTML5 implicitly closes an unclosed <head> when <body> begins.


class _HtmlTextExtractor(HTMLParser):
    """Event-driven collector of normalized, provenance-tagged text blocks."""

    def __init__(self, *, document_id: str, config: IngestionConfig) -> None:
        super().__init__(convert_charrefs=True)
        self._document_id = document_id
        self._config = config
        self._excluded: list[str] = []
        self._active_tag: str | None = None
        self._parts: list[str] = []
        self._blocks: list[DocumentBlock] = []
        self._total_chars = 0
        self._section: str | None = None

    @property
    def blocks(self) -> tuple[DocumentBlock, ...]:
        return tuple(self._blocks)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lowered = tag.lower()
        if lowered == "body" and "head" in self._excluded:
            while self._excluded:
                if self._excluded.pop() == "head":
                    break
        if lowered in _EXCLUDED_TAGS:
            if lowered not in _VOID_TAGS:
                self._excluded.append(lowered)
            return
        if self._excluded:
            return
        if lowered in _CONTENT_TAGS:
            self._flush()
            self._active_tag = lowered

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.lower()
        if lowered in _EXCLUDED_TAGS:
            if lowered in self._excluded:
                while self._excluded:
                    if self._excluded.pop() == lowered:
                        break
            return
        if self._excluded:
            return
        if lowered == self._active_tag:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._excluded or self._active_tag is None:
            return
        self._parts.append(data)

    def handle_comment(self, data: str) -> None:
        return

    def handle_decl(self, decl: str) -> None:
        return

    def handle_pi(self, data: str) -> None:
        return

    def unknown_decl(self, data: str) -> None:
        return

    def close(self) -> None:
        self._flush()
        super().close()

    def _flush(self) -> None:
        tag = self._active_tag
        self._active_tag = None
        parts = self._parts
        self._parts = []
        if tag is None or not parts:
            return
        raw = "".join(parts)
        if not raw.strip():
            return
        if self._total_chars + len(raw) > self._config.max_text_chars:
            raise InvalidDocumentError(
                ErrorCode.TEXT_LIMIT_EXCEEDED, document_id=self._document_id
            )
        self._total_chars += len(raw)
        text = validate_block_text(raw, self._config)
        if tag in _HEADING_TAGS:
            block_type = BlockType.HEADING
            self._section = normalize_text(text[:MAX_SECTION_CHARS]) or None
        elif tag in _LIST_ITEM_TAGS:
            block_type = BlockType.LIST_ITEM
        else:
            block_type = BlockType.PARAGRAPH
        index = len(self._blocks)
        self._blocks.append(
            DocumentBlock(
                block_id=f"{self._document_id}:b{index:04d}",
                index=index,
                text=text,
                block_type=block_type,
                section=self._section,
                page=None,
            )
        )


class HtmlParser:
    """Extract ordered, normalized text blocks from an HTML document."""

    def __init__(self) -> None:
        self._identity = ParserIdentity(
            name="stdlib-html-parser", library_version=platform.python_version()
        )

    @property
    def identity(self) -> ParserIdentity:
        """Return the parser identity recorded on parsed output."""
        return self._identity

    @property
    def supported_format(self) -> DocumentFormat:
        """Return the HTML format identifier."""
        return DocumentFormat.HTML

    def parse(self, document: DocumentInput, config: IngestionConfig) -> ParsedDocument:
        """Parse ``document`` into normalized, provenance-tagged text blocks."""
        validate_magic_bytes(
            document.content, self.supported_format, document_id=document.document_id
        )
        try:
            html = document.content.decode("utf-8", errors="replace")
            extractor = _HtmlTextExtractor(
                document_id=document.document_id, config=config
            )
            extractor.feed(html)
            extractor.close()
            blocks = extractor.blocks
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
            blocks=blocks,
            warnings=(),
            source_url=document.source_url,
        )
