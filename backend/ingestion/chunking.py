"""Deterministic, section-aware chunking of parsed document blocks.

Chunk boundaries respect word boundaries and section changes. Each emitted
chunk retains ordered ``DocumentBlock.block_id`` provenance and the page range
of its contributing blocks so downstream grounding and verification can trace
text back to the source document.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from backend.schemas.ingestion import Chunk, ParsedDocument

from .config import ChunkingConfig
from .errors import ChunkingError


@dataclass(frozen=True)
class _Unit:
    """One word with its original block and page provenance."""

    word: str
    block_id: str
    page: int | None


def _text_of(units: Sequence[_Unit]) -> str:
    return " ".join(unit.word for unit in units)


def _block_ids_of(units: Sequence[_Unit]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for unit in units:
        if unit.block_id not in seen:
            seen.add(unit.block_id)
            ordered.append(unit.block_id)
    return tuple(ordered)


def _overlap_of(units: Sequence[_Unit], overlap_chars: int) -> tuple[_Unit, ...]:
    """Return trailing whole words within ``overlap_chars``, never all units."""
    if overlap_chars <= 0 or len(units) <= 1:
        return ()
    selected: list[_Unit] = []
    used = 0
    for unit in reversed(units):
        addition = len(unit.word) + (1 if selected else 0)
        if used + addition > overlap_chars:
            break
        selected.append(unit)
        used += addition
    if len(selected) >= len(units):
        selected = selected[: len(units) - 1]
    selected.reverse()
    return tuple(selected)


def chunk_document(
    parsed: ParsedDocument,
    config: ChunkingConfig | None = None,
) -> tuple[Chunk, ...]:
    """Split ``parsed.blocks`` into deterministic, traceable chunks."""
    settings = ChunkingConfig() if config is None else config
    if not isinstance(parsed, ParsedDocument):
        raise ChunkingError()
    if not isinstance(settings, ChunkingConfig):
        raise ChunkingError()

    chunks: list[Chunk] = []
    buffer: list[_Unit] = []
    current_section: str | None = None

    def emit(units: Sequence[_Unit], section: str | None) -> None:
        text = _text_of(units)
        if not text:
            return
        pages = sorted({unit.page for unit in units if unit.page is not None})
        chunks.append(
            Chunk(
                document_id=parsed.document_id,
                source_type=parsed.source_type,
                chunk_index=len(chunks),
                text=text,
                source_blocks=_block_ids_of(units),
                section=section,
                page_start=pages[0] if pages else None,
                page_end=pages[-1] if pages else None,
                source_url=parsed.source_url,
            )
        )

    try:
        for block in parsed.blocks:
            if block.section != current_section:
                if buffer:
                    emit(buffer, current_section)
                    buffer = []
                current_section = block.section

            for word in block.text.split():
                unit = _Unit(word=word, block_id=block.block_id, page=block.page)
                candidate = buffer + [unit]
                if buffer and len(_text_of(candidate)) > settings.target_chars:
                    emit(buffer, current_section)
                    buffer = list(_overlap_of(buffer, settings.overlap_chars)) + [unit]
                else:
                    buffer = candidate

        if buffer:
            emit(buffer, current_section)
    except ChunkingError:
        raise
    except Exception as exc:
        raise ChunkingError(document_id=parsed.document_id) from exc

    if not chunks:
        raise ChunkingError(document_id=parsed.document_id)
    return tuple(chunks)
