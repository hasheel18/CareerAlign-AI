"""Configuration limits for ingestion and deterministic chunking."""

from __future__ import annotations

from dataclasses import dataclass


def _require_positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


@dataclass(frozen=True)
class IngestionConfig:
    """Input, archive-safety, and extraction limits applied by the pipeline.

    Defaults are conservative and configurable; they are not tuned on real
    candidate documents. No uploaded bytes or extracted text are persisted.
    """

    max_file_bytes: int = 10 * 1024 * 1024
    max_filename_length: int = 255
    max_candidate_id_length: int = 128
    max_text_chars: int = 2_000_000
    max_pdf_pages: int = 300
    max_docx_entries: int = 200
    max_docx_uncompressed_bytes: int = 50 * 1024 * 1024
    max_docx_entry_bytes: int = 25 * 1024 * 1024
    max_docx_compression_ratio: float = 500.0
    min_docx_compressed_bytes_for_ratio: int = 1024

    def __post_init__(self) -> None:
        for label in (
            "max_file_bytes",
            "max_filename_length",
            "max_candidate_id_length",
            "max_text_chars",
            "max_pdf_pages",
            "max_docx_entries",
            "max_docx_uncompressed_bytes",
            "max_docx_entry_bytes",
            "min_docx_compressed_bytes_for_ratio",
        ):
            _require_positive_int(getattr(self, label), label)
        if (
            isinstance(self.max_docx_compression_ratio, bool)
            or not isinstance(self.max_docx_compression_ratio, (int, float))
            or self.max_docx_compression_ratio <= 1.0
        ):
            raise ValueError("max_docx_compression_ratio must be a number > 1.0")
        if self.max_docx_entry_bytes > self.max_docx_uncompressed_bytes:
            raise ValueError("max_docx_entry_bytes cannot exceed max_docx_uncompressed_bytes")


@dataclass(frozen=True)
class ChunkingConfig:
    """Deterministic character-budget chunking settings.

    Chunks never split words and never span section boundaries. ``overlap_chars``
    is a soft cap on trailing words reused as overlap; the actual overlap will
    be slightly smaller because whole words are preserved.
    """

    target_chars: int = 1000
    overlap_chars: int = 150

    def __post_init__(self) -> None:
        _require_positive_int(self.target_chars, "target_chars")
        if isinstance(self.overlap_chars, bool) or not isinstance(self.overlap_chars, int):
            raise ValueError("overlap_chars must be an integer")
        if self.overlap_chars < 0 or self.overlap_chars >= self.target_chars:
            raise ValueError("overlap_chars must be >= 0 and < target_chars")


@dataclass(frozen=True)
class EmbeddingConfig:
    """Bounded batching settings for provider-neutral embedding generation.

    Defaults are provisional and independent of any specific embedding model.
    """

    batch_size: int = 32
    max_batch_chars: int = 32_000

    def __post_init__(self) -> None:
        _require_positive_int(self.batch_size, "batch_size")
        _require_positive_int(self.max_batch_chars, "max_batch_chars")
