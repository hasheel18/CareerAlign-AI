"""Pydantic response contracts for the ingestion verification API.

These models describe only sanitized summaries; extracted document text, raw
bytes, candidate IDs, and local paths are never part of the HTTP contract.
"""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Fixed health status with no environment or document details."""

    status: str = "ok"


class ParserInfo(BaseModel):
    """Identity of the parser that processed a document."""

    name: str
    library_version: str
    contract_version: int


class WarningInfo(BaseModel):
    """Fixed, safe extraction-quality warning."""

    code: str
    message: str
    page: int | None = None


class EmbeddingInfo(BaseModel):
    """Identity of an embedding configuration, when configured."""

    model_id: str
    revision: str
    dimension: int


class ReceiptInfo(BaseModel):
    """Sink-reported indexing receipt, when indexing is configured."""

    document_id: str
    indexed_chunk_ids: list[str]
    embedding: EmbeddingInfo


class IngestionResponse(BaseModel):
    """Sanitized summary of one completed ingestion run."""

    document_id: str
    source_sha256: str
    parser: ParserInfo
    chunk_count: int
    warnings: list[WarningInfo]
    indexed: bool
    embedding: EmbeddingInfo | None = None
    receipt: ReceiptInfo | None = None


class ErrorDetail(BaseModel):
    """Sanitized failure detail derived from ``IngestionErrorInfo``."""

    code: str
    stage: str
    message: str
    document_id: str | None = None


class ErrorResponse(BaseModel):
    """Uniform error envelope returned for every HTTP failure."""

    error: ErrorDetail
