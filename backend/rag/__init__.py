"""Phase 7 retrieval contracts and error taxonomy.

Group 1 provides provider-neutral data contracts (in ``backend.schemas.retrieval``)
and sanitized error definitions. No retrieval service, storage adapter,
embedding model, vector database, HTTP endpoint, agent, or LangGraph workflow
is implemented in this package yet.
"""

from __future__ import annotations

from .errors import (
    RetrievalError,
    RetrievalErrorCode,
    RetrievalErrorInfo,
    RetrievalStage,
)

__all__ = [
    "RetrievalError",
    "RetrievalErrorCode",
    "RetrievalErrorInfo",
    "RetrievalStage",
]
