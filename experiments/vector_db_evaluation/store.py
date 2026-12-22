"""Backend-neutral contract for Phase 4 vector database evaluation.

The interface is deliberately minimal: every candidate receives frozen vectors
once, answers queries by query ID, and returns deterministic ranked hits.
Persistence paths, index parameters, and client lifecycle are backend-specific
constructor concerns and are not part of this protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .filters import MetadataFilter
from .vectors import FrozenVectorSet

__all__ = ["VectorHit", "VectorStore"]


@dataclass(frozen=True)
class VectorHit:
    """One ranked result returned by a vector store."""

    item_id: str
    rank: int
    score: float

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {"item_id": self.item_id, "rank": self.rank, "score": self.score}


@runtime_checkable
class VectorStore(Protocol):
    """Minimum operations shared by every Phase 4 evaluation candidate."""

    def build(self, vectors: FrozenVectorSet) -> None:
        """Initialize the index and insert the supplied precomputed vectors."""
        ...

    def query(
        self,
        query_id: str,
        k: int,
        *,
        filters: MetadataFilter | None = None,
    ) -> tuple[VectorHit, ...]:
        """Return up to ``k`` ranked hits for a query vector from ``vectors``."""
        ...
