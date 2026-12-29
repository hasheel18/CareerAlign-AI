"""Shared, provider-neutral validation and error-translation helpers for adapters."""

from __future__ import annotations

from collections.abc import Sequence

from backend.schemas.retrieval import MAX_TOP_K, VectorMatch

from ..errors import RetrievalError, RetrievalFailedError

__all__ = ["ensure_deterministic_hits", "translate_store_error"]


def ensure_deterministic_hits(
    hits: Sequence[VectorMatch], *, top_k: int
) -> tuple[VectorMatch, ...]:
    """Validate provider output without silently modifying it.

    Requires unique chunk IDs, sequential 1-based ranks, finite scores,
    descending score order with ascending ``chunk_id`` tie-breaking, and at
    most ``top_k`` hits.
    """
    if isinstance(hits, (str, bytes)) or not isinstance(hits, Sequence):
        raise TypeError("hits must be a sequence of VectorMatch")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be an integer between 1 and {MAX_TOP_K}")
    ordered = tuple(hits)
    if len(ordered) > top_k:
        raise ValueError("hit count exceeds top_k")

    seen: set[str] = set()
    for position, hit in enumerate(ordered, start=1):
        if not isinstance(hit, VectorMatch):
            raise ValueError("hits must contain VectorMatch objects")
        if hit.chunk_id in seen:
            raise ValueError("duplicate chunk_id in hits")
        seen.add(hit.chunk_id)
        if hit.rank != position:
            raise ValueError("hit ranks must be sequential from 1")
        if position > 1:
            previous = ordered[position - 2]
            if hit.score > previous.score:
                raise ValueError("hit scores are not non-increasing")
            if hit.score == previous.score and hit.chunk_id < previous.chunk_id:
                raise ValueError("tied hits are not ordered by ascending chunk_id")
    return ordered


def translate_store_error(error: Exception) -> RetrievalError:
    """Return a sanitized ``RetrievalError`` for a backend exception.

    Existing ``RetrievalError`` instances pass through unchanged. Callers must
    raise the returned error ``from error`` so the original remains available
    for local debugging without entering messages sent to callers.
    """
    if isinstance(error, RetrievalError):
        return error
    return RetrievalFailedError()
