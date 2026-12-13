"""Shared helpers for Phase 4 vector database adapters.

These helpers keep vector lookup, metadata translation, candidate filtering,
and deterministic ranking identical across backends. They never encode text or
generate vectors: every adapter consumes the PR 1 ``FrozenVectorSet`` unchanged.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..filters import MetadataFilter
from ..store import VectorHit
from ..vectors import FrozenVectorSet

_COLLECTION_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")

__all__ = [
    "conditions",
    "eligible_ids",
    "payloads",
    "query_vector",
    "rank_hits",
    "validate_collection_name",
    "validate_vector_set",
]


def validate_vector_set(vectors: Any) -> FrozenVectorSet:
    """Return a validated frozen vector set."""
    if not isinstance(vectors, FrozenVectorSet):
        raise TypeError("vectors must be a FrozenVectorSet")
    return vectors


def validate_collection_name(name: Any) -> str:
    """Return a collection name safe for local on-disk storage paths."""
    if not isinstance(name, str) or not _COLLECTION_PATTERN.fullmatch(name):
        raise ValueError("collection name must contain only letters, digits, and underscores")
    return name


def query_vector(vectors: FrozenVectorSet, query_id: str) -> np.ndarray:
    """Return a copy of the frozen query vector identified by ``query_id``."""
    validate_vector_set(vectors)
    if not isinstance(query_id, str) or not query_id.strip():
        raise ValueError("query_id must be a non-empty string")
    try:
        position = vectors.query_ids.index(query_id)
    except ValueError:
        raise KeyError(f"unknown query_id: {query_id}") from None
    return np.array(vectors.query_vectors[position], dtype=np.float64, copy=True)


def payloads(vectors: FrozenVectorSet) -> tuple[dict[str, str], ...]:
    """Return payload dicts aligned with ``passage_ids`` (text is payload only)."""
    validate_vector_set(vectors)
    return tuple(
        {
            "passage_id": passage_id,
            "category": metadata.category,
            "source_profile_id": metadata.source_profile_id,
            "text": metadata.text,
        }
        for passage_id, metadata in zip(vectors.passage_ids, vectors.passage_metadata)
    )


def conditions(filters: MetadataFilter | None) -> tuple[tuple[str, str], ...]:
    """Return ``(field, value)`` pairs for an approved metadata filter."""
    if filters is None:
        return ()
    if not isinstance(filters, MetadataFilter):
        raise TypeError("filters must be a MetadataFilter or None")
    return tuple((condition.field, condition.value) for condition in filters.conditions)


def eligible_ids(
    vectors: FrozenVectorSet,
    filters: MetadataFilter | None,
) -> frozenset[str]:
    """Return every eligible passage ID for a filter (full corpus when unfiltered)."""
    validate_vector_set(vectors)
    if filters is None:
        return frozenset(vectors.passage_ids)
    if not isinstance(filters, MetadataFilter):
        raise TypeError("filters must be a MetadataFilter or None")
    return filters.eligible_ids(vectors)


def rank_hits(
    passage_ids: Sequence[str],
    scores: Sequence[float],
    k: int,
    *,
    eligible: frozenset[str] | None = None,
    require_eligible: bool = False,
) -> tuple[VectorHit, ...]:
    """Rank candidates deterministically and return sequential top-k hits.

    Ordering is descending score with ascending passage ID as tie-breaker,
    matching the Phase 3 NumPy exact baseline. Candidates outside ``eligible``
    are discarded before ranking; this supports backends without native
    metadata filtering. Backends that do filter natively set
    ``require_eligible=True`` so an ineligible result is a hard failure. No
    eligible candidate is silently truncated because callers request the full
    candidate set.
    """
    if isinstance(passage_ids, (str, bytes)) or isinstance(scores, (str, bytes)):
        raise TypeError("passage_ids and scores must be sequences")
    ids = tuple(passage_ids)
    values = tuple(float(score) for score in scores)
    if len(ids) != len(values):
        raise ValueError("passage_ids and scores must have equal length")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate passage IDs in backend results")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("backend returned non-finite scores")
    if require_eligible and eligible is not None and any(
        item_id not in eligible for item_id in ids
    ):
        raise ValueError("backend returned an ineligible passage ID")

    candidates = [
        (item_id, value)
        for item_id, value in zip(ids, values)
        if eligible is None or item_id in eligible
    ]
    ordered = sorted(candidates, key=lambda item: (-item[1], item[0]))
    return tuple(
        VectorHit(item_id=item_id, rank=position, score=score)
        for position, (item_id, score) in enumerate(ordered[:k], start=1)
    )
