"""Phase 4 metric integration built on the unchanged Phase 3 metrics.

For filtered slices an in-memory dataset view selects the eligible corpus.
Backend results keep their real top-k order and ranks; any unreturned eligible
passages are appended after them so Phase 3 derives denominators from the full
eligible corpus without counting those passages as retrieved.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from experiments.embedding_evaluation.dataset import EmbeddingDataset, fingerprint_dataset
from experiments.embedding_evaluation.metrics import (
    METRIC_KEYS,
    NDCG_CUTOFF,
    EvaluationResult,
    evaluate_retrieval,
)
from experiments.embedding_evaluation.retrieval import (
    EmbeddingOutput,
    QueryRanking,
    RankedPassage,
    RetrievalResult,
    grade_lookup,
)

from .filters import MetadataFilter
from .store import VectorHit
from .vectors import FrozenVectorSet

__all__ = ["evaluate_backend", "filtered_dataset_view", "parity_deltas"]


def filtered_dataset_view(
    dataset: EmbeddingDataset,
    filters: MetadataFilter,
) -> EmbeddingDataset:
    """Return a new dataset view containing only eligible passages.

    The original dataset is never mutated. Judgments for ineligible passages
    are excluded; all other fields and all queries are copied unchanged.
    """
    if not isinstance(dataset, EmbeddingDataset):
        raise TypeError("dataset must be an EmbeddingDataset")
    if not isinstance(filters, MetadataFilter):
        raise TypeError("filters must be a MetadataFilter")
    eligible = filters.eligible_ids_from_corpus(dataset.corpus)
    corpus = tuple(passage for passage in dataset.corpus if passage.passage_id in eligible)
    judgments = tuple(
        judgment
        for judgment in dataset.relevance_judgments
        if judgment.passage_id in eligible
    )
    return replace(dataset, corpus=corpus, relevance_judgments=judgments)


def _validated_hits(
    hits: Sequence[VectorHit],
    query_id: str,
    eligible: frozenset[str],
) -> tuple[VectorHit, ...]:
    if isinstance(hits, (str, bytes)) or not isinstance(hits, (tuple, list)):
        raise TypeError(f"hits for {query_id} must be a sequence")
    values = tuple(hits)
    seen: set[str] = set()
    for position, hit in enumerate(values, start=1):
        if not isinstance(hit, VectorHit):
            raise TypeError(f"hits for {query_id} must contain VectorHit objects")
        if hit.item_id not in eligible:
            raise ValueError(f"hit {hit.item_id} is not eligible for {query_id}")
        if hit.item_id in seen:
            raise ValueError(f"duplicate hit ID for {query_id}: {hit.item_id}")
        seen.add(hit.item_id)
        if hit.rank != position:
            raise ValueError(f"non-sequential rank for {query_id} at position {position}")
        if not math.isfinite(hit.score):
            raise ValueError(f"non-finite score for {query_id} at position {position}")
    return values


def evaluate_backend(
    vectors: FrozenVectorSet,
    dataset: EmbeddingDataset,
    rankings_by_query: Mapping[str, Sequence[VectorHit]],
    model_id: str,
    *,
    filters: MetadataFilter | None = None,
) -> EvaluationResult:
    """Evaluate backend hits with Phase 3 metrics over the correct corpus."""
    if not isinstance(vectors, FrozenVectorSet):
        raise TypeError("vectors must be a FrozenVectorSet")
    if not isinstance(dataset, EmbeddingDataset):
        raise TypeError("dataset must be an EmbeddingDataset")
    if not isinstance(rankings_by_query, Mapping):
        raise TypeError("rankings_by_query must be a mapping")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    if filters is not None and not isinstance(filters, MetadataFilter):
        raise TypeError("filters must be a MetadataFilter or None")

    view = filtered_dataset_view(dataset, filters) if filters is not None else dataset
    eligible = (
        filters.eligible_ids(vectors)
        if filters is not None
        else frozenset(passage.passage_id for passage in dataset.corpus)
    )
    if filters is not None:
        view_ids = frozenset(passage.passage_id for passage in view.corpus)
        if view_ids != eligible:
            raise ValueError("filtered view and frozen metadata have different eligible sets")

    source_fingerprint = fingerprint_dataset(view)
    grades = grade_lookup(view)
    categories = {query.query_id: query.category for query in view.queries}

    rankings: list[QueryRanking] = []
    for query_id, raw_hits in sorted(rankings_by_query.items()):
        if query_id not in categories:
            raise ValueError(f"unknown query_id: {query_id}")
        hits = _validated_hits(raw_hits, query_id, eligible)
        returned = {hit.item_id for hit in hits}
        missing = tuple(sorted(eligible - returned))
        # Appended passages start at rank k+1. They can only stay outside the
        # evaluated cutoffs when the real hits already fill the largest cutoff.
        if missing and len(hits) < NDCG_CUTOFF:
            raise ValueError(
                f"padding requires at least {NDCG_CUTOFF} returned hits when "
                "eligible passages are missing"
            )
        padded = hits + tuple(
            VectorHit(passage_id, len(hits) + position + 1, 0.0)
            for position, passage_id in enumerate(missing)
        )
        results = tuple(
            RankedPassage(
                query_id=query_id,
                passage_id=hit.item_id,
                score=hit.score,
                relevance=grades.get((query_id, hit.item_id), 0),
                rank=position,
            )
            for position, hit in enumerate(padded, start=1)
        )
        rankings.append(QueryRanking(query_id=query_id, results=results))

    result = RetrievalResult(
        model_id=model_id,
        dataset_id=view.dataset_id,
        dataset_version=view.version,
        dataset_fingerprint=source_fingerprint,
        passage_embeddings=EmbeddingOutput(
            role="passage",
            model_id=model_id,
            row_count=len(view.corpus),
            dimensions=vectors.dimensions,
        ),
        query_embeddings=EmbeddingOutput(
            role="query",
            model_id=model_id,
            row_count=len(view.queries),
            dimensions=vectors.dimensions,
        ),
        rankings=tuple(rankings),
    )
    return evaluate_retrieval(result, dataset=view)


def parity_deltas(
    baseline: EvaluationResult, backend: EvaluationResult
) -> dict[str, float | None]:
    """Return per-key macro-mean differences from baseline to backend."""
    baseline_means = baseline.macro.means
    backend_means = backend.macro.means
    deltas: dict[str, float | None] = {}
    for key in METRIC_KEYS:
        left = baseline_means.get(key)
        right = backend_means.get(key)
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            deltas[key] = float(right) - float(left)
        else:
            deltas[key] = None
    return deltas
