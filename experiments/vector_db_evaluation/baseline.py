"""NumPy exact retrieval baseline for Phase 4.

This adapter reuses Phase 3 ``run_retrieval`` directly. It supplies the frozen
vectors through an in-memory model facade, so no second similarity algorithm,
tie-break rule, or scoring implementation is introduced.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from experiments.embedding_evaluation.dataset import (
    EmbeddingDataset,
    fingerprint_dataset,
)
from experiments.embedding_evaluation.models import CpuExecutionConfig, EmbeddingModel
from experiments.embedding_evaluation.retrieval import (
    QueryRanking,
    RetrievalResult,
    run_retrieval,
)

from .filters import MetadataFilter
from .store import VectorHit
from .vectors import FROZEN_CANDIDATE, FrozenVectorSet

__all__ = ["NumpyExactBaseline"]


class _VectorLookupModel:
    """Expose frozen matrices through the Phase 3 ``EmbeddingModel`` protocol."""

    def __init__(self, vectors: FrozenVectorSet) -> None:
        self._vectors = vectors

    @property
    def candidate(self) -> Any:
        """Return the frozen candidate identity."""
        return FROZEN_CANDIDATE

    @property
    def execution(self) -> CpuExecutionConfig:
        """Return CPU-only execution settings."""
        return CpuExecutionConfig()

    def encode(self, texts: Sequence[str], *, role: str) -> np.ndarray:
        """Return the frozen matrix for a role; text is never re-encoded."""
        expected = (
            len(self._vectors.passage_ids) if role == "passage" else len(self._vectors.query_ids)
        )
        if role not in ("passage", "query"):
            raise ValueError(f"role must be passage or query, got {role!r}")
        values = tuple(texts)
        if len(values) != expected:
            raise ValueError(f"{role} text count does not match the frozen vectors")
        return (
            self._vectors.passage_vectors
            if role == "passage"
            else self._vectors.query_vectors
        )


class NumpyExactBaseline:
    """Exact cosine control implementing the common vector-store contract."""

    def __init__(self, dataset: EmbeddingDataset) -> None:
        if not isinstance(dataset, EmbeddingDataset):
            raise TypeError("dataset must be an EmbeddingDataset")
        self._dataset = dataset
        self._vectors: FrozenVectorSet | None = None
        self._result: RetrievalResult | None = None

    def build(self, vectors: FrozenVectorSet) -> None:
        """Run Phase 3 exact retrieval over the supplied frozen vectors."""
        if not isinstance(vectors, FrozenVectorSet):
            raise TypeError("vectors must be a FrozenVectorSet")
        if fingerprint_dataset(self._dataset) != vectors.dataset_fingerprint:
            raise ValueError("frozen vectors do not match the baseline dataset")
        lookup = _VectorLookupModel(vectors)
        self._result = run_retrieval(
            lambda _formatter: lookup,
            FROZEN_CANDIDATE,
            dataset=self._dataset,
        )
        self._vectors = vectors

    def query(
        self,
        query_id: str,
        k: int,
        *,
        filters: MetadataFilter | None = None,
    ) -> tuple[VectorHit, ...]:
        """Return top-k exact hits, optionally restricted to eligible passages."""
        if self._result is None or self._vectors is None:
            raise RuntimeError("baseline has not been built")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if filters is not None and not isinstance(filters, MetadataFilter):
            raise TypeError("filters must be a MetadataFilter or None")

        ranking = next(
            (item for item in self._result.rankings if item.query_id == query_id),
            None,
        )
        if ranking is None:
            raise KeyError(f"unknown query_id: {query_id}")

        eligible = filters.eligible_ids(self._vectors) if filters is not None else None
        hits: list[VectorHit] = []
        for item in ranking.results:
            if eligible is not None and item.passage_id not in eligible:
                continue
            hits.append(VectorHit(item.passage_id, len(hits) + 1, item.score))
            if len(hits) == k:
                break
        return tuple(hits)

    def retrieval_result(self) -> RetrievalResult:
        """Return the cached Phase 3 result for direct parity checks."""
        if self._result is None:
            raise RuntimeError("baseline has not been built")
        return self._result

    def ranking(self, query_id: str) -> QueryRanking:
        """Return the full cached Phase 3 ranking for one query."""
        if self._result is None:
            raise RuntimeError("baseline has not been built")
        for ranking in self._result.rankings:
            if ranking.query_id == query_id:
                return ranking
        raise KeyError(f"unknown query_id: {query_id}")
