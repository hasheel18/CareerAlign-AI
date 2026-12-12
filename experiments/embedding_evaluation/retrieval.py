"""Exact NumPy retrieval over the Phase 3A embedding evaluation dataset.

This module composes existing infrastructure: it loads and fingerprints the
dataset through ``dataset.py``, accepts an ``EmbeddingModel`` from Group 1, and
injects the Group 2 formatter through Group 1's formatter integration point.
It contains no evaluation metrics, persistence, or benchmark orchestration.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import (
    DATASET_PATH,
    EmbeddingDataset,
    fingerprint_dataset,
    load_dataset,
)
from .formatting import formatter_for
from .models import EmbeddingModel, ModelCandidate, Role, TextFormatter

__all__ = [
    "EmbeddingOutput",
    "ModelFactory",
    "QueryRanking",
    "RankedPassage",
    "RetrievalResult",
    "grade_for",
    "grade_lookup",
    "run_retrieval",
]

ModelFactory = Callable[[TextFormatter], EmbeddingModel]

_SCORE_TOLERANCE = 1e-9


def _validated_matrix(raw: Any, expected_rows: int, label: str) -> np.ndarray:
    try:
        matrix = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} embeddings are not a rectangular array") from exc
    if matrix.ndim != 2:
        raise ValueError(f"{label} embeddings must be a 2-D array")
    if matrix.shape[0] != expected_rows:
        raise ValueError(
            f"{label} embedding row count is {matrix.shape[0]}, expected {expected_rows}"
        )
    if matrix.shape[1] < 1:
        raise ValueError(f"{label} embeddings have zero dimensions")
    if not np.issubdtype(matrix.dtype, np.number) or np.iscomplexobj(matrix):
        raise ValueError(f"{label} embeddings must be real numeric values")
    matrix = matrix.astype(np.float64, copy=False)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{label} embeddings contain NaN or infinite values")
    return matrix


def _l2_normalize(matrix: np.ndarray, label: str) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError(f"{label} embeddings contain a zero-norm vector")
    return matrix / norms


def _validated_scores(scores: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(scores)):
        raise ValueError("cosine scores contain NaN or infinite values")
    if np.any(scores < -1.0 - _SCORE_TOLERANCE) or np.any(scores > 1.0 + _SCORE_TOLERANCE):
        raise ValueError("cosine scores are outside the expected [-1, 1] range")
    return np.clip(scores, -1.0, 1.0)


def _validate_ordering(ranked: Sequence[RankedPassage]) -> None:
    for position, item in enumerate(ranked, start=1):
        if item.rank != position:
            raise ValueError("ranking positions are not sequential")
        if position > 1:
            previous = ranked[position - 2]
            if item.score > previous.score:
                raise ValueError("ranking scores are not non-increasing")
            if item.score == previous.score and item.passage_id < previous.passage_id:
                raise ValueError("tied passages are not ordered by ascending passage ID")


@dataclass(frozen=True)
class EmbeddingOutput:
    """Metadata describing one validated embedding batch."""

    role: Role
    model_id: str
    row_count: int
    dimensions: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "model_id": self.model_id,
            "row_count": self.row_count,
            "dimensions": self.dimensions,
        }


@dataclass(frozen=True)
class RankedPassage:
    """One passage ranked for one query under closed-world relevance."""

    query_id: str
    passage_id: str
    score: float
    relevance: int
    rank: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "passage_id": self.passage_id,
            "score": self.score,
            "relevance": self.relevance,
            "rank": self.rank,
        }


@dataclass(frozen=True)
class QueryRanking:
    """Complete deterministic ranking for one query."""

    query_id: str
    results: tuple[RankedPassage, ...]

    def top(self, k: int) -> tuple[RankedPassage, ...]:
        """Return the first ``k`` ranked passages."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        return self.results[:k]

    def as_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "results": [item.as_dict() for item in self.results],
        }


@dataclass(frozen=True)
class RetrievalResult:
    """Complete retrieval output for one model over one validated dataset."""

    model_id: str
    dataset_id: str
    dataset_version: int
    dataset_fingerprint: str
    passage_embeddings: EmbeddingOutput
    query_embeddings: EmbeddingOutput
    rankings: tuple[QueryRanking, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "dataset_fingerprint": self.dataset_fingerprint,
            "passage_embeddings": self.passage_embeddings.as_dict(),
            "query_embeddings": self.query_embeddings.as_dict(),
            "rankings": [item.as_dict() for item in self.rankings],
        }


def grade_lookup(dataset: EmbeddingDataset) -> dict[tuple[str, str], int]:
    """Return explicit grades; missing pairs are 0 under the closed-world rule."""
    if not isinstance(dataset, EmbeddingDataset):
        raise TypeError("dataset must be an EmbeddingDataset")
    return {
        (item.query_id, item.passage_id): item.relevance
        for item in dataset.relevance_judgments
    }


def grade_for(dataset: EmbeddingDataset, query_id: str, passage_id: str) -> int:
    """Return the closed-world relevance grade for one query-passage pair."""
    return grade_lookup(dataset).get((query_id, passage_id), 0)


def run_retrieval(
    model_factory: ModelFactory,
    candidate: ModelCandidate,
    *,
    dataset: EmbeddingDataset | None = None,
    dataset_path: Path | None = None,
) -> RetrievalResult:
    """Encode the dataset and rank every passage for every query.

    ``model_factory`` receives the Group 2 formatter produced for ``candidate``
    so callers can inject it through Group 1's ``load_model(formatter=...)``.
    The model itself receives raw dataset text and applies that formatter.
    """
    if not isinstance(candidate, ModelCandidate):
        raise TypeError("candidate must be a ModelCandidate")
    if not callable(model_factory):
        raise TypeError("model_factory must be callable")
    if dataset is None:
        dataset = load_dataset(dataset_path if dataset_path is not None else DATASET_PATH)
    if not isinstance(dataset, EmbeddingDataset):
        raise TypeError("dataset must be an EmbeddingDataset")
    if not dataset.corpus:
        raise ValueError("dataset corpus is empty")
    if not dataset.queries:
        raise ValueError("dataset queries are empty")

    model = model_factory(formatter_for(candidate))
    if not isinstance(model, EmbeddingModel):
        raise TypeError("model_factory must return an EmbeddingModel")

    corpus = tuple(sorted(dataset.corpus, key=lambda item: item.passage_id))
    queries = tuple(sorted(dataset.queries, key=lambda item: item.query_id))

    raw_passages = model.encode([item.text for item in corpus], role="passage")
    raw_queries = model.encode([item.text for item in queries], role="query")
    passage_matrix = _validated_matrix(raw_passages, len(corpus), "passage")
    query_matrix = _validated_matrix(raw_queries, len(queries), "query")
    if passage_matrix.shape[1] != query_matrix.shape[1]:
        raise ValueError("query and passage embedding dimensions differ")

    passage_vectors = _l2_normalize(passage_matrix, "passage")
    query_vectors = _l2_normalize(query_matrix, "query")
    scores = _validated_scores(query_vectors @ passage_vectors.T)

    grades = grade_lookup(dataset)
    rankings: list[QueryRanking] = []
    for row, query in enumerate(queries):
        order = sorted(
            range(len(corpus)),
            key=lambda index: (-float(scores[row, index]), corpus[index].passage_id),
        )
        ranked = tuple(
            RankedPassage(
                query_id=query.query_id,
                passage_id=corpus[index].passage_id,
                score=float(scores[row, index]),
                relevance=grades.get((query.query_id, corpus[index].passage_id), 0),
                rank=position,
            )
            for position, index in enumerate(order, start=1)
        )
        _validate_ordering(ranked)
        rankings.append(QueryRanking(query_id=query.query_id, results=ranked))

    return RetrievalResult(
        model_id=candidate.model_id,
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        dataset_fingerprint=fingerprint_dataset(dataset),
        passage_embeddings=EmbeddingOutput(
            role="passage",
            model_id=candidate.model_id,
            row_count=passage_matrix.shape[0],
            dimensions=passage_matrix.shape[1],
        ),
        query_embeddings=EmbeddingOutput(
            role="query",
            model_id=candidate.model_id,
            row_count=query_matrix.shape[0],
            dimensions=query_matrix.shape[1],
        ),
        rankings=tuple(rankings),
    )
