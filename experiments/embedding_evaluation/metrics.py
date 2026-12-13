"""Offline graded retrieval metrics for Phase 3B evaluation.

Metrics are computed from an existing ``RetrievalResult``; no model, tokenizer,
or network access is involved. Ineligible queries are reported explicitly with
a zero denominator and a ``None`` value, never silently scored as zero.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .dataset import EmbeddingDataset, fingerprint_dataset, load_dataset
from .retrieval import QueryRanking, RetrievalResult

METRIC_METHOD = "embedding-retrieval-metrics-v1"
NDCG_CUTOFF = 10
RECALL_CUTOFFS = (5, 10)
MRR_CUTOFF = 10
THRESHOLDS: tuple[tuple[int, str, str], ...] = (
    (1, ">=", "relevant"),
    (2, "==", "strong"),
)
METRIC_KEYS: tuple[str, ...] = (
    "ndcg_at_10",
    "recall_at_5_relevant",
    "recall_at_10_relevant",
    "mrr_at_10_relevant",
    "recall_at_5_strong",
    "recall_at_10_strong",
    "mrr_at_10_strong",
)

__all__ = [
    "METRIC_KEYS",
    "METRIC_METHOD",
    "EvaluationResult",
    "MacroSummary",
    "MetricValue",
    "QueryMetrics",
    "ThresholdMetricSet",
    "dcg_at_k",
    "evaluate_query",
    "evaluate_retrieval",
    "ideal_dcg_at_k",
    "ndcg_at_k",
    "summarize",
]


@dataclass(frozen=True)
class MetricValue:
    """One metric value, its eligibility, and its denominator."""

    value: float | None
    is_eligible: bool
    denominator: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "is_eligible": self.is_eligible,
            "denominator": self.denominator,
        }


@dataclass(frozen=True)
class ThresholdMetricSet:
    """Recall and MRR for one relevance threshold."""

    threshold: int
    operator: str
    label: str
    recall_at_5: MetricValue
    recall_at_10: MetricValue
    mrr_at_10: MetricValue

    def metric_value(self, key: str) -> MetricValue:
        return {
            "recall_at_5": self.recall_at_5,
            "recall_at_10": self.recall_at_10,
            "mrr_at_10": self.mrr_at_10,
        }[key]

    def as_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "operator": self.operator,
            "label": self.label,
            "recall_at_5": self.recall_at_5.as_dict(),
            "recall_at_10": self.recall_at_10.as_dict(),
            "mrr_at_10": self.mrr_at_10.as_dict(),
        }


@dataclass(frozen=True)
class QueryMetrics:
    """All metrics for one query, including its dataset category."""

    query_id: str
    category: str
    ndcg_at_10: MetricValue
    relevant: ThresholdMetricSet
    strong: ThresholdMetricSet

    def metric_value(self, key: str) -> MetricValue:
        if key == "ndcg_at_10":
            return self.ndcg_at_10
        parts = key.rsplit("_", 1)
        if len(parts) != 2:
            raise KeyError(f"unknown metric key: {key}")
        metric_name, group_label = parts
        group = {"relevant": self.relevant, "strong": self.strong}.get(group_label)
        if group is None:
            raise KeyError(f"unknown metric key: {key}")
        return group.metric_value(metric_name)

    def as_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "category": self.category,
            "ndcg_at_10": self.ndcg_at_10.as_dict(),
            "relevant": self.relevant.as_dict(),
            "strong": self.strong.as_dict(),
        }


@dataclass(frozen=True)
class MacroSummary:
    """Macro averages over eligible queries, with explicit denominators."""

    name: str
    total_queries: int
    eligible_queries: dict[str, int]
    means: dict[str, float | None]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "total_queries": self.total_queries,
            "eligible_queries": dict(self.eligible_queries),
            "means": dict(self.means),
        }


@dataclass(frozen=True)
class EvaluationResult:
    """Complete evaluation output with definitions and aggregation."""

    model_id: str
    dataset_fingerprint: str
    definitions: dict[str, Any]
    per_query: tuple[QueryMetrics, ...]
    macro: MacroSummary
    by_category: tuple[MacroSummary, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": METRIC_METHOD,
            "model_id": self.model_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "definitions": dict(self.definitions),
            "per_query": [item.as_dict() for item in self.per_query],
            "macro": self.macro.as_dict(),
            "by_category": [item.as_dict() for item in self.by_category],
        }


def _validated_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    return k


def _validated_grades(grades: Sequence[int], label: str) -> tuple[int, ...]:
    values = tuple(grades)
    if not values:
        raise ValueError(f"{label} has no ranked passages")
    if any(
        isinstance(grade, bool) or not isinstance(grade, int) or grade not in (0, 1, 2)
        for grade in values
    ):
        raise ValueError(f"{label} has an invalid relevance grade")
    return values


def _gain(grade: int) -> float:
    return float(2**grade - 1)


def dcg_at_k(grades: Sequence[int], k: int = NDCG_CUTOFF) -> float:
    """Return discounted cumulative gain for grades already in rank order."""
    values = _validated_grades(grades, "ranking")
    cutoff = _validated_k(k)
    return sum(
        _gain(grade) / math.log2(rank + 1)
        for rank, grade in enumerate(values[:cutoff], start=1)
    )


def ideal_dcg_at_k(grades: Sequence[int], k: int = NDCG_CUTOFF) -> float:
    """Return the ideal DCG from all available closed-world grades."""
    values = _validated_grades(grades, "ideal ranking")
    cutoff = _validated_k(k)
    return dcg_at_k(tuple(sorted(values, reverse=True)), cutoff)


def ndcg_at_k(grades: Sequence[int], k: int = NDCG_CUTOFF) -> MetricValue:
    """Return graded nDCG@k; a zero ideal DCG makes the query ineligible."""
    values = _validated_grades(grades, "ranking")
    cutoff = _validated_k(k)
    ideal = ideal_dcg_at_k(values, cutoff)
    if ideal <= 0:
        return MetricValue(value=None, is_eligible=False, denominator=ideal)
    return MetricValue(value=dcg_at_k(values, cutoff) / ideal, is_eligible=True, denominator=ideal)


def _matches(grade: int, threshold: int, operator: str) -> bool:
    if operator == ">=":
        return grade >= threshold
    if operator == "==":
        return grade == threshold
    raise ValueError(f"unsupported threshold operator: {operator}")


def _threshold_count(
    grades: Sequence[int], threshold: int, operator: str
) -> int:
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
        raise ValueError("threshold must be a non-negative integer")
    return sum(1 for grade in grades if _matches(grade, threshold, operator))


def recall_at_k(
    grades: Sequence[int],
    k: int,
    *,
    threshold: int,
    operator: str,
) -> MetricValue:
    """Return retrieved relevant passages divided by all such passages."""
    values = _validated_grades(grades, "ranking")
    cutoff = _validated_k(k)
    denominator = _threshold_count(values, threshold, operator)
    if denominator == 0:
        return MetricValue(value=None, is_eligible=False, denominator=0)
    retrieved = _threshold_count(values[:cutoff], threshold, operator)
    return MetricValue(value=retrieved / denominator, is_eligible=True, denominator=denominator)


def mrr_at_k(
    grades: Sequence[int],
    k: int,
    *,
    threshold: int,
    operator: str,
) -> MetricValue:
    """Return the reciprocal rank of the first matching passage within k."""
    values = _validated_grades(grades, "ranking")
    cutoff = _validated_k(k)
    denominator = _threshold_count(values, threshold, operator)
    if denominator == 0:
        return MetricValue(value=None, is_eligible=False, denominator=0)
    for rank, grade in enumerate(values[:cutoff], start=1):
        if _matches(grade, threshold, operator):
            return MetricValue(value=1.0 / rank, is_eligible=True, denominator=denominator)
    return MetricValue(value=0.0, is_eligible=True, denominator=denominator)


def _threshold_metrics(grades: Sequence[int], threshold: int, operator: str, label: str) -> ThresholdMetricSet:
    return ThresholdMetricSet(
        threshold=threshold,
        operator=operator,
        label=label,
        recall_at_5=recall_at_k(grades, 5, threshold=threshold, operator=operator),
        recall_at_10=recall_at_k(grades, 10, threshold=threshold, operator=operator),
        mrr_at_10=mrr_at_k(grades, 10, threshold=threshold, operator=operator),
    )


def evaluate_query(ranking: QueryRanking, category: str = "unclassified") -> QueryMetrics:
    """Compute all metrics for one ranking using its closed-world grades."""
    if not isinstance(ranking, QueryRanking):
        raise TypeError("ranking must be a QueryRanking")
    if not isinstance(category, str) or not category.strip():
        raise ValueError("category must be a non-empty string")
    for position, item in enumerate(ranking.results, start=1):
        if item.rank != position:
            raise ValueError(f"ranking {ranking.query_id} has non-sequential ranks")
        if not math.isfinite(item.score):
            raise ValueError(f"ranking {ranking.query_id} has a non-finite score")
    passage_ids = [item.passage_id for item in ranking.results]
    if len(set(passage_ids)) != len(passage_ids):
        raise ValueError(f"ranking {ranking.query_id} has duplicate passage IDs")

    grades = tuple(item.relevance for item in ranking.results)
    return QueryMetrics(
        query_id=ranking.query_id,
        category=category,
        ndcg_at_10=ndcg_at_k(grades, NDCG_CUTOFF),
        relevant=_threshold_metrics(grades, 1, ">=", "relevant"),
        strong=_threshold_metrics(grades, 2, "==", "strong"),
    )


def _key_to_metric(metrics: QueryMetrics, key: str) -> MetricValue:
    try:
        return metrics.metric_value(key)
    except KeyError as exc:
        raise ValueError(f"unknown metric key: {key}") from exc


def summarize(metrics: Sequence[QueryMetrics], name: str = "macro") -> MacroSummary:
    """Macro-average each metric over the queries eligible for it."""
    items = tuple(metrics)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    eligible: dict[str, int] = {}
    means: dict[str, float | None] = {}
    for key in METRIC_KEYS:
        values = [
            value.value
            for item in items
            if (value := _key_to_metric(item, key)).is_eligible and value.value is not None
        ]
        eligible[key] = len(values)
        means[key] = sum(values) / len(values) if values else None
    return MacroSummary(name=name, total_queries=len(items), eligible_queries=eligible, means=means)


def _definitions() -> dict[str, Any]:
    return {
        "method": METRIC_METHOD,
        "ndcg": {
            "cutoff": NDCG_CUTOFF,
            "gain": "2**grade - 1",
            "discount": "log2(rank + 1)",
            "ideal": "sort all closed-world grades descending, take top k",
        },
        "recall": {
            "cutoffs": list(RECALL_CUTOFFS),
            "denominator": "count of passages meeting the threshold in the full ranking",
        },
        "mrr": {
            "cutoff": MRR_CUTOFF,
            "value": "1 / rank of the first matching passage, else 0 when eligible",
        },
        "thresholds": [
            {"threshold": threshold, "operator": operator, "label": label}
            for threshold, operator, label in THRESHOLDS
        ],
        "aggregation": "unweighted macro mean over eligible queries; None when none eligible",
    }


def evaluate_retrieval(
    result: RetrievalResult,
    *,
    dataset: EmbeddingDataset | None = None,
) -> EvaluationResult:
    """Evaluate a retrieval result and aggregate by macro and dataset category."""
    if not isinstance(result, RetrievalResult):
        raise TypeError("result must be a RetrievalResult")
    source = load_dataset() if dataset is None else dataset
    if not isinstance(source, EmbeddingDataset):
        raise TypeError("dataset must be an EmbeddingDataset")
    if fingerprint_dataset(source) != result.dataset_fingerprint:
        raise ValueError("dataset fingerprint does not match the retrieval result")

    categories = {item.query_id: item.category for item in source.queries}
    per_query = tuple(
        evaluate_query(ranking, categories.get(ranking.query_id, "unclassified"))
        for ranking in result.rankings
    )
    macro = summarize(per_query, "macro")

    grouped: dict[str, list[QueryMetrics]] = {}
    for item in per_query:
        grouped.setdefault(item.category, []).append(item)
    by_category = tuple(
        summarize(group, category) for category, group in sorted(grouped.items())
    )

    return EvaluationResult(
        model_id=result.model_id,
        dataset_fingerprint=result.dataset_fingerprint,
        definitions=_definitions(),
        per_query=per_query,
        macro=macro,
        by_category=by_category,
    )
