"""Offline tests for Phase 3B graded retrieval metrics.

All fixtures are synthetic rankings and datasets; no model, tokenizer, or
network access is involved.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.embedding_evaluation.dataset import (  # noqa: E402
    EmbeddingDataset,
    RetrievalQuery,
    fingerprint_dataset,
)
from experiments.embedding_evaluation.metrics import (  # noqa: E402
    METRIC_KEYS,
    dcg_at_k,
    evaluate_query,
    evaluate_retrieval,
    ideal_dcg_at_k,
    ndcg_at_k,
    summarize,
)
from experiments.embedding_evaluation.retrieval import (  # noqa: E402
    EmbeddingOutput,
    QueryRanking,
    RankedPassage,
    RetrievalResult,
)


def _ranking(query_id: str, grades: list[int], scores: list[float] | None = None) -> QueryRanking:
    values = scores if scores is not None else [float(len(grades) - index) for index in range(len(grades))]
    return QueryRanking(
        query_id=query_id,
        results=tuple(
            RankedPassage(
                query_id=query_id,
                passage_id=f"EMB-P-{index + 1:03d}",
                score=values[index],
                relevance=grade,
                rank=index + 1,
            )
            for index, grade in enumerate(grades)
        ),
    )


def _dataset(queries: list[tuple[str, str]]) -> EmbeddingDataset:
    return EmbeddingDataset(
        schema_version=1,
        dataset_id="embedding-retrieval-v1",
        version=1,
        language="en",
        corpus=(),
        queries=tuple(
            RetrievalQuery(query_id=query_id, category=category, text="query text")
            for query_id, category in queries
        ),
        relevance_judgments=(),
    )


def _result(dataset: EmbeddingDataset, rankings: list[QueryRanking]) -> RetrievalResult:
    passage_output = EmbeddingOutput(
        role="passage", model_id="synthetic-model", row_count=1, dimensions=2
    )
    return RetrievalResult(
        model_id="synthetic-model",
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        dataset_fingerprint=fingerprint_dataset(dataset),
        passage_embeddings=passage_output,
        query_embeddings=replace(passage_output, role="query"),
        rankings=tuple(rankings),
    )


def test_dcg_manual_example() -> None:
    expected = 3 / math.log2(2) + 1 / math.log2(3)
    assert dcg_at_k([2, 1, 0]) == pytest.approx(expected)


def test_ideal_dcg_sorts_grades_descending() -> None:
    assert ideal_dcg_at_k([1, 2, 0]) == pytest.approx(dcg_at_k([2, 1, 0]))
    assert ideal_dcg_at_k([0, 0]) == 0.0


def test_ndcg_perfect_ranking_is_one() -> None:
    value = ndcg_at_k([2, 2, 1, 0])
    assert value.is_eligible
    assert value.value == pytest.approx(1.0)
    assert value.denominator > 0


def test_ndcg_imperfect_ranking_is_manually_correct() -> None:
    actual = dcg_at_k([1, 2])
    ideal = dcg_at_k([2, 1])
    value = ndcg_at_k([1, 2])
    assert value.value == pytest.approx(actual / ideal)
    assert 0.0 < value.value < 1.0


def test_ndcg_zero_ideal_dcg_is_ineligible_not_zero() -> None:
    value = ndcg_at_k([0, 0, 0])
    assert not value.is_eligible
    assert value.value is None
    assert value.denominator == 0.0


def test_ndcg_respects_the_ten_item_cutoff() -> None:
    grades = [0] * 11
    grades[10] = 2
    value = ndcg_at_k(grades)
    assert value.is_eligible
    assert value.value == pytest.approx(0.0)
    assert value.denominator == pytest.approx(3.0)


def test_recall_at_5_and_10_for_relevant_threshold() -> None:
    grades = [2, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    query = evaluate_query(_ranking("EMB-Q-001", grades), "technical_skills")

    assert query.relevant.threshold == 1
    assert query.relevant.operator == ">="
    assert query.relevant.recall_at_5.value == pytest.approx(2 / 3)
    assert query.relevant.recall_at_10.value == pytest.approx(1.0)
    assert query.relevant.recall_at_10.denominator == 3


def test_recall_for_strong_threshold_uses_grade_two_only() -> None:
    grades = [2, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    query = evaluate_query(_ranking("EMB-Q-001", grades), "technical_skills")

    assert query.strong.threshold == 2
    assert query.strong.operator == "=="
    assert query.strong.recall_at_5.value == pytest.approx(1.0)
    assert query.strong.recall_at_10.value == pytest.approx(1.0)
    assert query.strong.recall_at_10.denominator == 1


def test_recall_zero_denominator_is_ineligible() -> None:
    query = evaluate_query(_ranking("EMB-Q-001", [0, 0, 0]), "technical_skills")
    for metric in (query.relevant.recall_at_5, query.strong.recall_at_10):
        assert not metric.is_eligible
        assert metric.value is None
        assert metric.denominator == 0


def test_mrr_reciprocal_rank_and_both_thresholds() -> None:
    query = evaluate_query(_ranking("EMB-Q-001", [0, 0, 2, 0]), "technical_skills")
    assert query.relevant.mrr_at_10.value == pytest.approx(1 / 3)
    assert query.strong.mrr_at_10.value == pytest.approx(1 / 3)

    first = evaluate_query(_ranking("EMB-Q-001", [1, 0]), "technical_skills")
    assert first.relevant.mrr_at_10.value == pytest.approx(1.0)
    assert first.strong.mrr_at_10.value is None
    assert not first.strong.mrr_at_10.is_eligible


def test_mrr_no_hit_within_cutoff_is_zero_but_eligible() -> None:
    grades = [0] * 11
    grades[10] = 2
    query = evaluate_query(_ranking("EMB-Q-001", grades), "technical_skills")
    assert query.relevant.mrr_at_10.value == pytest.approx(0.0)
    assert query.relevant.mrr_at_10.denominator == 1
    assert query.relevant.mrr_at_10.is_eligible


def test_macro_averages_only_eligible_queries() -> None:
    dataset = _dataset(
        [("EMB-Q-001", "technical_skills"), ("EMB-Q-002", "work_experience")]
    )
    result = _result(
        dataset,
        [
            _ranking("EMB-Q-001", [2, 1, 0]),
            _ranking("EMB-Q-002", [0, 0, 0]),
        ],
    )

    evaluation = evaluate_retrieval(result, dataset=dataset)
    assert evaluation.macro.total_queries == 2
    assert evaluation.macro.eligible_queries["ndcg_at_10"] == 1
    assert evaluation.macro.eligible_queries["recall_at_5_relevant"] == 1
    assert evaluation.macro.means["ndcg_at_10"] == pytest.approx(
        evaluation.per_query[0].ndcg_at_10.value
    )
    assert evaluation.macro.means["recall_at_5_strong"] == pytest.approx(
        evaluation.per_query[0].strong.recall_at_5.value
    )


def test_macro_with_no_eligible_queries_returns_none() -> None:
    evaluation = summarize([evaluate_query(_ranking("EMB-Q-001", [0, 0]))])
    assert evaluation.total_queries == 1
    assert all(value is None for value in evaluation.means.values())
    assert all(count == 0 for count in evaluation.eligible_queries.values())


def test_category_aggregation_uses_existing_dataset_categories() -> None:
    dataset = _dataset(
        [
            ("EMB-Q-001", "technical_skills"),
            ("EMB-Q-002", "technical_skills"),
            ("EMB-Q-003", "work_experience"),
        ]
    )
    result = _result(
        dataset,
        [
            _ranking("EMB-Q-001", [2, 1, 0]),
            _ranking("EMB-Q-002", [1, 2, 0]),
            _ranking("EMB-Q-003", [0, 0, 2]),
        ],
    )
    evaluation = evaluate_retrieval(result, dataset=dataset)

    assert [item.name for item in evaluation.by_category] == [
        "technical_skills",
        "work_experience",
    ]
    assert evaluation.by_category[0].total_queries == 2
    assert evaluation.by_category[1].total_queries == 1
    assert evaluation.by_category[1].means["recall_at_10_strong"] == pytest.approx(1.0)


def test_unknown_query_category_is_explicit() -> None:
    dataset = _dataset([("EMB-Q-001", "technical_skills")])
    result = _result(dataset, [_ranking("EMB-Q-999", [2, 0])])
    evaluation = evaluate_retrieval(result, dataset=dataset)
    assert evaluation.per_query[0].category == "unclassified"
    assert evaluation.by_category[0].name == "unclassified"


def test_fingerprint_mismatch_is_rejected() -> None:
    dataset = _dataset([("EMB-Q-001", "technical_skills")])
    result = _result(dataset, [_ranking("EMB-Q-001", [2, 0])])
    mismatched = replace(result, dataset_fingerprint="emb-mismatch")
    with pytest.raises(ValueError, match="fingerprint does not match"):
        evaluate_retrieval(mismatched, dataset=dataset)


def test_empty_rankings_produce_empty_aggregates() -> None:
    dataset = _dataset([])
    evaluation = evaluate_retrieval(_result(dataset, []), dataset=dataset)
    assert evaluation.per_query == ()
    assert evaluation.macro.total_queries == 0
    assert evaluation.by_category == ()
    assert all(value is None for value in evaluation.macro.means.values())


@pytest.mark.parametrize(
    "ranking",
    [
        QueryRanking("EMB-Q-001", ()),
        _ranking("EMB-Q-001", [3]),
        _ranking("EMB-Q-001", [-1]),
        _ranking("EMB-Q-001", [True]),
        _ranking("EMB-Q-001", [1.0]),
    ],
)
def test_invalid_grades_are_rejected(ranking: QueryRanking) -> None:
    with pytest.raises(ValueError):
        evaluate_query(ranking, "technical_skills")


def test_invalid_rankings_are_rejected() -> None:
    good = _ranking("EMB-Q-001", [2, 1])
    broken_rank = QueryRanking(
        "EMB-Q-001",
        (replace(good.results[0], rank=2), good.results[1]),
    )
    duplicate = QueryRanking(
        "EMB-Q-001",
        (replace(good.results[0], passage_id="EMB-P-002"), good.results[1]),
    )
    non_finite = QueryRanking(
        "EMB-Q-001",
        (replace(good.results[0], score=math.nan), good.results[1]),
    )
    for ranking in (broken_rank, duplicate, non_finite):
        with pytest.raises(ValueError):
            evaluate_query(ranking, "technical_skills")
    with pytest.raises(TypeError, match="QueryRanking"):
        evaluate_query("not a ranking")  # type: ignore[arg-type]


def test_invalid_k_and_operator_are_rejected() -> None:
    with pytest.raises(ValueError):
        dcg_at_k([2, 1], 0)
    from experiments.embedding_evaluation.metrics import recall_at_k

    with pytest.raises(ValueError, match="operator"):
        recall_at_k([2, 1], 5, threshold=1, operator=">")


def test_invalid_evaluation_inputs_are_rejected() -> None:
    dataset = _dataset([("EMB-Q-001", "technical_skills")])
    with pytest.raises(TypeError, match="RetrievalResult"):
        evaluate_retrieval("not a result")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="EmbeddingDataset"):
        evaluate_retrieval(_result(dataset, [_ranking("EMB-Q-001", [2])]), dataset="bad")  # type: ignore[arg-type]


def test_results_are_deterministic_and_json_friendly() -> None:
    dataset = _dataset([("EMB-Q-001", "technical_skills")])
    result = _result(dataset, [_ranking("EMB-Q-001", [2, 1, 0])])
    first = evaluate_retrieval(result, dataset=dataset)
    second = evaluate_retrieval(result, dataset=dataset)
    assert first.as_dict() == second.as_dict()
    assert json.loads(json.dumps(first.as_dict()))["definitions"]["method"].startswith(
        "embedding-retrieval-metrics"
    )
    assert set(first.macro.means) == set(METRIC_KEYS)


def test_result_structures_are_immutable() -> None:
    metric = ndcg_at_k([2, 1])
    with pytest.raises(FrozenInstanceError):
        metric.value = 0.0  # type: ignore[misc]
    query = evaluate_query(_ranking("EMB-Q-001", [2, 0]), "technical_skills")
    with pytest.raises(FrozenInstanceError):
        query.category = "changed"  # type: ignore[misc]
