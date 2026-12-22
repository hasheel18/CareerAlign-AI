"""Offline tests for the NumPy baseline and Phase 3 metric integration."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.embedding_evaluation.dataset import (  # noqa: E402
    CorpusPassage,
    EmbeddingDataset,
    RelevanceJudgment,
    RetrievalQuery,
    fingerprint_dataset,
)
from experiments.embedding_evaluation.metrics import METRIC_KEYS  # noqa: E402
from experiments.embedding_evaluation.models import CpuExecutionConfig  # noqa: E402
from experiments.embedding_evaluation.retrieval import run_retrieval  # noqa: E402
from experiments.vector_db_evaluation.baseline import NumpyExactBaseline  # noqa: E402
from experiments.vector_db_evaluation.filters import FieldCondition, MetadataFilter  # noqa: E402
from experiments.vector_db_evaluation.metrics import (  # noqa: E402
    evaluate_backend,
    filtered_dataset_view,
    parity_deltas,
)
from experiments.vector_db_evaluation.store import VectorHit  # noqa: E402
from experiments.vector_db_evaluation.vectors import (  # noqa: E402
    FROZEN_CANDIDATE,
    FrozenVectorSet,
    frozen_vectors_from_model,
)

TECHNICAL = "technical_skills"
WORK = "work_experience"
FILTER = MetadataFilter((FieldCondition("category", TECHNICAL),))


class _FakeModel:
    """Deterministic model whose passage scores increase with passage ID."""

    def __init__(self, passages: int, queries: int = 2) -> None:
        rows = []
        for index in range(1, passages + 1):
            value = index / (passages + 1)
            rows.append([value, math.sqrt(1.0 - value * value)])
        self._passage_rows = np.asarray(rows, dtype=float)
        self._query_rows = np.ones((queries, 2), dtype=float)
        self._query_rows[:, 1] = 0.0

    @property
    def candidate(self) -> Any:
        return FROZEN_CANDIDATE

    @property
    def execution(self) -> CpuExecutionConfig:
        return CpuExecutionConfig()

    def encode(self, texts: Any, *, role: str) -> np.ndarray:
        rows = self._passage_rows if role == "passage" else self._query_rows
        count = len(tuple(texts))
        return np.array(rows[:count], dtype=float, copy=True)


def _dataset() -> EmbeddingDataset:
    corpus = tuple(
        CorpusPassage(
            passage_id=f"EMB-P-{index + 1:03d}",
            source_profile_id="EMB-CV-001",
            category=TECHNICAL if index < 12 else WORK,
            text=f"passage {index + 1}",
        )
        for index in range(13)
    )
    queries = (
        RetrievalQuery("EMB-Q-001", TECHNICAL, "query one"),
        RetrievalQuery("EMB-Q-002", TECHNICAL, "query two"),
    )
    judgments = tuple(
        RelevanceJudgment("EMB-Q-001", f"EMB-P-{index + 1:03d}", grade)
        for index, grade in enumerate([2, 2, 1, 1] + [0] * 7 + [2, 2])
    ) + (RelevanceJudgment("EMB-Q-002", "EMB-P-013", 2),)
    return EmbeddingDataset(1, "embedding-retrieval-v1", 1, "en", corpus, queries, judgments)


def _vectors_and_dataset() -> tuple[FrozenVectorSet, EmbeddingDataset]:
    dataset = _dataset()
    return frozen_vectors_from_model(dataset, _FakeModel(13)), dataset


def _hits(passage_ids: list[str]) -> tuple[VectorHit, ...]:
    return tuple(
        VectorHit(passage_id, position, float(len(passage_ids) - position + 1))
        for position, passage_id in enumerate(passage_ids, start=1)
    )


TOP_K_IDS = [
    "EMB-P-005",
    "EMB-P-001",
    "EMB-P-006",
    "EMB-P-003",
    "EMB-P-004",
    "EMB-P-002",
    "EMB-P-007",
    "EMB-P-008",
    "EMB-P-009",
    "EMB-P-010",
]


def test_baseline_reproduces_phase3_exact_retrieval() -> None:
    vectors, dataset = _vectors_and_dataset()
    model = _FakeModel(13)
    baseline = NumpyExactBaseline(dataset)
    baseline.build(vectors)

    phase3 = run_retrieval(lambda _formatter: model, FROZEN_CANDIDATE, dataset=dataset)
    expected = next(item for item in phase3.rankings if item.query_id == "EMB-Q-001")
    actual = baseline.query("EMB-Q-001", 3)

    assert [item.item_id for item in actual] == [
        item.passage_id for item in expected.results[:3]
    ]
    assert [item.score for item in actual] == pytest.approx(
        [item.score for item in expected.results[:3]]
    )
    assert [item.rank for item in actual] == [1, 2, 3]
    assert baseline.retrieval_result().dataset_fingerprint == fingerprint_dataset(dataset)


def test_baseline_filtering_excludes_ineligible_passages() -> None:
    vectors, dataset = _vectors_and_dataset()
    baseline = NumpyExactBaseline(dataset)
    baseline.build(vectors)
    hits = baseline.query("EMB-Q-001", 3, filters=FILTER)

    assert [item.item_id for item in hits] == ["EMB-P-012", "EMB-P-011", "EMB-P-010"]
    assert [item.rank for item in hits] == [1, 2, 3]
    assert all(item.item_id != "EMB-P-013" for item in hits)


def test_filtered_metrics_use_full_eligible_denominators_and_real_top_k() -> None:
    vectors, dataset = _vectors_and_dataset()
    original_judgments = len(dataset.relevance_judgments)
    evaluation = evaluate_backend(
        vectors,
        dataset,
        {"EMB-Q-001": _hits(TOP_K_IDS)},
        "faiss-cpu",
        filters=FILTER,
    )
    view = filtered_dataset_view(dataset, FILTER)

    assert evaluation.dataset_fingerprint == fingerprint_dataset(view)
    assert len(dataset.corpus) == 13
    assert len(dataset.relevance_judgments) == original_judgments

    ideal = (
        3 / math.log2(2)
        + 3 / math.log2(3)
        + 3 / math.log2(4)
        + 1 / math.log2(5)
        + 1 / math.log2(6)
    )
    actual = (
        3 / math.log2(3)
        + 1 / math.log2(5)
        + 1 / math.log2(6)
        + 3 / math.log2(7)
    )
    macro = evaluation.macro

    assert macro.eligible_queries["ndcg_at_10"] == 1
    assert macro.means["ndcg_at_10"] == pytest.approx(actual / ideal)
    assert macro.eligible_queries["recall_at_10_relevant"] == 1
    assert macro.means["recall_at_5_relevant"] == pytest.approx(0.6)
    assert macro.means["recall_at_10_relevant"] == pytest.approx(0.8)
    assert macro.means["mrr_at_10_relevant"] == pytest.approx(0.5)
    assert macro.means["recall_at_5_strong"] == pytest.approx(1 / 3)
    assert macro.means["recall_at_10_strong"] == pytest.approx(2 / 3)
    assert macro.means["mrr_at_10_strong"] == pytest.approx(0.5)


def test_filtered_denominators_differ_from_full_corpus() -> None:
    vectors, dataset = _vectors_and_dataset()
    full_hits = _hits(TOP_K_IDS + ["EMB-P-011", "EMB-P-012", "EMB-P-013"])
    full = evaluate_backend(vectors, dataset, {"EMB-Q-001": full_hits}, "numpy-exact")
    filtered = evaluate_backend(
        vectors, dataset, {"EMB-Q-001": _hits(TOP_K_IDS)}, "faiss-cpu", filters=FILTER
    )

    assert full.macro.eligible_queries["recall_at_10_relevant"] == 1
    assert (
        full.per_query[0].relevant.recall_at_10.denominator
        == filtered.per_query[0].relevant.recall_at_10.denominator + 1
    )
    assert set(parity_deltas(full, filtered)) == set(METRIC_KEYS)


@pytest.mark.parametrize(
    ("hits", "message"),
    [
        (_hits(TOP_K_IDS[:9] + ["EMB-P-013"]), "not eligible"),
        (_hits(TOP_K_IDS[:9] + ["EMB-P-001"]), "duplicate hit ID"),
        (
            tuple(
                VectorHit(item_id, position + 1 if position == 1 else position, 1.0)
                for position, item_id in enumerate(TOP_K_IDS, start=1)
            ),
            "non-sequential",
        ),
        (
            _hits(TOP_K_IDS[:9]) + (VectorHit("EMB-P-010", 10, float("nan")),),
            "non-finite",
        ),
    ],
)
def test_backend_hit_validation(hits: tuple[VectorHit, ...], message: str) -> None:
    vectors, dataset = _vectors_and_dataset()
    with pytest.raises(ValueError, match=message):
        evaluate_backend(vectors, dataset, {"EMB-Q-001": hits}, "faiss-cpu", filters=FILTER)


def test_padding_requires_ten_actual_hits() -> None:
    vectors, dataset = _vectors_and_dataset()
    with pytest.raises(ValueError, match="at least 10 returned hits"):
        evaluate_backend(
            vectors,
            dataset,
            {"EMB-Q-001": _hits(TOP_K_IDS[:5])},
            "faiss-cpu",
            filters=FILTER,
        )


def test_all_eligible_returned_is_valid_with_fewer_than_ten_passages() -> None:
    corpus = tuple(
        CorpusPassage(
            passage_id=f"EMB-P-{index + 1:03d}",
            source_profile_id="EMB-CV-001",
            category=TECHNICAL,
            text=f"passage {index + 1}",
        )
        for index in range(2)
    )
    queries = (RetrievalQuery("EMB-Q-001", TECHNICAL, "query one"),)
    judgments = (
        RelevanceJudgment("EMB-Q-001", "EMB-P-001", 2),
        RelevanceJudgment("EMB-Q-001", "EMB-P-002", 1),
    )
    dataset = EmbeddingDataset(1, "embedding-retrieval-v1", 1, "en", corpus, queries, judgments)
    vectors = frozen_vectors_from_model(dataset, _FakeModel(2, queries=1))

    evaluation = evaluate_backend(
        vectors,
        dataset,
        {"EMB-Q-001": _hits(["EMB-P-001", "EMB-P-002"])},
        "numpy-exact",
        filters=MetadataFilter(),
    )
    assert evaluation.macro.means["ndcg_at_10"] == pytest.approx(1.0)
    assert evaluation.macro.means["recall_at_10_relevant"] == pytest.approx(1.0)
    assert evaluation.macro.eligible_queries["recall_at_10_relevant"] == 1


def test_zero_denominator_filtered_slice_is_ineligible() -> None:
    vectors, dataset = _vectors_and_dataset()
    evaluation = evaluate_backend(
        vectors,
        dataset,
        {"EMB-Q-002": _hits([f"EMB-P-{index + 1:03d}" for index in range(10)])},
        "faiss-cpu",
        filters=FILTER,
    )
    ndcg = evaluation.per_query[0].ndcg_at_10
    recall = evaluation.per_query[0].relevant.recall_at_10
    assert not ndcg.is_eligible and ndcg.value is None and ndcg.denominator == 0
    assert not recall.is_eligible and recall.value is None and recall.denominator == 0
