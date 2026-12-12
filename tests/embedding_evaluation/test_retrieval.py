"""Offline tests for the Phase 3B exact NumPy retrieval pipeline.

Fake embedding models are used throughout: no weights are loaded, no tokenizer
runs, and no real inference or network access occurs.
"""

from __future__ import annotations

import json
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.embedding_evaluation.dataset import (  # noqa: E402
    CorpusPassage,
    EmbeddingDataset,
    RelevanceJudgment,
    RetrievalQuery,
    fingerprint_dataset,
    load_dataset,
)
from experiments.embedding_evaluation.models import (  # noqa: E402
    CANDIDATE_MODELS,
    CpuExecutionConfig,
    ModelCandidate,
)
from experiments.embedding_evaluation.retrieval import (  # noqa: E402
    _validated_scores,
    grade_for,
    grade_lookup,
    run_retrieval,
)


def _dataset(
    corpus_texts: list[str],
    query_texts: list[str],
    judgments: list[tuple[str, str, int]] | None = None,
    *,
    passage_ids: list[str] | None = None,
) -> EmbeddingDataset:
    ids = passage_ids or [f"EMB-P-{index + 1:03d}" for index in range(len(corpus_texts))]
    return EmbeddingDataset(
        schema_version=1,
        dataset_id="embedding-retrieval-v1",
        version=1,
        language="en",
        corpus=tuple(
            CorpusPassage(
                passage_id=item_id,
                source_profile_id="EMB-CV-001",
                category="technical_skills",
                text=text,
            )
            for item_id, text in zip(ids, corpus_texts)
        ),
        queries=tuple(
            RetrievalQuery(
                query_id=f"EMB-Q-{index + 1:03d}",
                category="technical_skills",
                text=text,
            )
            for index, text in enumerate(query_texts)
        ),
        relevance_judgments=tuple(
            RelevanceJudgment(query_id=query_id, passage_id=passage_id, relevance=grade)
            for query_id, passage_id, grade in (judgments or [])
        ),
    )


class _FakeModel:
    """Fake EmbeddingModel that applies an injected formatter, like Group 1."""

    def __init__(
        self,
        vectors: dict[str, np.ndarray],
        formatter: Any = None,
    ) -> None:
        self._vectors = vectors
        self._formatter = formatter or (lambda text, role: text)
        self.calls: list[tuple[tuple[str, ...], str]] = []

    @property
    def candidate(self) -> ModelCandidate:
        return CANDIDATE_MODELS[0]

    @property
    def execution(self) -> CpuExecutionConfig:
        return CpuExecutionConfig()

    def encode(self, texts: Any, *, role: str) -> np.ndarray:
        prepared = tuple(self._formatter(text, role) for text in texts)
        self.calls.append((prepared, role))
        return self._vectors[role]


def _factory(vectors: dict[str, np.ndarray], captured: dict[str, Any] | None = None):
    def factory(formatter: Any) -> _FakeModel:
        model = _FakeModel(vectors, formatter)
        if captured is not None:
            captured["formatter"] = formatter
            captured["model"] = model
        return model

    return factory


def _manual_dataset() -> EmbeddingDataset:
    return _dataset(
        ["passage one", "passage two", "passage three"],
        ["query one", "query two"],
        [("EMB-Q-001", "EMB-P-001", 2), ("EMB-Q-001", "EMB-P-003", 0)],
    )


def _manual_vectors() -> dict[str, np.ndarray]:
    return {
        "passage": np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        "query": np.array([[1.0, 0.0], [0.0, 1.0]]),
    }


def test_dataset_integration_encodes_all_rows_and_records_fingerprint() -> None:
    dataset = load_dataset()
    vectors = {"passage": np.ones((120, 3)), "query": np.ones((40, 3))}
    captured: dict[str, Any] = {}

    result = run_retrieval(
        _factory(vectors, captured),
        CANDIDATE_MODELS[0],
        dataset=dataset,
    )

    assert result.dataset_fingerprint == fingerprint_dataset(dataset)
    assert result.dataset_id == dataset.dataset_id
    assert result.dataset_version == dataset.version
    assert result.passage_embeddings.row_count == 120
    assert result.query_embeddings.row_count == 40
    assert result.passage_embeddings.dimensions == 3
    assert len(result.rankings) == 40
    assert all(len(item.results) == 120 for item in result.rankings)

    calls = captured["model"].calls
    assert [role for _, role in calls] == ["passage", "query"]
    assert len(calls[0][0]) == 120
    assert len(calls[1][0]) == 40
    assert calls[0][0][0] == dataset.corpus[0].text


def test_group2_formatter_is_injected_for_both_roles() -> None:
    captured: dict[str, Any] = {}
    result = run_retrieval(
        _factory(_manual_vectors(), captured),
        CANDIDATE_MODELS[1],  # E5
        dataset=_manual_dataset(),
    )

    passages, query = captured["model"].calls
    assert passages[1] == "passage"
    assert query[1] == "query"
    assert passages[0][0].startswith("passage: ")
    assert query[0][0].startswith("query: ")
    assert captured["formatter"]("text", "passage") == "passage: text"
    assert result.model_id == CANDIDATE_MODELS[1].model_id


def test_cosine_similarity_and_ranking_are_manually_correct() -> None:
    result = run_retrieval(
        _factory(_manual_vectors()),
        CANDIDATE_MODELS[0],
        dataset=_manual_dataset(),
    )

    first = result.rankings[0]
    second = result.rankings[1]
    assert [item.passage_id for item in first.results] == [
        "EMB-P-001",
        "EMB-P-003",
        "EMB-P-002",
    ]
    assert [item.passage_id for item in second.results] == [
        "EMB-P-002",
        "EMB-P-003",
        "EMB-P-001",
    ]
    assert first.results[0].score == pytest.approx(1.0)
    assert first.results[1].score == pytest.approx(2**-0.5)
    assert first.results[2].score == pytest.approx(0.0)
    assert [item.rank for item in first.results] == [1, 2, 3]


def test_closed_world_relevance_lookup() -> None:
    dataset = _manual_dataset()
    result = run_retrieval(_factory(_manual_vectors()), CANDIDATE_MODELS[0], dataset=dataset)

    first = result.rankings[0]
    grades = {item.passage_id: item.relevance for item in first.results}
    assert grades == {"EMB-P-001": 2, "EMB-P-003": 0, "EMB-P-002": 0}
    assert grade_for(dataset, "EMB-Q-001", "EMB-P-001") == 2
    assert grade_for(dataset, "EMB-Q-002", "EMB-P-001") == 0
    assert set(grade_lookup(dataset)) == {
        ("EMB-Q-001", "EMB-P-001"),
        ("EMB-Q-001", "EMB-P-003"),
    }


def test_l2_normalization_is_applied_before_cosine() -> None:
    dataset = _dataset(["a", "b"], ["q"])
    vectors = {
        "passage": np.array([[3.0, 4.0], [0.0, 2.0]]),
        "query": np.array([[1.0, 0.0]]),
    }
    result = run_retrieval(_factory(vectors), CANDIDATE_MODELS[0], dataset=dataset)

    scores = [item.score for item in result.rankings[0].results]
    assert scores == pytest.approx([0.6, 0.0])


def test_tie_break_uses_ascending_passage_id() -> None:
    dataset = _dataset(
        ["a", "b", "c"],
        ["q"],
        passage_ids=["EMB-P-003", "EMB-P-002", "EMB-P-001"],
    )
    vectors = {
        "passage": np.ones((3, 2)),
        "query": np.array([[1.0, 0.0]]),
    }
    result = run_retrieval(_factory(vectors), CANDIDATE_MODELS[0], dataset=dataset)

    ranked = result.rankings[0].results
    assert [item.passage_id for item in ranked] == [
        "EMB-P-001",
        "EMB-P-002",
        "EMB-P-003",
    ]
    assert [item.score for item in ranked] == pytest.approx([2**-0.5] * 3)


def test_repeated_runs_are_deterministic() -> None:
    dataset = _manual_dataset()
    first = run_retrieval(_factory(_manual_vectors()), CANDIDATE_MODELS[0], dataset=dataset)
    second = run_retrieval(_factory(_manual_vectors()), CANDIDATE_MODELS[0], dataset=dataset)
    assert first.as_dict() == second.as_dict()


def test_result_structures_are_immutable_and_json_friendly() -> None:
    result = run_retrieval(
        _factory(_manual_vectors()),
        CANDIDATE_MODELS[0],
        dataset=_manual_dataset(),
    )
    payload = json.loads(json.dumps(result.as_dict()))
    assert payload["rankings"][0]["results"][0]["rank"] == 1

    with pytest.raises(FrozenInstanceError):
        result.rankings[0].results[0].score = 0.0  # type: ignore[misc]
    assert len(result.rankings[0].top(1)) == 1
    with pytest.raises(ValueError, match="k must"):
        result.rankings[0].top(0)


@pytest.mark.parametrize("role", ["passage", "query"])
def test_rejects_zero_norm_embedding(role: str) -> None:
    vectors = {
        "passage": np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        "query": np.array([[1.0, 0.0], [0.0, 1.0]]),
    }
    vectors[role][0] = 0.0
    with pytest.raises(ValueError, match="zero-norm"):
        run_retrieval(_factory(vectors), CANDIDATE_MODELS[0], dataset=_manual_dataset())


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("role", ["passage", "query"])
def test_rejects_nan_and_infinite_embeddings(invalid: float, role: str) -> None:
    vectors = {
        "passage": np.ones((3, 2)),
        "query": np.ones((2, 2)),
    }
    vectors[role][0, 0] = invalid
    with pytest.raises(ValueError, match="NaN or infinite"):
        run_retrieval(_factory(vectors), CANDIDATE_MODELS[0], dataset=_manual_dataset())


def test_rejects_dimension_mismatch() -> None:
    vectors = {"passage": np.ones((3, 2)), "query": np.ones((2, 3))}
    with pytest.raises(ValueError, match="dimensions differ"):
        run_retrieval(_factory(vectors), CANDIDATE_MODELS[0], dataset=_manual_dataset())


@pytest.mark.parametrize(
    "passage_rows,query_rows",
    [(2, 2), (3, 3), (4, 2), (3, 1)],
)
def test_rejects_wrong_embedding_row_counts(passage_rows: int, query_rows: int) -> None:
    vectors = {"passage": np.ones((passage_rows, 2)), "query": np.ones((query_rows, 2))}
    with pytest.raises(ValueError, match="row count"):
        run_retrieval(_factory(vectors), CANDIDATE_MODELS[0], dataset=_manual_dataset())


@pytest.mark.parametrize(
    "raw",
    [
        np.array([1.0, 2.0, 3.0]),
        np.array([["a", "b"], ["c", "d"], ["e", "f"]]),
        np.zeros((3, 0)),
        [[1.0, 2.0], [3.0]],
    ],
)
def test_rejects_malformed_embedding_output(raw: Any) -> None:
    vectors = {"passage": raw, "query": np.ones((2, 2))}
    with pytest.raises(ValueError):
        run_retrieval(_factory(vectors), CANDIDATE_MODELS[0], dataset=_manual_dataset())


@pytest.mark.parametrize(
    "scores",
    [
        np.array([[1.5]]),
        np.array([[-1.5]]),
        np.array([[np.nan]]),
    ],
)
def test_score_validation_rejects_invalid_values(scores: np.ndarray) -> None:
    with pytest.raises(ValueError):
        _validated_scores(scores)


def test_rejects_empty_dataset_and_invalid_arguments() -> None:
    empty_corpus = replace(_manual_dataset(), corpus=())
    empty_queries = replace(_manual_dataset(), queries=())
    with pytest.raises(ValueError, match="corpus is empty"):
        run_retrieval(_factory(_manual_vectors()), CANDIDATE_MODELS[0], dataset=empty_corpus)
    with pytest.raises(ValueError, match="queries are empty"):
        run_retrieval(_factory(_manual_vectors()), CANDIDATE_MODELS[0], dataset=empty_queries)
    with pytest.raises(TypeError, match="candidate must be a ModelCandidate"):
        run_retrieval(_factory(_manual_vectors()), "not a candidate")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="model_factory must be callable"):
        run_retrieval("not a factory", CANDIDATE_MODELS[0])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must return an EmbeddingModel"):
        run_retrieval(lambda formatter: object(), CANDIDATE_MODELS[0], dataset=_manual_dataset())


def test_grade_lookup_rejects_non_dataset() -> None:
    with pytest.raises(TypeError, match="dataset must be an EmbeddingDataset"):
        grade_lookup("not a dataset")  # type: ignore[arg-type]


def test_all_ranked_scores_are_within_the_expected_range() -> None:
    result = run_retrieval(
        _factory(_manual_vectors()),
        CANDIDATE_MODELS[0],
        dataset=_manual_dataset(),
    )
    scores = [item.score for ranking in result.rankings for item in ranking.results]
    assert all(-1.0 <= score <= 1.0 for score in scores)
