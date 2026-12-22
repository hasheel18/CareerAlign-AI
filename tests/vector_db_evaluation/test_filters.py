"""Offline tests for metadata filtering and in-memory filtered dataset views."""

from __future__ import annotations

import sys
from pathlib import Path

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
from experiments.vector_db_evaluation.filters import FieldCondition, MetadataFilter  # noqa: E402
from experiments.vector_db_evaluation.metrics import filtered_dataset_view  # noqa: E402
from experiments.vector_db_evaluation.vectors import (  # noqa: E402
    FROZEN_ENCODER,
    FrozenVectorSet,
    PassageMetadata,
)


def _dataset() -> EmbeddingDataset:
    corpus = tuple(
        CorpusPassage(
            passage_id=f"EMB-P-{index + 1:03d}",
            source_profile_id="EMB-CV-001" if index < 2 else "EMB-CV-002",
            category="technical_skills" if index < 2 else "work_experience",
            text=f"passage {index + 1}",
        )
        for index in range(4)
    )
    queries = (RetrievalQuery("EMB-Q-001", "technical_skills", "query one"),)
    judgments = (
        RelevanceJudgment("EMB-Q-001", "EMB-P-001", 2),
        RelevanceJudgment("EMB-Q-001", "EMB-P-003", 1),
    )
    return EmbeddingDataset(1, "embedding-retrieval-v1", 1, "en", corpus, queries, judgments)


def _vectors(dataset: EmbeddingDataset) -> FrozenVectorSet:
    return FrozenVectorSet(
        encoder=FROZEN_ENCODER,
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        dataset_fingerprint=fingerprint_dataset(dataset),
        passage_ids=tuple(item.passage_id for item in dataset.corpus),
        query_ids=tuple(item.query_id for item in dataset.queries),
        passage_vectors=np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float),
        query_vectors=np.array([[1, 0]], dtype=float),
        passage_metadata=tuple(
            PassageMetadata(
                source_profile_id=item.source_profile_id,
                category=item.category,
                text=item.text,
            )
            for item in dataset.corpus
        ),
    )


def test_empty_filter_selects_every_passage() -> None:
    dataset = _dataset()
    vectors = _vectors(dataset)
    assert MetadataFilter().eligible_ids(vectors) == frozenset(
        item.passage_id for item in dataset.corpus
    )


def test_field_condition_selects_expected_ids_from_vectors_and_corpus() -> None:
    dataset = _dataset()
    vectors = _vectors(dataset)
    filters = MetadataFilter((FieldCondition("category", "technical_skills"),))
    expected = frozenset({"EMB-P-001", "EMB-P-002"})
    assert filters.eligible_ids(vectors) == expected
    assert filters.eligible_ids_from_corpus(dataset.corpus) == expected


def test_source_profile_condition_and_conjunction() -> None:
    dataset = _dataset()
    filters = MetadataFilter((FieldCondition("source_profile_id", "EMB-CV-002"),))
    assert filters.eligible_ids_from_corpus(dataset.corpus) == frozenset(
        {"EMB-P-003", "EMB-P-004"}
    )
    conjunction = MetadataFilter(
        (
            FieldCondition("category", "work_experience"),
            FieldCondition("source_profile_id", "EMB-CV-001"),
        )
    )
    assert conjunction.eligible_ids_from_corpus(dataset.corpus) == frozenset()


def test_filter_validation_rejects_text_field_and_bad_values() -> None:
    with pytest.raises(ValueError, match="filter field"):
        FieldCondition("text", "passage one")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty string"):
        FieldCondition("category", "")
    with pytest.raises(ValueError, match="duplicate filter field"):
        MetadataFilter(
            (FieldCondition("category", "technical_skills"), FieldCondition("category", "x"))
        )


def test_filtered_dataset_view_preserves_original_and_original_judgments() -> None:
    dataset = _dataset()
    original_fingerprint = fingerprint_dataset(dataset)
    filters = MetadataFilter((FieldCondition("category", "technical_skills"),))
    view = filtered_dataset_view(dataset, filters)

    assert [item.passage_id for item in view.corpus] == ["EMB-P-001", "EMB-P-002"]
    assert [item.query_id for item in view.queries] == ["EMB-Q-001"]
    assert len(view.relevance_judgments) == 1
    assert view.relevance_judgments[0].passage_id == "EMB-P-001"
    assert view.dataset_id == dataset.dataset_id
    assert view.version == dataset.version
    assert len(dataset.corpus) == 4
    assert len(dataset.relevance_judgments) == 2
    assert fingerprint_dataset(dataset) == original_fingerprint
    assert fingerprint_dataset(view) != original_fingerprint
