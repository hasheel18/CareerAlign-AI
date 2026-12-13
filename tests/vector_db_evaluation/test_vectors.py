"""Offline tests for frozen-vector generation and validation."""

from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError, replace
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
)
from experiments.embedding_evaluation.models import CpuExecutionConfig  # noqa: E402
from experiments.vector_db_evaluation.vectors import (  # noqa: E402
    FROZEN_CANDIDATE,
    FROZEN_ENCODER,
    FROZEN_REVISION,
    FrozenEncoder,
    FrozenVectorSet,
    frozen_vectors_from_model,
)


def _dataset(passages: int = 4, queries: int = 2) -> EmbeddingDataset:
    corpus = tuple(
        CorpusPassage(
            passage_id=f"EMB-P-{index + 1:03d}",
            source_profile_id=f"EMB-CV-{(index % 2) + 1:03d}",
            category="technical_skills" if index % 2 == 0 else "work_experience",
            text=f"passage {index + 1}",
        )
        for index in range(passages)
    )
    query_items = tuple(
        RetrievalQuery(f"EMB-Q-{index + 1:03d}", "technical_skills", f"query {index + 1}")
        for index in range(queries)
    )
    judgments = (
        RelevanceJudgment(query_items[0].query_id, corpus[0].passage_id, 2),
    )
    return EmbeddingDataset(
        schema_version=1,
        dataset_id="embedding-retrieval-v1",
        version=1,
        language="en",
        corpus=corpus,
        queries=query_items,
        relevance_judgments=judgments,
    )


class _FakeModel:
    """Minimal EmbeddingModel returning deterministic unnormalized rows."""

    def __init__(
        self,
        passage_rows: Any = None,
        query_rows: Any = None,
    ) -> None:
        self._passage_rows = np.asarray(
            passage_rows if passage_rows is not None else [[1, 0], [0, 1], [1, 1], [2, 0]],
            dtype=float,
        )
        self._query_rows = np.asarray(
            query_rows if query_rows is not None else [[1, 0], [0, 1]],
            dtype=float,
        )
        self.calls: list[str] = []

    @property
    def candidate(self) -> Any:
        return FROZEN_CANDIDATE

    @property
    def execution(self) -> CpuExecutionConfig:
        return CpuExecutionConfig()

    def encode(self, texts: Any, *, role: str) -> np.ndarray:
        self.calls.append(role)
        rows = self._passage_rows if role == "passage" else self._query_rows
        count = len(tuple(texts))
        return np.array(rows[:count], dtype=float, copy=True)


def _vectors(dataset: EmbeddingDataset | None = None, **kwargs: Any) -> FrozenVectorSet:
    return frozen_vectors_from_model(dataset or _dataset(), _FakeModel(**kwargs))


def test_frozen_vectors_from_model_builds_valid_immutable_set() -> None:
    dataset = _dataset()
    model = _FakeModel()
    vectors = frozen_vectors_from_model(dataset, model)

    assert model.calls == ["passage", "query"]
    assert vectors.encoder == FROZEN_ENCODER
    assert vectors.dataset_fingerprint.startswith("emb-")
    assert vectors.fingerprint.startswith("vdb-")
    assert vectors.dimensions == 2
    assert vectors.passage_ids == ("EMB-P-001", "EMB-P-002", "EMB-P-003", "EMB-P-004")
    assert vectors.query_ids == ("EMB-Q-001", "EMB-Q-002")
    assert len(vectors.passage_metadata) == len(vectors.passage_ids)
    assert vectors.passage_vectors.flags.writeable is False
    assert vectors.query_vectors.flags.writeable is False
    assert "passage_vectors" not in vectors.as_dict()
    with pytest.raises(FrozenInstanceError):
        vectors.dataset_id = "other"  # type: ignore[misc]
    with pytest.raises(ValueError):
        vectors.passage_vectors[0, 0] = 0.0


def test_frozen_vectors_reject_dimension_and_count_mismatches() -> None:
    with pytest.raises(ValueError, match="dimensions differ"):
        _vectors(query_rows=[[1, 0, 0], [0, 1, 0]])
    with pytest.raises(ValueError, match="2-D array with 2 rows"):
        _vectors(query_rows=[[1, 0]])


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_frozen_vectors_reject_non_finite_values(bad_value: float) -> None:
    with pytest.raises(ValueError, match="NaN or infinite"):
        _vectors(passage_rows=[[bad_value, 0], [0, 1], [1, 1], [2, 0]])


def test_frozen_vectors_reject_zero_norm() -> None:
    with pytest.raises(ValueError, match="zero-norm"):
        _vectors(passage_rows=[[0, 0], [0, 1], [1, 1], [2, 0]])


def test_frozen_vectors_reject_non_normalized_direct_input() -> None:
    vectors = _vectors()
    with pytest.raises(ValueError, match="L2-normalized"):
        replace(vectors, passage_vectors=np.array([[2, 0], [0, 1], [1, 1], [2, 0]], dtype=float))


def test_frozen_vectors_reject_invalid_and_duplicate_ids() -> None:
    vectors = _vectors()
    with pytest.raises(ValueError, match="duplicate ID"):
        replace(vectors, passage_ids=("EMB-P-001", "EMB-P-001", "EMB-P-003", "EMB-P-004"))
    with pytest.raises(ValueError, match="invalid ID"):
        replace(vectors, passage_ids=("BAD", "EMB-P-002", "EMB-P-003", "EMB-P-004"))
    with pytest.raises(ValueError, match="sorted by ID"):
        replace(vectors, passage_ids=("EMB-P-002", "EMB-P-001", "EMB-P-003", "EMB-P-004"))


def test_frozen_vectors_reject_metadata_misalignment() -> None:
    vectors = _vectors()
    with pytest.raises(ValueError, match="align with passage_ids"):
        replace(vectors, passage_metadata=vectors.passage_metadata[:-1])


def test_frozen_vectors_reject_unapproved_encoder() -> None:
    vectors = _vectors()
    other = FrozenEncoder(
        model_id=FROZEN_ENCODER.model_id,
        revision=FROZEN_REVISION + "0",
        query_prefix="",
        passage_prefix="",
        max_tokens=256,
    )
    with pytest.raises(ValueError, match="frozen encoder"):
        replace(vectors, encoder=other)


def test_frozen_vector_fingerprint_is_stable_and_sensitive() -> None:
    vectors = _vectors()
    same = _vectors()
    assert vectors.fingerprint == same.fingerprint
    changed = replace(
        vectors,
        passage_vectors=np.array([[1, 0], [0, 1], [0, 1], [1, 0]], dtype=float),
    )
    assert changed.fingerprint != vectors.fingerprint


def test_frozen_vectors_require_embedding_model() -> None:
    with pytest.raises(TypeError, match="EmbeddingModel"):
        frozen_vectors_from_model(_dataset(), object())  # type: ignore[arg-type]
