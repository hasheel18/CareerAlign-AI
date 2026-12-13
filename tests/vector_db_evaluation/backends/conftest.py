"""Shared offline fixtures for Phase 4 backend adapter tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.embedding_evaluation.dataset import (  # noqa: E402
    CorpusPassage,
    EmbeddingDataset,
    RelevanceJudgment,
    RetrievalQuery,
    fingerprint_dataset,
)
from experiments.vector_db_evaluation.vectors import (  # noqa: E402
    FROZEN_ENCODER,
    FrozenVectorSet,
    PassageMetadata,
)

CATEGORY_A = "technical_skills"
CATEGORY_B = "work_experience"
PROFILE_A = "EMB-CV-001"
PROFILE_B = "EMB-CV-002"

# One-hot vectors create unambiguous score margins (1.0 vs 0.0) and exact
# ties that exercise deterministic passage-ID tie-breaking.
PASSAGE_VECTORS = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
    dtype=float,
)
QUERY_VECTORS = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)


@pytest.fixture
def backend_dataset() -> EmbeddingDataset:
    corpus = tuple(
        CorpusPassage(
            passage_id=f"EMB-P-{index + 1:03d}",
            source_profile_id=PROFILE_A if index in (0, 1, 3) else PROFILE_B,
            category=CATEGORY_A if index < 3 else CATEGORY_B,
            text=f"passage {index + 1}",
        )
        for index in range(6)
    )
    queries = (
        RetrievalQuery("EMB-Q-001", CATEGORY_A, "query one"),
        RetrievalQuery("EMB-Q-002", CATEGORY_A, "query two"),
    )
    judgments = (
        RelevanceJudgment("EMB-Q-001", "EMB-P-001", 2),
        RelevanceJudgment("EMB-Q-001", "EMB-P-004", 1),
        RelevanceJudgment("EMB-Q-002", "EMB-P-002", 2),
        RelevanceJudgment("EMB-Q-002", "EMB-P-005", 1),
    )
    return EmbeddingDataset(1, "embedding-retrieval-v1", 1, "en", corpus, queries, judgments)


@pytest.fixture
def backend_vectors(backend_dataset: EmbeddingDataset) -> FrozenVectorSet:
    return FrozenVectorSet(
        encoder=FROZEN_ENCODER,
        dataset_id=backend_dataset.dataset_id,
        dataset_version=backend_dataset.version,
        dataset_fingerprint=fingerprint_dataset(backend_dataset),
        passage_ids=tuple(item.passage_id for item in backend_dataset.corpus),
        query_ids=tuple(item.query_id for item in backend_dataset.queries),
        passage_vectors=PASSAGE_VECTORS,
        query_vectors=QUERY_VECTORS,
        passage_metadata=tuple(
            PassageMetadata(
                source_profile_id=item.source_profile_id,
                category=item.category,
                text=item.text,
            )
            for item in backend_dataset.corpus
        ),
    )


@pytest.fixture
def small_vectors(backend_dataset: EmbeddingDataset) -> FrozenVectorSet:
    """A one-passage, one-query set for empty/small collection checks."""
    return FrozenVectorSet(
        encoder=FROZEN_ENCODER,
        dataset_id=backend_dataset.dataset_id,
        dataset_version=backend_dataset.version,
        dataset_fingerprint=fingerprint_dataset(backend_dataset),
        passage_ids=("EMB-P-001",),
        query_ids=("EMB-Q-001",),
        passage_vectors=np.array([[1, 0, 0]], dtype=float),
        query_vectors=np.array([[1, 0, 0]], dtype=float),
        passage_metadata=(PassageMetadata(PROFILE_A, CATEGORY_A, "passage one"),),
    )
