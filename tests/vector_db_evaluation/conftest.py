"""Shared offline fixtures for the Phase 4 runner and measurement tests.

All adapters, clocks, providers, and process runners here are fakes. No real
backend, model weight, network call, or benchmark execution is involved.
"""

from __future__ import annotations

import sys
import time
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
from experiments.vector_db_evaluation.store import VectorHit  # noqa: E402
from experiments.vector_db_evaluation.vectors import (  # noqa: E402
    FROZEN_ENCODER,
    FrozenVectorSet,
    PassageMetadata,
)

PASSAGE_VECTORS = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
    dtype=float,
)
QUERY_VECTORS = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)


def rank_frozen(vectors: FrozenVectorSet, query_id: str, k: int, filters: Any = None) -> tuple[VectorHit, ...]:
    """Deterministic ranking over frozen vectors for fake adapters."""
    position = vectors.query_ids.index(query_id)
    scores = vectors.passage_vectors @ vectors.query_vectors[position]
    eligible = (
        filters.eligible_ids(vectors) if filters is not None else frozenset(vectors.passage_ids)
    )
    pairs = [
        (passage_id, float(score))
        for passage_id, score in zip(vectors.passage_ids, scores)
        if passage_id in eligible
    ]
    pairs.sort(key=lambda item: (-item[1], item[0]))
    return tuple(
        VectorHit(passage_id, rank, score)
        for rank, (passage_id, score) in enumerate(pairs[:k], start=1)
    )


@pytest.fixture
def phase4_dataset() -> EmbeddingDataset:
    corpus = tuple(
        CorpusPassage(
            passage_id=f"EMB-P-{index + 1:03d}",
            source_profile_id="EMB-CV-001" if index % 2 == 0 else "EMB-CV-002",
            category="technical_skills" if index < 3 else "work_experience",
            text=f"passage {index + 1}",
        )
        for index in range(6)
    )
    queries = (
        RetrievalQuery("EMB-Q-001", "technical_skills", "query one"),
        RetrievalQuery("EMB-Q-002", "technical_skills", "query two"),
    )
    judgments = (
        RelevanceJudgment("EMB-Q-001", "EMB-P-001", 2),
        RelevanceJudgment("EMB-Q-001", "EMB-P-004", 1),
        RelevanceJudgment("EMB-Q-002", "EMB-P-002", 2),
        RelevanceJudgment("EMB-Q-002", "EMB-P-005", 1),
    )
    return EmbeddingDataset(1, "embedding-retrieval-v1", 1, "en", corpus, queries, judgments)


@pytest.fixture
def phase4_vectors(phase4_dataset: EmbeddingDataset) -> FrozenVectorSet:
    return FrozenVectorSet(
        encoder=FROZEN_ENCODER,
        dataset_id=phase4_dataset.dataset_id,
        dataset_version=phase4_dataset.version,
        dataset_fingerprint=fingerprint_dataset(phase4_dataset),
        passage_ids=tuple(item.passage_id for item in phase4_dataset.corpus),
        query_ids=tuple(item.query_id for item in phase4_dataset.queries),
        passage_vectors=PASSAGE_VECTORS,
        query_vectors=QUERY_VECTORS,
        passage_metadata=tuple(
            PassageMetadata(
                source_profile_id=item.source_profile_id,
                category=item.category,
                text=item.text,
            )
            for item in phase4_dataset.corpus
        ),
    )


class FakeAdapter:
    """Minimal persistent adapter exercising build/query/save/open/close."""

    def __init__(self, path: Path | None = None, **config: Any) -> None:
        self.path = path
        self.config = config
        self.vectors: FrozenVectorSet | None = None
        self.built = False
        self.saved = False
        self.opened = False
        self.closed = False
        self.query_count = 0

    def build(self, vectors: FrozenVectorSet) -> None:
        self.vectors = vectors
        self.built = True
        if self.path is not None:
            self.path.mkdir(parents=True, exist_ok=True)
            (self.path / "index.bin").write_bytes(b"f" * 256)

    def save(self) -> None:
        if self.path is None or self.vectors is None:
            raise RuntimeError("fake adapter is not built")
        (self.path / "sidecar.bin").write_bytes(b"s" * 128)
        self.saved = True

    def open(self, vectors: FrozenVectorSet) -> None:
        if self.path is None or not (self.path / "index.bin").exists():
            raise RuntimeError("fake adapter has no persisted index")
        self.vectors = vectors
        self.opened = True

    def query(self, query_id: str, k: int, filters: Any = None) -> tuple[VectorHit, ...]:
        if self.vectors is None or self.closed:
            raise RuntimeError("fake adapter is not available")
        self.query_count += 1
        return rank_frozen(self.vectors, query_id, k, filters)

    def close(self) -> None:
        self.closed = True


class FakeControl:
    """NumPy control stand-in with the same query surface as the real control."""

    def __init__(self, dataset: EmbeddingDataset) -> None:
        self.dataset = dataset
        self.vectors: FrozenVectorSet | None = None

    def build(self, vectors: FrozenVectorSet) -> None:
        self.vectors = vectors

    def query(self, query_id: str, k: int, filters: Any = None) -> tuple[VectorHit, ...]:
        if self.vectors is None:
            raise RuntimeError("fake control is not built")
        return rank_frozen(self.vectors, query_id, k, filters)


class FakeAdapterFactory:
    """Factory recording each constructed adapter and its backend name."""

    def __init__(self) -> None:
        self.created: list[FakeAdapter] = []

    def __call__(self, name: str, **config: Any) -> FakeAdapter:
        adapter = FakeAdapter(**config)
        adapter.backend_name = name
        self.created.append(adapter)
        return adapter


class StepClock:
    """Deterministic monotonic clock advancing by a fixed step per read."""

    def __init__(self, step: float = 0.5) -> None:
        self.step = step
        self.current = 0.0

    def __call__(self) -> float:
        value = self.current
        self.current += self.step
        return value


class FakeMemoryProvider:
    """Returns queued snapshots, then repeats the final one."""

    def __init__(self, snapshots: tuple[Any, ...]) -> None:
        self.snapshots = tuple(snapshots)
        self.index = 0

    def read(self) -> Any:
        if not self.snapshots:
            raise RuntimeError("no snapshots configured")
        if self.index < len(self.snapshots):
            snapshot = self.snapshots[self.index]
            self.index += 1
            return snapshot
        return self.snapshots[-1]


@pytest.fixture
def fake_adapter_factory() -> FakeAdapterFactory:
    return FakeAdapterFactory()


@pytest.fixture
def fake_clock() -> StepClock:
    return StepClock()


@pytest.fixture
def noop_sleep() -> Any:
    def sleep(seconds: float) -> None:
        time.sleep(min(float(seconds), 0.001))

    return sleep
