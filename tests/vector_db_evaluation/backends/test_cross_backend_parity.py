"""Cross-backend correctness parity against the NumPy exact baseline.

Assertions use fixtures with unambiguous one-hot score margins (1.0 vs 0.0),
so approximate HNSW search and float32 FAISS precision do not mask genuine ID,
filtering, ranking, or score-conversion errors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from experiments.embedding_evaluation.dataset import EmbeddingDataset
from experiments.vector_db_evaluation.backends import BACKEND_NAMES, build_adapter
from experiments.vector_db_evaluation.baseline import NumpyExactBaseline
from experiments.vector_db_evaluation.filters import FieldCondition, MetadataFilter
from experiments.vector_db_evaluation.store import VectorStore
from experiments.vector_db_evaluation.vectors import FrozenVectorSet

from .conftest import CATEGORY_A

SCORE_TOLERANCE = 1e-5


def _build_adapters(tmp_path: Path, vectors: FrozenVectorSet) -> dict[str, VectorStore]:
    configs: dict[str, dict[str, Any]] = {
        "qdrant_local": {"path": tmp_path / "qdrant"},
        "chroma": {"path": tmp_path / "chroma"},
        "faiss_cpu": {"path": tmp_path / "faiss"},
    }
    adapters: dict[str, VectorStore] = {}
    for name in BACKEND_NAMES:
        adapter = build_adapter(name, **configs[name])
        adapter.build(vectors)
        adapters[name] = adapter
    return adapters


def _close_adapters(adapters: dict[str, VectorStore]) -> None:
    for adapter in adapters.values():
        close = getattr(adapter, "close", None)
        if callable(close):
            close()


def test_factory_exposes_exact_approved_backend_names() -> None:
    assert BACKEND_NAMES == ("qdrant_local", "chroma", "faiss_cpu")
    with pytest.raises(KeyError, match="unknown backend"):
        build_adapter("other")


def test_all_backends_match_baseline_ids_ranks_and_scores(
    tmp_path: Path,
    backend_dataset: EmbeddingDataset,
    backend_vectors: FrozenVectorSet,
) -> None:
    baseline = NumpyExactBaseline(backend_dataset)
    baseline.build(backend_vectors)
    adapters = _build_adapters(tmp_path, backend_vectors)
    try:
        expected = baseline.query("EMB-Q-001", 10)
        for name, adapter in adapters.items():
            actual = adapter.query("EMB-Q-001", 10)
            assert [item.item_id for item in actual] == [
                item.item_id for item in expected
            ], name
            assert [item.rank for item in actual] == [item.rank for item in expected], name
            assert [item.score for item in actual] == pytest.approx(
                [item.score for item in expected], abs=SCORE_TOLERANCE
            ), name
    finally:
        _close_adapters(adapters)


def test_all_backends_match_baseline_under_filtering(
    tmp_path: Path,
    backend_dataset: EmbeddingDataset,
    backend_vectors: FrozenVectorSet,
) -> None:
    baseline = NumpyExactBaseline(backend_dataset)
    baseline.build(backend_vectors)
    adapters = _build_adapters(tmp_path, backend_vectors)
    try:
        filters = MetadataFilter((FieldCondition("category", CATEGORY_A),))
        expected = baseline.query("EMB-Q-001", 10, filters=filters)
        for name, adapter in adapters.items():
            actual = adapter.query("EMB-Q-001", 10, filters=filters)
            assert [item.item_id for item in actual] == [
                item.item_id for item in expected
            ], name
            assert [item.rank for item in actual] == [item.rank for item in expected], name
            assert [item.score for item in actual] == pytest.approx(
                [item.score for item in expected], abs=SCORE_TOLERANCE
            ), name
    finally:
        _close_adapters(adapters)


def test_all_backends_return_complete_eligible_candidate_set(
    tmp_path: Path, backend_vectors: FrozenVectorSet
) -> None:
    adapters = _build_adapters(tmp_path, backend_vectors)
    try:
        for name, adapter in adapters.items():
            hits = adapter.query("EMB-Q-002", 10)
            assert {item.item_id for item in hits} == set(backend_vectors.passage_ids), name
            assert [item.rank for item in hits] == list(range(1, 7)), name
    finally:
        _close_adapters(adapters)


def test_all_backends_break_equal_scores_deterministically(
    tmp_path: Path, backend_vectors: FrozenVectorSet
) -> None:
    adapters = _build_adapters(tmp_path, backend_vectors)
    try:
        for name, adapter in adapters.items():
            hits = adapter.query("EMB-Q-001", 10)
            by_id = {item.item_id: item.score for item in hits}
            assert by_id["EMB-P-001"] == pytest.approx(1.0, abs=SCORE_TOLERANCE), name
            assert by_id["EMB-P-004"] == pytest.approx(1.0, abs=SCORE_TOLERANCE), name
            assert hits[0].item_id == "EMB-P-001", name
            assert hits[1].item_id == "EMB-P-004", name
            assert by_id["EMB-P-002"] == pytest.approx(0.0, abs=SCORE_TOLERANCE), name
    finally:
        _close_adapters(adapters)
