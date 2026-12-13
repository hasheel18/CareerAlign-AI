"""Offline tests for the ChromaDB PersistentClient adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.vector_db_evaluation.backends.chroma import ChromaAdapter
from experiments.vector_db_evaluation.filters import FieldCondition, MetadataFilter
from experiments.vector_db_evaluation.vectors import FrozenVectorSet

from .conftest import CATEGORY_A, CATEGORY_B, PROFILE_A


def test_chroma_build_query_and_score_conversion(
    tmp_path: Path, backend_vectors: FrozenVectorSet
) -> None:
    adapter = ChromaAdapter(tmp_path / "chroma")
    adapter.build(backend_vectors)
    try:
        hits = adapter.query("EMB-Q-001", 10)
        assert [item.item_id for item in hits] == [
            "EMB-P-001",
            "EMB-P-004",
            "EMB-P-002",
            "EMB-P-003",
            "EMB-P-005",
            "EMB-P-006",
        ]
        assert [item.rank for item in hits] == [1, 2, 3, 4, 5, 6]
        by_id = {item.item_id: item.score for item in hits}
        assert by_id["EMB-P-001"] == pytest.approx(1.0, abs=1e-5)
        assert by_id["EMB-P-002"] == pytest.approx(0.0, abs=1e-5)
        assert not hasattr(adapter, "encode")
    finally:
        adapter.close()


def test_chroma_filters_and_full_candidate_set(
    tmp_path: Path, backend_vectors: FrozenVectorSet
) -> None:
    adapter = ChromaAdapter(tmp_path / "chroma")
    adapter.build(backend_vectors)
    try:
        category = MetadataFilter((FieldCondition("category", CATEGORY_A),))
        assert [item.item_id for item in adapter.query("EMB-Q-001", 10, filters=category)] == [
            "EMB-P-001",
            "EMB-P-002",
            "EMB-P-003",
        ]
        profile = MetadataFilter((FieldCondition("source_profile_id", PROFILE_A),))
        assert [item.item_id for item in adapter.query("EMB-Q-001", 10, filters=profile)] == [
            "EMB-P-001",
            "EMB-P-004",
            "EMB-P-002",
        ]
        combined = MetadataFilter(
            (
                FieldCondition("category", CATEGORY_B),
                FieldCondition("source_profile_id", PROFILE_A),
            )
        )
        assert [item.item_id for item in adapter.query("EMB-Q-001", 10, filters=combined)] == [
            "EMB-P-004"
        ]
        missing = MetadataFilter((FieldCondition("category", "nonexistent"),))
        assert adapter.query("EMB-Q-001", 10, filters=missing) == ()
    finally:
        adapter.close()


def test_chroma_persistence_reopen(
    tmp_path: Path, backend_vectors: FrozenVectorSet
) -> None:
    path = tmp_path / "chroma"
    first = ChromaAdapter(path)
    first.build(backend_vectors)
    expected = first.query("EMB-Q-001", 3)
    first.close()

    reopened = ChromaAdapter(path)
    try:
        reopened.open(backend_vectors)
        actual = reopened.query("EMB-Q-001", 3)
        assert [item.item_id for item in actual] == [item.item_id for item in expected]
        assert [item.rank for item in actual] == [item.rank for item in expected]
        assert [item.score for item in actual] == pytest.approx(
            [item.score for item in expected], abs=1e-5
        )
    finally:
        reopened.close()


def test_chroma_small_collection_and_invalid_inputs(
    tmp_path: Path, backend_vectors: FrozenVectorSet, small_vectors: FrozenVectorSet
) -> None:
    small = ChromaAdapter(tmp_path / "small")
    small.build(small_vectors)
    try:
        assert [item.item_id for item in small.query("EMB-Q-001", 5)] == ["EMB-P-001"]
    finally:
        small.close()

    adapter = ChromaAdapter(tmp_path / "invalid")
    with pytest.raises(RuntimeError, match="not been built"):
        adapter.query("EMB-Q-001", 1)
    adapter.build(backend_vectors)
    try:
        with pytest.raises(KeyError, match="unknown query_id"):
            adapter.query("EMB-Q-999", 1)
        with pytest.raises(ValueError, match="positive integer"):
            adapter.query("EMB-Q-001", 0)
        with pytest.raises(TypeError, match="MetadataFilter"):
            adapter.query("EMB-Q-001", 1, filters="bad")  # type: ignore[arg-type]
    finally:
        adapter.close()
