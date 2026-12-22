"""Offline tests for the CPU-only FAISS IndexFlatIP adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.embedding_evaluation.results import canonical_json
from experiments.vector_db_evaluation.backends.faiss_cpu import FaissCpuAdapter
from experiments.vector_db_evaluation.filters import FieldCondition, MetadataFilter
from experiments.vector_db_evaluation.vectors import FrozenVectorSet

from .conftest import CATEGORY_A, CATEGORY_B, PROFILE_A


def test_faiss_build_query_exact_scores_and_tie_break(
    backend_vectors: FrozenVectorSet,
) -> None:
    adapter = FaissCpuAdapter()
    adapter.build(backend_vectors)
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


def test_faiss_filters_and_full_candidate_set(
    backend_vectors: FrozenVectorSet,
) -> None:
    adapter = FaissCpuAdapter()
    adapter.build(backend_vectors)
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


def test_faiss_persistence_reopen_and_fingerprint_guard(
    tmp_path: Path, backend_vectors: FrozenVectorSet
) -> None:
    path = tmp_path / "faiss"
    first = FaissCpuAdapter(path)
    first.build(backend_vectors)
    expected = first.query("EMB-Q-001", 3)
    first.save()
    assert (path / "index.faiss").exists()
    assert (path / "metadata.json").exists()

    reopened = FaissCpuAdapter(path)
    reopened.open(backend_vectors)
    try:
        actual = reopened.query("EMB-Q-001", 3)
        assert [item.item_id for item in actual] == [item.item_id for item in expected]
        assert [item.rank for item in actual] == [item.rank for item in expected]
        assert [item.score for item in actual] == pytest.approx(
            [item.score for item in expected], abs=1e-5
        )
    finally:
        reopened.close()

    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    metadata["fingerprint"] = "vdb-tampered"
    (path / "metadata.json").write_text(canonical_json(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        FaissCpuAdapter(path).open(backend_vectors)


def test_faiss_small_collection_and_invalid_inputs(
    tmp_path: Path, backend_vectors: FrozenVectorSet, small_vectors: FrozenVectorSet
) -> None:
    small = FaissCpuAdapter()
    small.build(small_vectors)
    assert [item.item_id for item in small.query("EMB-Q-001", 5)] == ["EMB-P-001"]

    adapter = FaissCpuAdapter(tmp_path / "faiss")
    with pytest.raises(RuntimeError, match="not been built"):
        adapter.query("EMB-Q-001", 1)
    adapter.build(backend_vectors)
    with pytest.raises(KeyError, match="unknown query_id"):
        adapter.query("EMB-Q-999", 1)
    with pytest.raises(ValueError, match="positive integer"):
        adapter.query("EMB-Q-001", 0)
    with pytest.raises(TypeError, match="MetadataFilter"):
        adapter.query("EMB-Q-001", 1, filters="bad")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="path and a built index"):
        FaissCpuAdapter().save()
