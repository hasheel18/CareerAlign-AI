"""Offline tests for shared backend helper behavior."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.vector_db_evaluation.backends.base import (
    conditions,
    eligible_ids,
    payloads,
    query_vector,
    rank_hits,
    validate_collection_name,
    validate_vector_set,
)
from experiments.vector_db_evaluation.filters import FieldCondition, MetadataFilter

from .conftest import CATEGORY_A, PROFILE_A

ALL_IDS = tuple(f"EMB-P-{index:03d}" for index in range(1, 7))


def test_validate_vector_set_and_collection_name(backend_vectors: object) -> None:
    assert validate_vector_set(backend_vectors) is backend_vectors
    with pytest.raises(TypeError):
        validate_vector_set(object())
    assert validate_collection_name("careeralign_phase4") == "careeralign_phase4"
    for invalid in ("", "bad-name", "bad/name", "a b", "../escape"):
        with pytest.raises(ValueError, match="collection name"):
            validate_collection_name(invalid)


def test_query_vector_is_looked_up_by_id_and_copied(backend_vectors: object) -> None:
    first = query_vector(backend_vectors, "EMB-Q-001")  # type: ignore[arg-type]
    second = query_vector(backend_vectors, "EMB-Q-002")  # type: ignore[arg-type]
    assert first.tolist() == [1.0, 0.0, 0.0]
    assert second.tolist() == [0.0, 1.0, 0.0]
    assert first.flags.writeable is True  # a caller-safe copy, not the frozen array
    with pytest.raises(KeyError, match="unknown query_id"):
        query_vector(backend_vectors, "EMB-Q-999")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="query_id"):
        query_vector(backend_vectors, "")  # type: ignore[arg-type]


def test_payloads_are_aligned_and_text_is_payload_only(backend_vectors: object) -> None:
    items = payloads(backend_vectors)  # type: ignore[arg-type]
    assert len(items) == 6
    assert items[0] == {
        "passage_id": "EMB-P-001",
        "category": CATEGORY_A,
        "source_profile_id": PROFILE_A,
        "text": "passage 1",
    }
    assert all(set(item) == {"passage_id", "category", "source_profile_id", "text"} for item in items)


def test_conditions_and_eligible_ids(backend_vectors: object) -> None:
    assert conditions(None) == ()
    category_filter = MetadataFilter((FieldCondition("category", CATEGORY_A),))
    assert conditions(category_filter) == (("category", CATEGORY_A),)
    assert eligible_ids(backend_vectors, None) == frozenset(ALL_IDS)  # type: ignore[arg-type]
    assert eligible_ids(backend_vectors, category_filter) == frozenset(ALL_IDS[:3])  # type: ignore[arg-type]
    combined = MetadataFilter(
        (FieldCondition("category", CATEGORY_A), FieldCondition("source_profile_id", PROFILE_A))
    )
    assert eligible_ids(backend_vectors, combined) == frozenset({"EMB-P-001", "EMB-P-002"})  # type: ignore[arg-type]
    assert eligible_ids(backend_vectors, MetadataFilter()) == frozenset(ALL_IDS)  # type: ignore[arg-type]


def test_rank_hits_deterministic_tie_break_and_sequential_ranks() -> None:
    shuffled = ("EMB-P-004", "EMB-P-001", "EMB-P-002")
    hits_subset = rank_hits(shuffled, [1.0, 1.0, 0.0], 3)
    assert [item.item_id for item in hits_subset] == ["EMB-P-001", "EMB-P-004", "EMB-P-002"]
    assert [item.rank for item in hits_subset] == [1, 2, 3]

    all_hits = rank_hits(
        ("EMB-P-006", "EMB-P-003", "EMB-P-001", "EMB-P-004", "EMB-P-002", "EMB-P-005"),
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
        10,
    )
    assert [item.item_id for item in all_hits] == [
        "EMB-P-001",
        "EMB-P-004",
        "EMB-P-002",
        "EMB-P-003",
        "EMB-P-005",
        "EMB-P-006",
    ]
    assert [item.rank for item in all_hits] == list(range(1, 7))


def test_rank_hits_rejects_malformed_candidates() -> None:
    with pytest.raises(ValueError, match="equal length"):
        rank_hits(("EMB-P-001",), [1.0, 0.0], 1)
    with pytest.raises(ValueError, match="duplicate passage IDs"):
        rank_hits(("EMB-P-001", "EMB-P-001"), [1.0, 0.0], 2)
    with pytest.raises(ValueError, match="non-finite scores"):
        rank_hits(("EMB-P-001",), [float("nan")], 1)
    with pytest.raises(ValueError, match="ineligible"):
        rank_hits(
            ("EMB-P-004",),
            [1.0],
            1,
            eligible=frozenset({"EMB-P-001"}),
            require_eligible=True,
        )
    # Backends without native filtering return extra candidates; the shared
    # helper discards them instead of failing.
    assert rank_hits(
        ("EMB-P-004", "EMB-P-001"), [1.0, 1.0], 2, eligible=frozenset({"EMB-P-001"})
    )[0].item_id == "EMB-P-001"
    with pytest.raises(ValueError, match="positive integer"):
        rank_hits(("EMB-P-001",), [1.0], 0)
