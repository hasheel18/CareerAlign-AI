"""Deterministic offline tests for the Phase 3 embedding retrieval dataset."""

from __future__ import annotations

import copy
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.embedding_evaluation.dataset import (  # noqa: E402
    DATASET_PATH,
    EXPECTED_DATASET_ID,
    EXPECTED_LANGUAGE,
    EXPECTED_PASSAGE_COUNT,
    EXPECTED_PROFILE_COUNT,
    EXPECTED_QUERY_COUNT,
    EXPECTED_SCHEMA_VERSION,
    EXPECTED_VERSION,
    PASSAGES_PER_PROFILE,
    QUERY_CATEGORY_COUNTS,
    EmbeddingDataset,
    fingerprint_dataset,
    load_dataset,
    validate_document,
)


def _document() -> dict[str, Any]:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def dataset() -> EmbeddingDataset:
    return load_dataset()


def test_dataset_loading_and_counts(dataset: EmbeddingDataset) -> None:
    assert dataset.schema_version == EXPECTED_SCHEMA_VERSION
    assert dataset.dataset_id == EXPECTED_DATASET_ID
    assert dataset.version == EXPECTED_VERSION
    assert dataset.language == EXPECTED_LANGUAGE
    assert len(dataset.corpus) == EXPECTED_PASSAGE_COUNT
    assert len(dataset.queries) == EXPECTED_QUERY_COUNT
    assert len(dataset.relevance_judgments) == 185

    passages_by_id = {item.passage_id for item in dataset.corpus}
    queries_by_id = {item.query_id for item in dataset.queries}
    assert len(passages_by_id) == EXPECTED_PASSAGE_COUNT
    assert len(queries_by_id) == EXPECTED_QUERY_COUNT
    assert all(item.passage_id in passages_by_id for item in dataset.relevance_judgments)
    assert all(item.query_id in queries_by_id for item in dataset.relevance_judgments)
    assert all(item.relevance in (0, 1, 2) for item in dataset.relevance_judgments)


def test_category_and_profile_distribution(dataset: EmbeddingDataset) -> None:
    query_counts = Counter(query.category for query in dataset.queries)
    assert dict(query_counts) == QUERY_CATEGORY_COUNTS
    profile_counts = Counter(passage.source_profile_id for passage in dataset.corpus)
    assert len(profile_counts) == EXPECTED_PROFILE_COUNT
    assert set(profile_counts.values()) == {PASSAGES_PER_PROFILE}
    assert set(passage.category for passage in dataset.corpus) <= set(QUERY_CATEGORY_COUNTS)


def test_every_query_has_relevant_and_strongly_relevant_passages(
    dataset: EmbeddingDataset,
) -> None:
    relevant = {item.query_id for item in dataset.relevance_judgments if item.relevance >= 1}
    strong = {item.query_id for item in dataset.relevance_judgments if item.relevance == 2}
    assert relevant == {query.query_id for query in dataset.queries}
    assert strong == {query.query_id for query in dataset.queries}
    assert any(item.relevance == 0 for item in dataset.relevance_judgments)


def test_metadata_and_schema_version_validation() -> None:
    document = _document()
    validate_document(document)
    for field in ("schema_version", "dataset_id", "version", "language"):
        broken = copy.deepcopy(document)
        broken.pop(field)
        with pytest.raises(ValueError, match="top-level fields"):
            validate_document(broken)
    with pytest.raises(ValueError, match="language"):
        validate_document(dict(document, language="fr"))


def test_english_only_validation() -> None:
    document = _document()
    document["corpus"][0]["text"] = "Built services for a candidature spéciale."
    with pytest.raises(ValueError, match="English/ASCII"):
        validate_document(document)


def test_duplicate_passage_and_query_ids() -> None:
    document = _document()
    duplicate_passage = copy.deepcopy(document)
    duplicate_passage["corpus"][1]["passage_id"] = duplicate_passage["corpus"][0]["passage_id"]
    with pytest.raises(ValueError, match="duplicate passage_id"):
        validate_document(duplicate_passage)

    duplicate_query = copy.deepcopy(document)
    duplicate_query["queries"][1]["query_id"] = duplicate_query["queries"][0]["query_id"]
    with pytest.raises(ValueError, match="duplicate query_id"):
        validate_document(duplicate_query)


def test_duplicate_passage_and_query_text() -> None:
    document = _document()
    duplicate_passage = copy.deepcopy(document)
    duplicate_passage["corpus"][1]["text"] = duplicate_passage["corpus"][0]["text"]
    with pytest.raises(ValueError, match="duplicate passage text"):
        validate_document(duplicate_passage)

    duplicate_query = copy.deepcopy(document)
    duplicate_query["queries"][1]["text"] = duplicate_query["queries"][0]["text"]
    with pytest.raises(ValueError, match="duplicate query text"):
        validate_document(duplicate_query)


def test_unknown_fields_rejected() -> None:
    document = _document()
    extra_top_level = copy.deepcopy(document)
    extra_top_level["unexpected"] = 1
    with pytest.raises(ValueError, match="top-level fields"):
        validate_document(extra_top_level)

    extra_passage = copy.deepcopy(document)
    extra_passage["corpus"][0]["unexpected"] = 1
    with pytest.raises(ValueError, match="invalid fields"):
        validate_document(extra_passage)

    extra_query = copy.deepcopy(document)
    extra_query["queries"][0]["unexpected"] = 1
    with pytest.raises(ValueError, match="invalid fields"):
        validate_document(extra_query)

    extra_judgment = copy.deepcopy(document)
    extra_judgment["relevance_judgments"][0]["unexpected"] = 1
    with pytest.raises(ValueError, match="invalid fields"):
        validate_document(extra_judgment)


def test_invalid_ids_and_categories() -> None:
    document = _document()
    bad_passage_id = copy.deepcopy(document)
    bad_passage_id["corpus"][0]["passage_id"] = "P-1"
    with pytest.raises(ValueError, match="invalid passage_id"):
        validate_document(bad_passage_id)

    bad_query_category = copy.deepcopy(document)
    bad_query_category["queries"][0]["category"] = "unknown"
    with pytest.raises(ValueError, match="invalid query category"):
        validate_document(bad_query_category)

    wrong_count = copy.deepcopy(document)
    wrong_count["queries"][0]["category"] = "semantic_matching"
    wrong_count["queries"][1]["category"] = "semantic_matching"
    with pytest.raises(ValueError, match="must have 7 queries"):
        validate_document(wrong_count)

    bad_passage_category = copy.deepcopy(document)
    bad_passage_category["corpus"][0]["category"] = "unknown"
    with pytest.raises(ValueError, match="invalid passage category"):
        validate_document(bad_passage_category)


def test_missing_passage_and_query_references() -> None:
    document = _document()
    unknown_query = copy.deepcopy(document)
    unknown_query["relevance_judgments"][0]["query_id"] = "EMB-Q-999"
    with pytest.raises(ValueError, match="unknown query"):
        validate_document(unknown_query)

    unknown_passage = copy.deepcopy(document)
    unknown_passage["relevance_judgments"][0]["passage_id"] = "EMB-P-999"
    with pytest.raises(ValueError, match="unknown passage"):
        validate_document(unknown_passage)


def test_invalid_relevance_grade_and_duplicate_judgment() -> None:
    document = _document()
    invalid_grade = copy.deepcopy(document)
    invalid_grade["relevance_judgments"][0]["relevance"] = 3
    with pytest.raises(ValueError, match="invalid relevance grade"):
        validate_document(invalid_grade)

    duplicate = copy.deepcopy(document)
    duplicate["relevance_judgments"].append(
        copy.deepcopy(duplicate["relevance_judgments"][0])
    )
    with pytest.raises(ValueError, match="duplicate relevance judgment"):
        validate_document(duplicate)


def test_boolean_relevance_grade_rejected() -> None:
    document = _document()
    document["relevance_judgments"][0]["relevance"] = True
    with pytest.raises(ValueError, match="invalid relevance grade"):
        validate_document(document)


def test_load_dataset_rejects_malformed_or_non_utf8_json(tmp_path: Path) -> None:
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid UTF-8 JSON"):
        load_dataset(malformed)

    non_utf8 = tmp_path / "non_utf8.json"
    non_utf8.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ValueError, match="not valid UTF-8 JSON"):
        load_dataset(non_utf8)


def test_load_dataset_missing_file_and_invalid_path_type(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dataset file does not exist"):
        load_dataset(tmp_path / "missing.json")
    with pytest.raises(TypeError, match="path must be a Path"):
        load_dataset("not a path")  # type: ignore[arg-type]


def test_fingerprint_rejects_non_dataset() -> None:
    with pytest.raises(ValueError, match="must be an EmbeddingDataset"):
        fingerprint_dataset("not a dataset")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be an EmbeddingDataset"):
        fingerprint_dataset(None)  # type: ignore[arg-type]


def test_empty_passage_and_query_text() -> None:
    document = _document()
    empty_passage = copy.deepcopy(document)
    empty_passage["corpus"][0]["text"] = "   "
    with pytest.raises(ValueError, match="empty passage text"):
        validate_document(empty_passage)

    empty_query = copy.deepcopy(document)
    empty_query["queries"][0]["text"] = ""
    with pytest.raises(ValueError, match="empty query text"):
        validate_document(empty_query)


def test_invalid_source_profile_distribution() -> None:
    document = _document()
    document["corpus"][0]["source_profile_id"] = "EMB-CV-002"
    with pytest.raises(ValueError, match="exactly 10 passages"):
        validate_document(document)


def test_missing_relevant_and_strongly_relevant_judgments() -> None:
    document = _document()
    target_query = document["queries"][0]["query_id"]
    relevant_judgments = [
        item
        for item in document["relevance_judgments"]
        if item["query_id"] != target_query or item["relevance"] == 0
    ]
    no_relevant = copy.deepcopy(document)
    no_relevant["relevance_judgments"] = relevant_judgments
    with pytest.raises(ValueError, match="no relevant passage"):
        validate_document(no_relevant)

    partial_only = copy.deepcopy(document)
    partial_only["relevance_judgments"] = [
        item
        for item in relevant_judgments
        if not (item["query_id"] == target_query and item["relevance"] == 1)
    ]
    partial_only["relevance_judgments"].append(
        {"query_id": target_query, "passage_id": document["corpus"][10]["passage_id"], "relevance": 1}
    )
    with pytest.raises(ValueError, match="no strongly relevant passage"):
        validate_document(partial_only)


def test_fingerprint_is_deterministic(dataset: EmbeddingDataset) -> None:
    assert fingerprint_dataset(dataset) == fingerprint_dataset(dataset)
    assert fingerprint_dataset(load_dataset()) == fingerprint_dataset(dataset)
    assert fingerprint_dataset(dataset).startswith("emb-")


def test_fingerprint_changes_for_benchmark_relevant_edits(
    dataset: EmbeddingDataset,
) -> None:
    original = fingerprint_dataset(dataset)

    changed_text = replace(
        dataset,
        corpus=tuple(
            replace(dataset.corpus[0], text="Different passage text") if index == 0 else passage
            for index, passage in enumerate(dataset.corpus)
        ),
    )
    assert fingerprint_dataset(changed_text) != original

    changed_query = replace(
        dataset,
        queries=tuple(
            replace(dataset.queries[0], text="Different query text") if index == 0 else query
            for index, query in enumerate(dataset.queries)
        ),
    )
    assert fingerprint_dataset(changed_query) != original

    changed_judgment = replace(
        dataset,
        relevance_judgments=tuple(
            replace(dataset.relevance_judgments[0], relevance=0)
            if index == 0
            else judgment
            for index, judgment in enumerate(dataset.relevance_judgments)
        ),
    )
    assert fingerprint_dataset(changed_judgment) != original


def test_fingerprint_ignores_array_order(dataset: EmbeddingDataset) -> None:
    reordered = replace(
        dataset,
        corpus=tuple(reversed(dataset.corpus)),
        queries=tuple(reversed(dataset.queries)),
        relevance_judgments=tuple(reversed(dataset.relevance_judgments)),
    )
    assert fingerprint_dataset(reordered) == fingerprint_dataset(dataset)
