"""Dataset loading, validation, and fingerprinting for Phase 3 embedding evaluation.

This module is deliberately independent of the Phase 2 LLM evaluation harness.
It uses only the standard library and stores no runtime results.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "embedding_evaluation_cases.json"

EXPECTED_SCHEMA_VERSION = 1
EXPECTED_DATASET_ID = "embedding-retrieval-v1"
EXPECTED_VERSION = 1
EXPECTED_LANGUAGE = "en"
EXPECTED_PASSAGE_COUNT = 120
EXPECTED_QUERY_COUNT = 40
EXPECTED_PROFILE_COUNT = 12
PASSAGES_PER_PROFILE = 10
RELEVANCE_GRADES = frozenset({0, 1, 2})

QUERY_CATEGORY_COUNTS = {
    "technical_skills": 7,
    "work_experience": 7,
    "frameworks_technologies": 7,
    "projects_achievements": 7,
    "role_requirements": 6,
    "semantic_matching": 6,
}
PASSAGE_CATEGORIES = frozenset(QUERY_CATEGORY_COUNTS)
PASSAGE_ID_PATTERN = re.compile(r"^EMB-P-\d{3}$")
QUERY_ID_PATTERN = re.compile(r"^EMB-Q-\d{3}$")
PROFILE_ID_PATTERN = re.compile(r"^EMB-CV-\d{3}$")
TOP_LEVEL_FIELDS = frozenset(
    {
        "schema_version",
        "dataset_id",
        "version",
        "language",
        "corpus",
        "queries",
        "relevance_judgments",
    }
)


@dataclass(frozen=True)
class CorpusPassage:
    """One synthetic CV evidence passage used as a retrieval document."""

    passage_id: str
    source_profile_id: str
    category: str
    text: str


@dataclass(frozen=True)
class RetrievalQuery:
    """One synthetic job-related retrieval query."""

    query_id: str
    category: str
    text: str


@dataclass(frozen=True)
class RelevanceJudgment:
    """One explicit query-passage relevance label."""

    query_id: str
    passage_id: str
    relevance: int


@dataclass(frozen=True)
class EmbeddingDataset:
    """Validated Phase 3 retrieval dataset."""

    schema_version: int
    dataset_id: str
    version: int
    language: str
    corpus: tuple[CorpusPassage, ...]
    queries: tuple[RetrievalQuery, ...]
    relevance_judgments: tuple[RelevanceJudgment, ...]


def _error(detail: str) -> ValueError:
    return ValueError(f"embedding dataset: {detail}")


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_english(value: Any, path: str) -> None:
    if isinstance(value, str) and not value.isascii():
        raise _error(f"{path} must contain English/ASCII text only")


def _check_all_english(value: Any, path: str = "dataset") -> None:
    if isinstance(value, str):
        _check_english(value, path)
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_english(key, path)
            _check_all_english(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_all_english(item, f"{path}[{index}]")


def validate_document(document: Any) -> None:
    """Validate a raw JSON document against the Phase 3 dataset contract."""
    if not isinstance(document, dict):
        raise _error("top-level value must be an object")
    if set(document) != TOP_LEVEL_FIELDS:
        raise _error("top-level fields do not match the required schema")
    _check_all_english(document)

    if not _is_int(document["schema_version"]) or document["schema_version"] != EXPECTED_SCHEMA_VERSION:
        raise _error("schema_version must be 1")
    if document["dataset_id"] != EXPECTED_DATASET_ID:
        raise _error("dataset_id is invalid")
    if not _is_int(document["version"]) or document["version"] != EXPECTED_VERSION:
        raise _error("version must be 1")
    if document["language"] != EXPECTED_LANGUAGE:
        raise _error("language must be en")

    corpus = document["corpus"]
    queries = document["queries"]
    judgments = document["relevance_judgments"]
    if not isinstance(corpus, list) or not isinstance(queries, list) or not isinstance(judgments, list):
        raise _error("corpus, queries, and relevance_judgments must be arrays")
    if len(corpus) != EXPECTED_PASSAGE_COUNT:
        raise _error(f"corpus must contain {EXPECTED_PASSAGE_COUNT} passages")
    if len(queries) != EXPECTED_QUERY_COUNT:
        raise _error(f"queries must contain {EXPECTED_QUERY_COUNT} queries")

    passage_ids: set[str] = set()
    passage_texts: set[str] = set()
    profile_counts: Counter[str] = Counter()
    passage_categories: Counter[str] = Counter()
    for index, passage in enumerate(corpus):
        path = f"corpus[{index}]"
        if not isinstance(passage, dict) or set(passage) != {
            "passage_id",
            "source_profile_id",
            "category",
            "text",
        }:
            raise _error(f"{path} has invalid fields")
        passage_id = passage["passage_id"]
        if not _non_empty_string(passage_id) or not PASSAGE_ID_PATTERN.fullmatch(passage_id):
            raise _error(f"{path} has an invalid passage_id")
        if passage_id in passage_ids:
            raise _error(f"duplicate passage_id: {passage_id}")
        passage_ids.add(passage_id)

        profile_id = passage["source_profile_id"]
        if not _non_empty_string(profile_id) or not PROFILE_ID_PATTERN.fullmatch(profile_id):
            raise _error(f"{path} has an invalid source_profile_id")
        profile_counts[profile_id] += 1

        category = passage["category"]
        if category not in PASSAGE_CATEGORIES:
            raise _error(f"{path} has an invalid passage category")
        passage_categories[category] += 1

        passage_text = passage["text"]
        if not _non_empty_string(passage_text):
            raise _error(f"{path} has empty passage text")
        if passage_text in passage_texts:
            raise _error(f"duplicate passage text: {passage_text}")
        passage_texts.add(passage_text)

    if len(profile_counts) != EXPECTED_PROFILE_COUNT:
        raise _error(f"expected {EXPECTED_PROFILE_COUNT} source profiles")
    invalid_profiles = {
        profile_id: count
        for profile_id, count in profile_counts.items()
        if count != PASSAGES_PER_PROFILE
    }
    if invalid_profiles:
        raise _error("each source profile must have exactly 10 passages")
    if not all(passage_categories.values()):
        raise _error("each passage category must be used at least once")

    query_ids: set[str] = set()
    query_texts: set[str] = set()
    query_categories: Counter[str] = Counter()
    for index, query in enumerate(queries):
        path = f"queries[{index}]"
        if not isinstance(query, dict) or set(query) != {"query_id", "category", "text"}:
            raise _error(f"{path} has invalid fields")
        query_id = query["query_id"]
        if not _non_empty_string(query_id) or not QUERY_ID_PATTERN.fullmatch(query_id):
            raise _error(f"{path} has an invalid query_id")
        if query_id in query_ids:
            raise _error(f"duplicate query_id: {query_id}")
        query_ids.add(query_id)
        if query["category"] not in QUERY_CATEGORY_COUNTS:
            raise _error(f"{path} has an invalid query category")
        query_categories[query["category"]] += 1
        query_text = query["text"]
        if not _non_empty_string(query_text):
            raise _error(f"{path} has empty query text")
        if query_text in query_texts:
            raise _error(f"duplicate query text: {query_text}")
        query_texts.add(query_text)
    for category, expected_count in QUERY_CATEGORY_COUNTS.items():
        if query_categories[category] != expected_count:
            raise _error(f"query category {category} must have {expected_count} queries")

    seen_pairs: set[tuple[str, str]] = set()
    relevant_by_query: Counter[str] = Counter()
    strong_by_query: Counter[str] = Counter()
    for index, judgment in enumerate(judgments):
        path = f"relevance_judgments[{index}]"
        if not isinstance(judgment, dict) or set(judgment) != {
            "query_id",
            "passage_id",
            "relevance",
        }:
            raise _error(f"{path} has invalid fields")
        query_id = judgment["query_id"]
        passage_id = judgment["passage_id"]
        if query_id not in query_ids:
            raise _error(f"{path} references an unknown query")
        if passage_id not in passage_ids:
            raise _error(f"{path} references an unknown passage")
        pair = (query_id, passage_id)
        if pair in seen_pairs:
            raise _error(f"duplicate relevance judgment for {query_id}/{passage_id}")
        seen_pairs.add(pair)
        grade = judgment["relevance"]
        if not _is_int(grade) or grade not in RELEVANCE_GRADES:
            raise _error(f"{path} has an invalid relevance grade")
        if grade == 1:
            relevant_by_query[query_id] += 1
        elif grade == 2:
            relevant_by_query[query_id] += 1
            strong_by_query[query_id] += 1

    for query_id in sorted(query_ids):
        if relevant_by_query[query_id] == 0:
            raise _error(f"query {query_id} has no relevant passage")
        if strong_by_query[query_id] == 0:
            raise _error(f"query {query_id} has no strongly relevant passage")


def load_dataset(path: Path | None = None) -> EmbeddingDataset:
    """Load and validate the Phase 3 dataset from JSON."""
    dataset_path = path if path is not None else DATASET_PATH
    if not isinstance(dataset_path, Path):
        raise TypeError("path must be a Path")
    try:
        document = json.loads(dataset_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise _error("dataset file does not exist") from None
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise _error("dataset file is not valid UTF-8 JSON") from None
    validate_document(document)

    return EmbeddingDataset(
        schema_version=document["schema_version"],
        dataset_id=document["dataset_id"],
        version=document["version"],
        language=document["language"],
        corpus=tuple(
            CorpusPassage(
                passage_id=item["passage_id"],
                source_profile_id=item["source_profile_id"],
                category=item["category"],
                text=item["text"],
            )
            for item in document["corpus"]
        ),
        queries=tuple(
            RetrievalQuery(
                query_id=item["query_id"],
                category=item["category"],
                text=item["text"],
            )
            for item in document["queries"]
        ),
        relevance_judgments=tuple(
            RelevanceJudgment(
                query_id=item["query_id"],
                passage_id=item["passage_id"],
                relevance=item["relevance"],
            )
            for item in document["relevance_judgments"]
        ),
    )


def _fingerprint_payload(dataset: EmbeddingDataset) -> dict[str, Any]:
    """Return the normalized, benchmark-relevant fingerprint payload."""
    return {
        "schema_version": dataset.schema_version,
        "dataset_id": dataset.dataset_id,
        "version": dataset.version,
        "language": dataset.language,
        "corpus": [
            {
                "passage_id": passage.passage_id,
                "source_profile_id": passage.source_profile_id,
                "category": passage.category,
                "text": passage.text,
            }
            for passage in sorted(dataset.corpus, key=lambda item: item.passage_id)
        ],
        "queries": [
            {
                "query_id": query.query_id,
                "category": query.category,
                "text": query.text,
            }
            for query in sorted(dataset.queries, key=lambda item: item.query_id)
        ],
        "relevance_judgments": [
            {
                "query_id": judgment.query_id,
                "passage_id": judgment.passage_id,
                "relevance": judgment.relevance,
            }
            for judgment in sorted(
                dataset.relevance_judgments,
                key=lambda item: (item.query_id, item.passage_id),
            )
        ],
    }


def fingerprint_dataset(dataset: EmbeddingDataset) -> str:
    """Return a deterministic fingerprint of the retrieval benchmark content."""
    if not isinstance(dataset, EmbeddingDataset):
        raise ValueError("dataset must be an EmbeddingDataset")
    canonical = json.dumps(
        _fingerprint_payload(dataset),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return "emb-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
