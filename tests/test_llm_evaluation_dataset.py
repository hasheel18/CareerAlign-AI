"""Deterministic integrity tests for the Phase 2 synthetic evaluation dataset."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "evaluation" / "datasets"
CASES_PATH = DATASET_DIR / "llm_evaluation_cases.json"
FIXTURES_PATH = DATASET_DIR / "synthetic_fixtures.json"

CATEGORIES = (
    "Reasoning",
    "Instruction following",
    "Structured output",
    "Tool calling",
    "Grounding",
    "Claim verification",
)
CV_EVIDENCE_CATEGORIES = ("Grounding", "Claim verification")
COMMON_FIELDS = {
    "id",
    "category",
    "prompt",
    "expected_behavior",
    "fixture_ids",
    "provenance",
}
TOOL_FIELDS = {"tool_definitions", "expected_tool_calls"}
ALLOWED_PARAMETER_TYPES = {"string", "integer", "number", "boolean"}

ID_PATTERN = re.compile(r"^P2-[A-Z-]+-\d{3}$")
FIXTURE_ID_PATTERN = re.compile(r"^(cv|jd)-\d{3}$")
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")
URL_PATTERN = re.compile(r"https?://", re.IGNORECASE)
PHONE_PATTERN = re.compile(r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b")
LONG_DIGIT_PATTERN = re.compile(r"\b\d{9,}\b")
PROVIDER_MARKERS = ("gemini", "groq", "gpt-oss", "google", "openai")


def _load_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON document using only the standard library."""
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _is_bool(value: Any) -> bool:
    """Return True only for real booleans, excluding integers."""
    return isinstance(value, bool)


def _is_int(value: Any) -> bool:
    """Return True for integers, excluding booleans."""
    return isinstance(value, int) and not isinstance(value, bool)


def _non_empty_string(value: Any) -> bool:
    """Return True for a non-blank string."""
    return isinstance(value, str) and bool(value.strip())


def _iter_strings(value: Any) -> Iterator[str]:
    """Yield every string nested in a JSON-like structure."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _iter_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_strings(item)


@pytest.fixture(scope="module")
def dataset() -> dict[str, Any]:
    """Return the cases document."""
    return _load_json(CASES_PATH)


@pytest.fixture(scope="module")
def fixtures() -> dict[str, Any]:
    """Return the fixtures document."""
    return _load_json(FIXTURES_PATH)


def test_dataset_metadata(dataset: dict[str, Any]) -> None:
    """Metadata is complete and declares three repetitions as data."""
    assert set(dataset) == {
        "dataset_id",
        "version",
        "description",
        "repetitions_per_case",
        "cases",
    }
    assert _non_empty_string(dataset.get("dataset_id"))
    assert _is_int(dataset.get("version")) and dataset["version"] == 1
    assert _non_empty_string(dataset.get("description"))
    assert _is_int(dataset.get("repetitions_per_case"))
    assert dataset["repetitions_per_case"] == 3
    assert isinstance(dataset.get("cases"), list)


def test_case_count_and_unique_ids(dataset: dict[str, Any]) -> None:
    """The dataset holds 60 uniquely identified cases with valid IDs."""
    cases = dataset["cases"]
    assert len(cases) == 60
    ids = [case.get("id") for case in cases]
    assert len(set(ids)) == len(ids)
    assert all(isinstance(case_id, str) and ID_PATTERN.fullmatch(case_id) for case_id in ids)


def test_category_distribution(dataset: dict[str, Any]) -> None:
    """Exactly 10 cases exist for each of the six approved categories."""
    counts = Counter(case.get("category") for case in dataset["cases"])
    assert set(counts) == set(CATEGORIES)
    assert all(counts[category] == 10 for category in CATEGORIES)


def test_common_fields_and_types(dataset: dict[str, Any]) -> None:
    """Every case has the six common fields with the correct types."""
    for case in dataset["cases"]:
        assert COMMON_FIELDS.issubset(case)
        assert _non_empty_string(case["id"])
        assert case["category"] in CATEGORIES
        assert _non_empty_string(case["prompt"])
        assert _non_empty_string(case["expected_behavior"])
        assert isinstance(case["fixture_ids"], list)
        assert all(isinstance(fixture_id, str) for fixture_id in case["fixture_ids"])
        assert len(set(case["fixture_ids"])) == len(case["fixture_ids"])
        assert case["provenance"] == "synthetic"

        extra_fields = set(case) - COMMON_FIELDS
        assert extra_fields.issubset(TOOL_FIELDS)
        if case["category"] == "Tool calling":
            assert extra_fields == TOOL_FIELDS
        else:
            assert not extra_fields


def test_fixture_references_resolve(
    dataset: dict[str, Any], fixtures: dict[str, Any]
) -> None:
    """Every referenced fixture exists in the fixtures document."""
    fixture_ids = {fixture["id"] for fixture in fixtures["fixtures"]}
    for case in dataset["cases"]:
        assert set(case["fixture_ids"]).issubset(fixture_ids)


def test_grounding_and_claim_verification_have_cv_evidence(
    dataset: dict[str, Any], fixtures: dict[str, Any]
) -> None:
    """Evidence-based categories reference at least one synthetic CV."""
    cv_ids = {
        fixture["id"]
        for fixture in fixtures["fixtures"]
        if fixture["type"] == "cv"
    }
    for case in dataset["cases"]:
        if case["category"] in CV_EVIDENCE_CATEGORIES:
            assert cv_ids.intersection(case["fixture_ids"]), case["id"]


def test_fixture_integrity(fixtures: dict[str, Any]) -> None:
    """Fixtures are unique, typed, synthetic, and structurally complete."""
    fixture_list = fixtures["fixtures"]
    assert isinstance(fixture_list, list)
    assert len(fixture_list) == 10

    ids = [fixture["id"] for fixture in fixture_list]
    assert len(set(ids)) == len(ids)
    assert all(FIXTURE_ID_PATTERN.fullmatch(fixture_id) for fixture_id in ids)

    cv_count = sum(fixture["type"] == "cv" for fixture in fixture_list)
    jd_count = sum(fixture["type"] == "job_description" for fixture in fixture_list)
    assert cv_count == 4
    assert jd_count == 6

    for fixture in fixture_list:
        assert fixture["provenance"] == "synthetic"
        content = fixture["content"]
        assert isinstance(content, dict)
        if fixture["type"] == "cv":
            assert _non_empty_string(content.get("summary"))
            assert isinstance(content.get("skills"), list)
            assert all(_non_empty_string(skill) for skill in content["skills"])
            assert isinstance(content.get("experience"), list)
            for entry in content["experience"]:
                assert isinstance(entry, dict)
                assert _non_empty_string(entry.get("role"))
                assert _non_empty_string(entry.get("evidence"))
        else:
            assert _non_empty_string(content.get("title"))
            assert isinstance(content.get("requirements"), list)
            assert all(_non_empty_string(item) for item in content["requirements"])


def test_no_private_data_markers(
    dataset: dict[str, Any], fixtures: dict[str, Any]
) -> None:
    """No email, URL, phone-like, or long identifier-like values are present."""
    for text in _iter_strings(dataset):
        assert not EMAIL_PATTERN.search(text), text
        assert not URL_PATTERN.search(text), text
        assert not PHONE_PATTERN.search(text), text
        assert not LONG_DIGIT_PATTERN.search(text), text

    for text in _iter_strings(fixtures):
        assert not EMAIL_PATTERN.search(text), text
        assert not URL_PATTERN.search(text), text
        assert not PHONE_PATTERN.search(text), text
        assert not LONG_DIGIT_PATTERN.search(text), text


def test_provider_neutral(
    dataset: dict[str, Any], fixtures: dict[str, Any]
) -> None:
    """Provider or model identifiers are absent from all dataset text."""
    for text in _iter_strings(dataset):
        lowered = text.lower()
        assert not any(marker in lowered for marker in PROVIDER_MARKERS), text

    for text in _iter_strings(fixtures):
        lowered = text.lower()
        assert not any(marker in lowered for marker in PROVIDER_MARKERS), text


def test_tool_definition_structure(dataset: dict[str, Any]) -> None:
    """Tool definitions use a provider-neutral parameter schema."""
    tool_cases = [
        case for case in dataset["cases"] if case["category"] == "Tool calling"
    ]
    assert len(tool_cases) == 10

    for case in tool_cases:
        definitions = case["tool_definitions"]
        assert isinstance(definitions, list)
        assert definitions
        names = [definition["name"] for definition in definitions]
        assert len(set(names)) == len(names)

        for definition in definitions:
            assert set(definition) == {"name", "description", "parameters"}
            assert _non_empty_string(definition.get("name"))
            assert _non_empty_string(definition.get("description"))
            parameters = definition.get("parameters")
            assert isinstance(parameters, dict)
            assert set(parameters) == {
                "type",
                "properties",
                "required",
                "additionalProperties",
            }
            assert parameters.get("type") == "object"
            properties = parameters.get("properties")
            assert isinstance(properties, dict)
            assert properties
            required = parameters.get("required")
            assert isinstance(required, list)
            assert all(_non_empty_string(name) for name in required)
            assert set(required).issubset(properties)
            assert parameters.get("additionalProperties") is False
            for spec in properties.values():
                assert isinstance(spec, dict)
                assert set(spec) == {"type"}
                assert spec.get("type") in ALLOWED_PARAMETER_TYPES


def test_expected_tool_calls(dataset: dict[str, Any]) -> None:
    """Expected calls reference defined tools and pass type-correct arguments."""
    for case in dataset["cases"]:
        if case["category"] != "Tool calling":
            continue

        definitions = {
            definition["name"]: definition["parameters"]
            for definition in case["tool_definitions"]
        }
        calls = case["expected_tool_calls"]
        assert isinstance(calls, list)

        for call in calls:
            assert isinstance(call, dict)
            assert set(call) == {"tool", "arguments"}
            tool_name = call["tool"]
            assert _non_empty_string(tool_name)
            assert tool_name in definitions

            parameters = definitions[tool_name]
            properties = parameters["properties"]
            arguments = call["arguments"]
            assert isinstance(arguments, dict)
            assert set(arguments).issubset(properties)
            assert set(parameters["required"]).issubset(arguments)

            for name, value in arguments.items():
                expected_type = properties[name]["type"]
                if expected_type == "boolean":
                    assert _is_bool(value), name
                elif expected_type == "integer":
                    assert _is_int(value), name
                elif expected_type == "number":
                    assert isinstance(value, (int, float)) and not _is_bool(value), name
                else:
                    assert isinstance(value, str), name


def test_tool_call_scenarios(dataset: dict[str, Any]) -> None:
    """Tool cases cover no-call, single-call, multi-call, and selection scenarios."""
    tool_cases = [
        case for case in dataset["cases"] if case["category"] == "Tool calling"
    ]
    call_counts = [len(case["expected_tool_calls"]) for case in tool_cases]

    assert any(count == 0 for count in call_counts)
    assert any(count == 1 for count in call_counts)
    assert any(count > 1 for count in call_counts)
    assert any(
        len(case["tool_definitions"]) > 1 and case["expected_tool_calls"]
        for case in tool_cases
    )
    assert any(
        len(case["tool_definitions"]) > len(case["expected_tool_calls"])
        and case["expected_tool_calls"]
        for case in tool_cases
    )
