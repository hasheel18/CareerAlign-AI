"""Deterministic integrity tests for the Phase 2 synthetic evaluation dataset."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.llm_evaluation.harness.cases import _validate_rubric  # noqa: E402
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
STRUCTURED_FIELDS = {"response_schema", "semantic_constraints"}
RUBRIC_FIELDS = {"evaluation"}
ALLOWED_PARAMETER_TYPES = {"string", "integer", "number", "boolean"}
ALLOWED_SCHEMA_TYPES = {
    "object",
    "array",
    "string",
    "integer",
    "number",
    "boolean",
}
ALLOWED_SCHEMA_KEYWORDS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "minItems",
    "maxItems",
    "uniqueItems",
}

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


def _schema_keywords(schema: dict[str, Any]) -> set[str]:
    """Collect keywords recursively from a response schema."""
    keywords = set(schema)
    properties = schema.get("properties")
    if isinstance(properties, dict):
        for spec in properties.values():
            if isinstance(spec, dict):
                keywords |= _schema_keywords(spec)
    items = schema.get("items")
    if isinstance(items, dict):
        keywords |= _schema_keywords(items)
    return keywords


def _validate_schema(schema: dict[str, Any], path: str = "response_schema") -> None:
    """Recursively validate a schema definition against the approved subset."""
    assert isinstance(schema, dict), path
    assert _schema_keywords(schema).issubset(ALLOWED_SCHEMA_KEYWORDS), path

    schema_type = schema.get("type")
    assert schema_type in ALLOWED_SCHEMA_TYPES, path

    if schema_type != "object":
        assert "properties" not in schema, path
        assert "required" not in schema, path
        assert "additionalProperties" not in schema, path

    if schema_type != "array":
        assert "items" not in schema, path
        assert "minItems" not in schema, path
        assert "maxItems" not in schema, path
        assert "uniqueItems" not in schema, path

    properties = schema.get("properties")
    if properties is not None:
        assert isinstance(properties, dict) and properties, path
        for name, spec in properties.items():
            assert _non_empty_string(name), path
            _validate_schema(spec, f"{path}.properties.{name}")

    if "required" in schema:
        assert isinstance(properties, dict), path
        required = schema["required"]
        assert isinstance(required, list), path
        assert all(_non_empty_string(name) for name in required), path
        assert len(set(required)) == len(required), path
        assert set(required).issubset(properties), path

    if "additionalProperties" in schema:
        assert schema["additionalProperties"] is False, path

    if "items" in schema:
        _validate_schema(schema["items"], f"{path}.items")

    for keyword in ("minItems", "maxItems"):
        if keyword in schema:
            assert _is_int(schema[keyword]) and schema[keyword] >= 0, path
    if "minItems" in schema and "maxItems" in schema:
        assert schema["minItems"] <= schema["maxItems"], path

    if "uniqueItems" in schema:
        assert _is_bool(schema["uniqueItems"]), path

    if "enum" in schema:
        assert isinstance(schema["enum"], list) and schema["enum"], path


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
        assert extra_fields.issubset(TOOL_FIELDS | STRUCTURED_FIELDS | RUBRIC_FIELDS)
        non_rubric_fields = extra_fields - RUBRIC_FIELDS
        if case["category"] == "Tool calling":
            assert non_rubric_fields == TOOL_FIELDS
        elif case["category"] == "Structured output":
            assert "response_schema" in non_rubric_fields
            assert not TOOL_FIELDS.intersection(non_rubric_fields)
        else:
            assert not non_rubric_fields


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


def _structured_cases(dataset: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return Structured output cases keyed by case ID."""
    return {
        case["id"]: case
        for case in dataset["cases"]
        if case["category"] == "Structured output"
    }


def test_structured_cases_have_valid_response_schemas(
    dataset: dict[str, Any],
) -> None:
    """All 10 Structured output cases carry a schema using only approved keys."""
    cases = _structured_cases(dataset)
    assert len(cases) == 10

    for case_id, case in cases.items():
        schema = case.get("response_schema")
        assert isinstance(schema, dict), case_id
        _validate_schema(schema, f"{case_id}.response_schema")


def test_nested_response_schema_structures(dataset: dict[str, Any]) -> None:
    """Nested schemas in cases 002, 003, 004, and 006 pass recursive validation."""
    schemas = {
        case_id: case["response_schema"]
        for case_id, case in _structured_cases(dataset).items()
    }

    _validate_schema(
        schemas["P2-STRUCTURED-002"]["items"],
        "P2-STRUCTURED-002.response_schema.items",
    )
    _validate_schema(
        schemas["P2-STRUCTURED-003"]["properties"]["reasons"],
        "P2-STRUCTURED-003.response_schema.properties.reasons",
    )
    _validate_schema(
        schemas["P2-STRUCTURED-004"]["properties"]["requirements"],
        "P2-STRUCTURED-004.response_schema.properties.requirements",
    )
    _validate_schema(
        schemas["P2-STRUCTURED-006"]["properties"]["evidence"],
        "P2-STRUCTURED-006.response_schema.properties.evidence",
    )


def test_schema_keyword_subset_accepts_limits_and_uniqueness(
    dataset: dict[str, Any],
) -> None:
    """The approved subset includes maxItems and uniqueItems, both used."""
    assert {"maxItems", "uniqueItems"}.issubset(ALLOWED_SCHEMA_KEYWORDS)
    schemas = {
        case_id: case["response_schema"]
        for case_id, case in _structured_cases(dataset).items()
    }
    assert schemas["P2-STRUCTURED-002"]["maxItems"] == 3
    assert schemas["P2-STRUCTURED-009"]["uniqueItems"] is True


def test_case_002_specifies_exactly_three_elements(dataset: dict[str, Any]) -> None:
    """Case 002 pins the array length to three and constrains each item."""
    schema = _structured_cases(dataset)["P2-STRUCTURED-002"]["response_schema"]
    assert schema["type"] == "array"
    assert schema["minItems"] == 3
    assert schema["maxItems"] == 3

    item = schema["items"]
    assert item["type"] == "object"
    assert set(item["properties"]) == {"id", "text"}
    assert set(item["required"]) == {"id", "text"}
    assert all(spec["type"] == "string" for spec in item["properties"].values())
    assert item["additionalProperties"] is False


def test_case_009_specifies_three_unique_strings(dataset: dict[str, Any]) -> None:
    """Case 009 pins length and uniqueness without embedding expected values."""
    schema = _structured_cases(dataset)["P2-STRUCTURED-009"]["response_schema"]
    assert schema["type"] == "array"
    assert schema["items"] == {"type": "string"}
    assert schema["minItems"] == 3
    assert schema["maxItems"] == 3
    assert schema["uniqueItems"] is True
    assert "enum" not in schema

    serialized = json.dumps(schema).lower()
    assert not any(value in serialized for value in ("alpha", "beta", "gamma"))


def test_case_009_ordering_metadata(dataset: dict[str, Any]) -> None:
    """Ordering is a semantic constraint, not a schema keyword or answer key."""
    cases = _structured_cases(dataset)
    ordered_case = cases["P2-STRUCTURED-009"]
    assert ordered_case["semantic_constraints"] == {
        "array_order": "ascending_lexicographic"
    }

    serialized = json.dumps(ordered_case["semantic_constraints"]).lower()
    assert not any(value in serialized for value in ("alpha", "beta", "gamma"))

    for case_id, case in cases.items():
        if case_id == "P2-STRUCTURED-009":
            assert "semantic_constraints" in case
        else:
            assert "semantic_constraints" not in case


def test_structured_schema_required_fields_and_exclusivity(
    dataset: dict[str, Any],
) -> None:
    """Required fields and additionalProperties match the approved decisions."""
    cases = _structured_cases(dataset)
    schemas = {case_id: case["response_schema"] for case_id, case in cases.items()}

    s001 = schemas["P2-STRUCTURED-001"]
    assert set(s001["required"]) == {"summary", "status"}
    assert s001["additionalProperties"] is False
    assert s001["properties"]["status"]["enum"] == ["ok", "needs_review"]

    s003 = schemas["P2-STRUCTURED-003"]
    assert set(s003["required"]) == {"supported", "reasons"}
    assert "additionalProperties" not in s003

    s004 = schemas["P2-STRUCTURED-004"]
    assert set(s004["required"]) == {"title", "requirements"}
    assert s004["properties"]["requirements"]["minItems"] == 3
    assert "enum" not in s004["properties"]["requirements"]
    assert "additionalProperties" not in s004

    s005 = schemas["P2-STRUCTURED-005"]
    assert set(s005["required"]) == {"score", "note"}
    assert s005["properties"]["score"]["type"] == "integer"
    assert s005["properties"]["score"]["enum"] == [0, 1, 2, 3, 4, 5]

    s006 = schemas["P2-STRUCTURED-006"]
    assert set(s006["required"]) == {"evidence"}
    assert "additionalProperties" not in s006
    evidence = s006["properties"]["evidence"]
    assert set(evidence["required"]) == {"source_id", "quote"}
    assert evidence["additionalProperties"] is False

    for case_id in ("P2-STRUCTURED-007", "P2-STRUCTURED-008", "P2-STRUCTURED-010"):
        schema = schemas[case_id]
        assert schema["additionalProperties"] is False

    for case_id in ("P2-STRUCTURED-007", "P2-STRUCTURED-008"):
        schema = schemas[case_id]
        assert all(spec["type"] == "string" for spec in schema["properties"].values())

    assert set(schemas["P2-STRUCTURED-007"]["required"]) == {
        "candidate_id",
        "review_status",
    }
    assert set(schemas["P2-STRUCTURED-008"]["required"]) == {
        "decision",
        "next_step",
    }
    assert set(schemas["P2-STRUCTURED-010"]["required"]) == {"passed", "details"}
    assert schemas["P2-STRUCTURED-010"]["properties"]["passed"]["type"] == "boolean"

    assert "additionalProperties" not in schemas["P2-STRUCTURED-009"]


def test_non_structured_cases_have_no_schema_fields(
    dataset: dict[str, Any],
) -> None:
    """Structured-output fields appear only on Structured output cases."""
    for case in dataset["cases"]:
        if case["category"] == "Structured output":
            assert "response_schema" in case
        else:
            assert "response_schema" not in case
            assert "semantic_constraints" not in case


def test_structured_prompt_clarifications(dataset: dict[str, Any]) -> None:
    """Approved prompt wording is explicit and preserves task behavior."""
    cases = _structured_cases(dataset)
    assert "summary as a string" in cases["P2-STRUCTURED-001"]["prompt"]
    assert "exactly three" in cases["P2-STRUCTURED-002"]["prompt"]

    prompt_004 = cases["P2-STRUCTURED-004"]["prompt"]
    assert "at least three" in prompt_004
    assert "SQL, pandas, and dashboards" in prompt_004

    prompt_006 = cases["P2-STRUCTURED-006"]["prompt"]
    assert "no extra keys" in prompt_006
    assert "evidence object" in prompt_006

    prompt_009 = cases["P2-STRUCTURED-009"]["prompt"]
    assert "unique" in prompt_009
    assert "ascending lexicographic" in prompt_009


def test_evaluation_rubrics_are_category_specific(dataset: dict[str, Any]) -> None:
    """Semantic and instruction cases carry versioned machine-readable rubrics."""
    expected_methods = {
        "Reasoning": "reasoning",
        "Instruction following": "instruction",
        "Grounding": "grounding",
        "Claim verification": "claim_verification",
    }
    for case in dataset["cases"]:
        method = expected_methods.get(case["category"])
        if method is None:
            assert "evaluation" not in case
            continue
        rubric = case["evaluation"]
        assert isinstance(rubric, dict)
        assert rubric["method"] == method
        assert rubric["rubric_version"] == 1

    claim_cases = {
        case["id"]: case["evaluation"]
        for case in dataset["cases"]
        if case["category"] == "Claim verification"
    }
    decisions = Counter(r["expected_decision"] for r in claim_cases.values())
    assert decisions["supported"] == 5
    assert decisions["unsupported"] == 4
    assert decisions["partially_supported"] == 1


def test_dataset_rubrics_pass_method_validation(dataset: dict[str, Any]) -> None:
    """Every checked-in rubric must satisfy its method-specific contract."""
    for case in dataset["cases"]:
        if "evaluation" in case:
            _validate_rubric(case["id"], case["evaluation"])


def test_rubric_validation_rejects_unsupported_method() -> None:
    with pytest.raises(ValueError, match="unsupported evaluation method"):
        _validate_rubric("P2-REASON-001", {"method": "llm_judge", "rubric_version": 1})


def test_rubric_validation_rejects_invalid_claim_decision(dataset: dict[str, Any]) -> None:
    rubric = next(
        case["evaluation"]
        for case in dataset["cases"]
        if case["id"] == "P2-CLAIM-001"
    )
    with pytest.raises(ValueError, match="unsupported expected_decision"):
        _validate_rubric("P2-CLAIM-001", dict(rubric, expected_decision="maybe"))


def test_rubric_validation_rejects_missing_decision_cues(dataset: dict[str, Any]) -> None:
    rubric = next(
        case["evaluation"]
        for case in dataset["cases"]
        if case["id"] == "P2-CLAIM-001"
    )
    incomplete = dict(rubric)
    incomplete.pop("decision_cues")
    with pytest.raises(ValueError, match="decision_cues"):
        _validate_rubric("P2-CLAIM-001", incomplete)


def test_rubric_validation_rejects_empty_reasoning_rubric() -> None:
    with pytest.raises(ValueError, match="reasoning rubric has no checks"):
        _validate_rubric("P2-REASON-001", {"method": "reasoning", "rubric_version": 1})
