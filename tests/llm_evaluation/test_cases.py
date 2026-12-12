"""Offline tests for dataset loading and case normalization."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness.cases import (  # noqa: E402
    CASES_PATH,
    CATEGORIES,
    FIXTURES_PATH,
    FixtureContent,
    NormalizedCase,
    load_dataset,
    normalize_case,
    prepare_messages,
)
from experiments.llm_evaluation.harness.config import PROJECT_ROOT  # noqa: E402
from experiments.llm_evaluation.harness.invocation import to_langchain_tools  # noqa: E402
from experiments.llm_evaluation.harness.structured import (  # noqa: E402
    build_structured_messages,
    validate_schema,
)


@pytest.fixture(scope="module")
def dataset() -> Any:
    """Load the committed dataset once for read-only tests."""
    return load_dataset()


def _by_id(dataset: Any) -> dict[str, NormalizedCase]:
    return {case.case_id: case for case in dataset.cases}


def _fixture_map() -> dict[str, FixtureContent]:
    return {
        "cv-001": FixtureContent(
            fixture_id="cv-001",
            fixture_type="cv",
            content={
                "summary": "Synthetic backend candidate.",
                "skills": ["Python"],
                "experience": [
                    {"role": "Engineer", "evidence": "Built Python services."}
                ],
            },
        ),
        "jd-001": FixtureContent(
            fixture_id="jd-001",
            fixture_type="job_description",
            content={"title": "Backend", "requirements": ["Python"]},
        ),
    }


def _valid_tool_case() -> dict[str, Any]:
    return {
        "id": "P2-TOOL-999",
        "category": "Tool calling",
        "prompt": "Find Python evidence.",
        "expected_behavior": "Calls lookup with Python.",
        "fixture_ids": [],
        "provenance": "synthetic",
        "tool_definitions": [
            {
                "name": "lookup",
                "description": "Look up evidence.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            }
        ],
        "expected_tool_calls": [{"tool": "lookup", "arguments": {"query": "Python"}}],
    }


def _valid_structured_case() -> dict[str, Any]:
    return {
        "id": "P2-STRUCTURED-999",
        "category": "Structured output",
        "prompt": "Return a record.",
        "expected_behavior": "Returns a record with a string field.",
        "fixture_ids": [],
        "provenance": "synthetic",
        "response_schema": {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
            "additionalProperties": False,
        },
    }


def test_load_dataset_metadata_and_distribution(dataset: Any) -> None:
    assert dataset.dataset_id == "phase2-llm-cases-v1"
    assert dataset.version == 1
    assert dataset.repetitions_per_case == 3
    assert dataset.description.strip()
    assert len(dataset.cases) == 60
    assert Counter(case.category for case in dataset.cases) == {
        category: 10 for category in CATEGORIES
    }


def test_normalize_every_case(dataset: Any) -> None:
    for case in dataset.cases:
        assert isinstance(case, NormalizedCase)
        assert case.case_id.startswith("P2-")
        assert case.category in CATEGORIES
        assert case.prompt.strip()
        assert case.expected_behavior.strip()
        assert case.provenance == "synthetic"

    with pytest.raises(FrozenInstanceError):
        dataset.cases[0].prompt = "changed"  # type: ignore[misc]


def test_all_fixture_references_resolve(dataset: Any) -> None:
    path = PROJECT_ROOT / "evaluation" / "datasets" / "synthetic_fixtures.json"
    with path.open(encoding="utf-8") as handle:
        fixtures = json.load(handle)["fixtures"]
    by_type = {fixture["id"]: fixture["type"] for fixture in fixtures}

    for case in dataset.cases:
        for fixture_id in case.fixture_ids:
            assert fixture_id in by_type
        assert len(case.cv_evidence) == sum(
            by_type[fixture_id] == "cv" for fixture_id in case.fixture_ids
        )
        assert len(case.jd_context) == sum(
            by_type[fixture_id] == "job_description" for fixture_id in case.fixture_ids
        )


def test_prepare_messages_without_fixtures(dataset: Any) -> None:
    case = next(
        case
        for case in dataset.cases
        if case.category == "Reasoning" and not case.fixture_ids
    )

    messages = prepare_messages(case)

    assert len(messages) == 1
    assert isinstance(messages[0], HumanMessage)
    assert messages[0].content == case.prompt


def test_prepare_messages_separates_cv_evidence_from_jd_context(
    dataset: Any,
) -> None:
    case = _by_id(dataset)["P2-GROUND-001"]

    messages = prepare_messages(case)

    assert len(messages) == 3
    assert isinstance(messages[0], SystemMessage)
    assert "Candidate CV evidence" in messages[0].content
    assert "Python" in messages[0].content
    assert "cloud infrastructure" not in messages[0].content
    assert isinstance(messages[1], SystemMessage)
    assert "Job description context" in messages[1].content
    assert "not evidence" in messages[1].content
    assert "cloud infrastructure" in messages[1].content
    assert isinstance(messages[2], HumanMessage)
    assert messages[2].content == case.prompt


def test_prepare_messages_separates_claim_verification_context(
    dataset: Any,
) -> None:
    case = _by_id(dataset)["P2-CLAIM-001"]

    messages = prepare_messages(case)

    assert len(messages) == 3
    assert "Candidate CV evidence" in messages[0].content
    assert "Job description context" in messages[1].content
    assert "not evidence" in messages[1].content


def test_tool_definitions_are_compatible_with_harness(dataset: Any) -> None:
    tool_cases = [case for case in dataset.cases if case.category == "Tool calling"]
    assert len(tool_cases) == 10

    for case in tool_cases:
        assert case.tool_definitions
        for definition in case.tool_definitions:
            assert set(definition) == {"name", "description", "parameters"}
            assert definition["parameters"]["type"] == "object"
        translated = to_langchain_tools(case.tool_definitions)
        assert len(translated) == len(case.tool_definitions)
        assert all(tool["type"] == "function" for tool in translated)
        names = {definition["name"] for definition in case.tool_definitions}
        assert all(call["tool"] in names for call in case.expected_tool_calls)
        assert prepare_messages(case)[-1].content == case.prompt


def test_structured_cases_use_public_message_builder(dataset: Any) -> None:
    structured = [case for case in dataset.cases if case.category == "Structured output"]
    assert len(structured) == 10

    for case in structured:
        assert case.response_schema is not None
        validate_schema(case.response_schema)
        assert prepare_messages(case) == build_structured_messages(
            case.prompt, case.response_schema
        )


def test_semantic_constraints_are_preserved(dataset: Any) -> None:
    cases = _by_id(dataset)
    assert cases["P2-STRUCTURED-009"].semantic_constraints == {
        "array_order": "ascending_lexicographic"
    }
    for case_id, case in cases.items():
        if case_id != "P2-STRUCTURED-009":
            assert case.semantic_constraints is None


def test_loading_is_deterministic() -> None:
    first = load_dataset()
    second = load_dataset()
    assert [case.case_id for case in first.cases] == [
        case.case_id for case in second.cases
    ]
    assert prepare_messages(first.cases[0]) == prepare_messages(second.cases[0])


@pytest.mark.parametrize("field", ["prompt", "category", "fixture_ids"])
def test_normalize_case_rejects_missing_common_fields(field: str) -> None:
    raw = _valid_tool_case()
    raw.pop(field)
    with pytest.raises(ValueError, match="missing common fields"):
        normalize_case(raw, _fixture_map())


def test_normalize_case_rejects_unresolved_fixture_without_echoing_prompt() -> None:
    raw = _valid_tool_case()
    raw["prompt"] = "SECRET_PROMPT"
    raw["fixture_ids"] = ["cv-999"]

    with pytest.raises(ValueError) as exc_info:
        normalize_case(raw, _fixture_map())

    assert "unresolved fixture reference" in str(exc_info.value)
    assert "SECRET_PROMPT" not in str(exc_info.value)


def test_normalize_case_rejects_invalid_tool_definition_sanitized() -> None:
    raw = _valid_tool_case()
    raw["tool_definitions"][0]["parameters"]["properties"]["query"]["type"] = "bad-type"

    with pytest.raises(ValueError) as exc_info:
        normalize_case(raw, _fixture_map())

    assert "unsupported tool parameter type" in str(exc_info.value)
    assert "bad-type" not in str(exc_info.value)


def test_normalize_case_rejects_invalid_structured_schema_sanitized() -> None:
    raw = _valid_structured_case()
    raw["response_schema"]["pattern"] = "^x$"

    with pytest.raises(ValueError) as exc_info:
        normalize_case(raw, _fixture_map())

    assert "unsupported keyword" in str(exc_info.value)
    assert "^x$" not in str(exc_info.value)


def test_normalize_case_rejects_incompatible_semantic_constraints() -> None:
    raw = _valid_structured_case()
    raw["semantic_constraints"] = {"array_order": None}

    with pytest.raises(ValueError, match="unsupported array_order value"):
        normalize_case(raw, _fixture_map())


def test_normalize_case_rejects_category_specific_field_misuse() -> None:
    raw = {
        "id": "P2-REASON-999",
        "category": "Reasoning",
        "prompt": "Explain.",
        "expected_behavior": "Explains.",
        "fixture_ids": [],
        "provenance": "synthetic",
        "tool_definitions": [],
    }

    with pytest.raises(ValueError, match="category-specific fields are not allowed"):
        normalize_case(raw, _fixture_map())


def test_load_dataset_rejects_malformed_documents(tmp_path: Path) -> None:
    bad_cases = tmp_path / "cases.json"
    bad_cases.write_text(json.dumps({"dataset_id": "bad"}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid top-level fields"):
        load_dataset(cases_path=bad_cases, fixtures_path=FIXTURES_PATH)

    bad_fixtures = tmp_path / "fixtures.json"
    bad_fixtures.write_text(json.dumps({"fixtures": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="must contain 10 fixtures"):
        load_dataset(cases_path=CASES_PATH, fixtures_path=bad_fixtures)
