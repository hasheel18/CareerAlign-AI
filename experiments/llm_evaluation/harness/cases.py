"""Provider-neutral dataset loading and case normalization."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from .adapters.base import ToolDefinition
from .config import PROJECT_ROOT
from .structured import (
    _validate_constraint_shape,
    build_structured_messages,
    validate_schema,
)

DATASET_DIR = PROJECT_ROOT / "evaluation" / "datasets"
CASES_PATH = DATASET_DIR / "llm_evaluation_cases.json"
FIXTURES_PATH = DATASET_DIR / "synthetic_fixtures.json"

EXPECTED_DATASET_ID = "phase2-llm-cases-v1"
EXPECTED_VERSION = 1
EXPECTED_REPETITIONS = 3
EXPECTED_CASE_COUNT = 60
EXPECTED_FIXTURE_COUNT = 10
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
# Optional evaluation rubrics are intentionally excluded from fingerprinting.
RUBRIC_FIELDS = {"evaluation"}
ALLOWED_RUBRIC_METHODS = frozenset(
    {"reasoning", "instruction", "grounding", "claim_verification"}
)
ALLOWED_DECISIONS = frozenset({"supported", "unsupported", "partially_supported"})
ALLOWED_PARAMETER_TYPES = {"string", "integer", "number", "boolean"}
ID_PATTERN = re.compile(r"^P2-[A-Z-]+-\d{3}$")
FIXTURE_ID_PATTERN = re.compile(r"^(cv|jd)-\d{3}$")


@dataclass(frozen=True)
class FixtureContent:
    """One resolved synthetic fixture with its type and source content."""

    fixture_id: str
    fixture_type: str
    content: Mapping[str, Any]


@dataclass(frozen=True)
class NormalizedCase:
    """One validated case prepared for provider-neutral harness consumption."""

    case_id: str
    category: str
    prompt: str
    expected_behavior: str
    fixture_ids: tuple[str, ...]
    provenance: str
    cv_evidence: tuple[FixtureContent, ...]
    jd_context: tuple[FixtureContent, ...]
    tool_definitions: tuple[ToolDefinition, ...]
    expected_tool_calls: tuple[Mapping[str, Any], ...]
    response_schema: Mapping[str, Any] | None
    semantic_constraints: Mapping[str, Any] | None
    evaluation: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class EvaluationDataset:
    """Validated dataset metadata and normalized cases."""

    dataset_id: str
    version: int
    description: str
    repetitions_per_case: int
    cases: tuple[NormalizedCase, ...]


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _case_error(case_id: str, detail: str) -> ValueError:
    """Build an actionable error without echoing prompts or fixture content."""
    return ValueError(f"case {case_id}: {detail}")


def _load_json(path: Path) -> Any:
    """Load a UTF-8 JSON document using only the standard library."""
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        raise ValueError(f"cannot read JSON file: {path.name}") from None


def _normalize_fixtures(document: Any) -> dict[str, FixtureContent]:
    """Validate and key synthetic fixtures by ID."""
    if not isinstance(document, Mapping) or "fixtures" not in document:
        raise ValueError("fixtures document must contain a fixtures array")

    fixtures = document["fixtures"]
    if not isinstance(fixtures, list) or len(fixtures) != EXPECTED_FIXTURE_COUNT:
        raise ValueError("fixtures document must contain 10 fixtures")

    normalized: dict[str, FixtureContent] = {}
    for fixture in fixtures:
        if not isinstance(fixture, Mapping):
            raise ValueError("fixture entries must be mappings")
        fixture_id = fixture.get("id")
        fixture_type = fixture.get("type")
        if not _non_empty_string(fixture_id) or not FIXTURE_ID_PATTERN.fullmatch(fixture_id):
            raise ValueError("fixture id is invalid")
        if fixture_id in normalized:
            raise ValueError("duplicate fixture id")
        if fixture_type not in ("cv", "job_description"):
            raise ValueError("fixture type is invalid")
        if fixture.get("provenance") != "synthetic":
            raise ValueError("fixture provenance must be synthetic")

        content = fixture.get("content")
        if not isinstance(content, Mapping):
            raise ValueError("fixture content must be a mapping")
        if fixture_type == "cv":
            if not _non_empty_string(content.get("summary")):
                raise ValueError("cv fixture summary is invalid")
            skills = content.get("skills")
            if not isinstance(skills, list) or not all(_non_empty_string(s) for s in skills):
                raise ValueError("cv fixture skills are invalid")
            experience = content.get("experience")
            if not isinstance(experience, list):
                raise ValueError("cv fixture experience is invalid")
            for entry in experience:
                if not isinstance(entry, Mapping):
                    raise ValueError("cv experience entries must be mappings")
                if not _non_empty_string(entry.get("role")) or not _non_empty_string(
                    entry.get("evidence")
                ):
                    raise ValueError("cv experience entry is invalid")
        else:
            if not _non_empty_string(content.get("title")):
                raise ValueError("job description title is invalid")
            requirements = content.get("requirements")
            if not isinstance(requirements, list) or not all(
                _non_empty_string(item) for item in requirements
            ):
                raise ValueError("job description requirements are invalid")

        normalized[fixture_id] = FixtureContent(
            fixture_id=fixture_id,
            fixture_type=fixture_type,
            content=content,
        )

    return normalized


def _validate_tool_definitions(
    case_id: str, raw: Any, expected_calls: Any
) -> tuple[tuple[ToolDefinition, ...], tuple[Mapping[str, Any], ...]]:
    """Validate dataset tool definitions against the existing harness contract."""
    if not isinstance(raw, list) or not raw:
        raise _case_error(case_id, "tool_definitions must be a non-empty list")

    definitions: list[ToolDefinition] = []
    names: set[str] = set()
    for definition in raw:
        if not isinstance(definition, Mapping) or set(definition) != {
            "name",
            "description",
            "parameters",
        }:
            raise _case_error(case_id, "invalid tool definition")
        name = definition["name"]
        description = definition["description"]
        parameters = definition["parameters"]
        if not _non_empty_string(name) or not _non_empty_string(description):
            raise _case_error(case_id, "invalid tool definition")
        if name in names:
            raise _case_error(case_id, "duplicate tool definition name")
        names.add(name)
        if not isinstance(parameters, Mapping) or set(parameters) != {
            "type",
            "properties",
            "required",
            "additionalProperties",
        }:
            raise _case_error(case_id, "invalid tool parameters")
        if parameters["type"] != "object" or parameters["additionalProperties"] is not False:
            raise _case_error(case_id, "invalid tool parameters")

        properties = parameters["properties"]
        if not isinstance(properties, Mapping) or not properties:
            raise _case_error(case_id, "invalid tool properties")
        for property_name, spec in properties.items():
            if not _non_empty_string(property_name):
                raise _case_error(case_id, "invalid tool property name")
            if not isinstance(spec, Mapping) or set(spec) != {"type"}:
                raise _case_error(case_id, "invalid tool property spec")
            if spec["type"] not in ALLOWED_PARAMETER_TYPES:
                raise _case_error(case_id, "unsupported tool parameter type")

        required = parameters["required"]
        if not isinstance(required, list) or not all(_non_empty_string(n) for n in required):
            raise _case_error(case_id, "invalid tool required list")
        if not set(required).issubset(properties):
            raise _case_error(case_id, "tool required names must be declared")

        definitions.append(
            ToolDefinition(
                name=name,
                description=description,
                parameters=json.loads(json.dumps(parameters)),
            )
        )

    if not isinstance(expected_calls, list):
        raise _case_error(case_id, "expected_tool_calls must be a list")
    calls: list[Mapping[str, Any]] = []
    for call in expected_calls:
        if not isinstance(call, Mapping) or set(call) != {"tool", "arguments"}:
            raise _case_error(case_id, "invalid expected tool call")
        if not _non_empty_string(call["tool"]) or call["tool"] not in names:
            raise _case_error(case_id, "expected tool call references unknown tool")
        if not isinstance(call["arguments"], Mapping):
            raise _case_error(case_id, "invalid expected tool call arguments")
        calls.append(call)

    return tuple(definitions), tuple(calls)


def _validate_string_list(
    case_id: str, value: Any, name: str, *, required: bool = False
) -> None:
    if not isinstance(value, list):
        raise _case_error(case_id, f"{name} must be a list of strings")
    if required and not value:
        raise _case_error(case_id, f"{name} must not be empty")
    if not all(_non_empty_string(item) for item in value):
        raise _case_error(case_id, f"{name} contains an invalid string")


def _validate_rubric_items(
    case_id: str, value: Any, name: str, *, required: bool = False
) -> None:
    if not isinstance(value, list):
        raise _case_error(case_id, f"{name} must be a list")
    if required and not value:
        raise _case_error(case_id, f"{name} must not be empty")
    for item in value:
        if not isinstance(item, Mapping):
            raise _case_error(case_id, f"{name} entries must be mappings")
        _validate_string_list(case_id, item.get("any_of"), f"{name}.any_of", required=True)
        fixture_ids = item.get("fixture_ids", [])
        if not isinstance(fixture_ids, list) or not all(
            _non_empty_string(fixture_id) for fixture_id in fixture_ids
        ):
            raise _case_error(case_id, f"{name}.fixture_ids is invalid")


def _validate_rubric(case_id: str, rubric: Any) -> None:
    """Validate an optional rubric before it can affect scoring."""
    if not isinstance(rubric, Mapping):
        raise _case_error(case_id, "evaluation must be a mapping")
    try:
        json.dumps(rubric, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        raise _case_error(case_id, "evaluation must be JSON-compatible") from None

    method = rubric.get("method")
    if not _non_empty_string(method) or method not in ALLOWED_RUBRIC_METHODS:
        raise _case_error(case_id, "unsupported evaluation method")
    version = rubric.get("rubric_version")
    if version is not None and (
        not isinstance(version, int) or isinstance(version, bool) or version < 1
    ):
        raise _case_error(case_id, "rubric_version must be a positive integer")

    notes = rubric.get("notes", [])
    if isinstance(notes, str):
        notes = [notes]
    elif isinstance(notes, tuple):
        notes = list(notes)
    _validate_string_list(case_id, notes, "evaluation.notes")

    if method == "reasoning":
        ordered = rubric.get("ordered_phrases", [])
        elements = rubric.get("required_elements", [])
        if not ordered and not elements:
            raise _case_error(case_id, "reasoning rubric has no checks")
        if ordered:
            _validate_string_list(case_id, ordered, "evaluation.ordered_phrases", required=True)
        if elements:
            _validate_rubric_items(case_id, elements, "evaluation.required_elements", required=True)
    elif method == "instruction":
        checks = rubric.get("checks")
        if not isinstance(checks, list) or not checks:
            raise _case_error(case_id, "instruction rubric requires checks")
        for check in checks:
            if not isinstance(check, Mapping) or not _non_empty_string(check.get("type")):
                raise _case_error(case_id, "instruction check is invalid")
    elif method == "grounding":
        categories = (
            "supported_facts",
            "unsupported_facts",
            "required_elements",
            "evidence_phrases",
        )
        if not any(key in rubric for key in (*categories, "required_answer")):
            raise _case_error(case_id, "grounding rubric has no checks")
        for key in categories:
            if key in rubric:
                _validate_rubric_items(case_id, rubric[key], f"evaluation.{key}")
        if "unsupported_fact_exemptions" in rubric:
            _validate_string_list(
                case_id, rubric["unsupported_fact_exemptions"], "evaluation.unsupported_fact_exemptions"
            )
        if "required_answer" in rubric and not _non_empty_string(str(rubric["required_answer"])):
            raise _case_error(case_id, "evaluation.required_answer is invalid")
    else:
        if not _non_empty_string(rubric.get("claim")):
            raise _case_error(case_id, "claim verification rubric requires a claim")
        decision = rubric.get("expected_decision")
        if decision not in ALLOWED_DECISIONS:
            raise _case_error(case_id, "unsupported expected_decision")
        cues = rubric.get("decision_cues")
        if not isinstance(cues, Mapping) or decision not in cues:
            raise _case_error(case_id, "decision_cues must include expected_decision")
        for name, values in cues.items():
            if name not in ALLOWED_DECISIONS:
                raise _case_error(case_id, "unsupported decision cue")
            _validate_string_list(case_id, values, f"evaluation.decision_cues.{name}", required=True)
        for key in ("required_explanation", "evidence_phrases", "missing_evidence_phrases"):
            if key in rubric:
                _validate_rubric_items(case_id, rubric[key], f"evaluation.{key}")
        if "exaggerated_terms" in rubric:
            _validate_string_list(case_id, rubric["exaggerated_terms"], "evaluation.exaggerated_terms")


def normalize_case(
    case: Any,
    fixtures: Mapping[str, FixtureContent],
) -> NormalizedCase:
    """Validate one raw case and resolve its fixture references."""
    if not isinstance(case, Mapping):
        raise ValueError("case entries must be mappings")
    case_id = case.get("id")
    if not _non_empty_string(case_id) or not ID_PATTERN.fullmatch(case_id):
        raise ValueError("case id is invalid")
    if not COMMON_FIELDS.issubset(case):
        raise _case_error(case_id, "missing common fields")

    extra_fields = set(case) - COMMON_FIELDS
    if extra_fields and not extra_fields.issubset(
        TOOL_FIELDS | STRUCTURED_FIELDS | RUBRIC_FIELDS
    ):
        raise _case_error(case_id, "unexpected case fields")
    rubric = case.get("evaluation")
    if rubric is not None:
        _validate_rubric(case_id, rubric)

    category = case["category"]
    prompt = case["prompt"]
    expected_behavior = case["expected_behavior"]
    fixture_ids = case["fixture_ids"]
    provenance = case["provenance"]
    if category not in CATEGORIES:
        raise _case_error(case_id, "unsupported category")
    if not _non_empty_string(prompt) or not _non_empty_string(expected_behavior):
        raise _case_error(case_id, "prompt and expected_behavior must be non-empty")
    if not isinstance(fixture_ids, list) or not all(_non_empty_string(f) for f in fixture_ids):
        raise _case_error(case_id, "fixture_ids must be a list of strings")
    if len(set(fixture_ids)) != len(fixture_ids):
        raise _case_error(case_id, "duplicate fixture reference")
    if provenance != "synthetic":
        raise _case_error(case_id, "provenance must be synthetic")

    resolved = []
    for fixture_id in fixture_ids:
        if fixture_id not in fixtures:
            raise _case_error(case_id, f"unresolved fixture reference: {fixture_id}")
        resolved.append(fixtures[fixture_id])
    cv_evidence = tuple(f for f in resolved if f.fixture_type == "cv")
    jd_context = tuple(f for f in resolved if f.fixture_type == "job_description")

    tool_definitions: tuple[ToolDefinition, ...] = ()
    expected_tool_calls: tuple[Mapping[str, Any], ...] = ()
    response_schema: Mapping[str, Any] | None = None
    semantic_constraints: Mapping[str, Any] | None = None

    non_rubric_fields = extra_fields - RUBRIC_FIELDS
    if category == "Tool calling":
        if non_rubric_fields != TOOL_FIELDS:
            raise _case_error(case_id, "tool cases require tool fields only")
        tool_definitions, expected_tool_calls = _validate_tool_definitions(
            case_id, case["tool_definitions"], case["expected_tool_calls"]
        )
    elif category == "Structured output":
        if non_rubric_fields not in (
            {"response_schema"},
            {"response_schema", "semantic_constraints"},
        ):
            raise _case_error(case_id, "invalid structured-output fields")
        schema = case["response_schema"]
        if not isinstance(schema, Mapping):
            raise _case_error(case_id, "response_schema must be a mapping")
        validate_schema(schema)
        response_schema = schema
        if "semantic_constraints" in case:
            constraints = case["semantic_constraints"]
            _validate_constraint_shape(constraints)
            semantic_constraints = constraints
    elif non_rubric_fields:
        raise _case_error(case_id, "category-specific fields are not allowed")

    return NormalizedCase(
        case_id=case_id,
        category=category,
        prompt=prompt,
        expected_behavior=expected_behavior,
        fixture_ids=tuple(fixture_ids),
        provenance=provenance,
        cv_evidence=cv_evidence,
        jd_context=jd_context,
        tool_definitions=tool_definitions,
        expected_tool_calls=expected_tool_calls,
        response_schema=response_schema,
        semantic_constraints=semantic_constraints,
        evaluation=rubric,
    )


def load_dataset(
    cases_path: Path | None = None,
    fixtures_path: Path | None = None,
) -> EvaluationDataset:
    """Load and validate the complete synthetic evaluation dataset."""
    cases_document = _load_json(cases_path or CASES_PATH)
    fixtures_document = _load_json(fixtures_path or FIXTURES_PATH)

    if not isinstance(cases_document, Mapping) or set(cases_document) != {
        "dataset_id",
        "version",
        "description",
        "repetitions_per_case",
        "cases",
    }:
        raise ValueError("cases document has invalid top-level fields")
    if cases_document["dataset_id"] != EXPECTED_DATASET_ID:
        raise ValueError("unexpected dataset_id")
    if cases_document["version"] != EXPECTED_VERSION or isinstance(
        cases_document["version"], bool
    ):
        raise ValueError("unexpected dataset version")
    if cases_document["repetitions_per_case"] != EXPECTED_REPETITIONS or isinstance(
        cases_document["repetitions_per_case"], bool
    ):
        raise ValueError("unexpected repetitions_per_case")
    if not _non_empty_string(cases_document["description"]):
        raise ValueError("dataset description is invalid")
    raw_cases = cases_document["cases"]
    if not isinstance(raw_cases, list) or len(raw_cases) != EXPECTED_CASE_COUNT:
        raise ValueError("cases document must contain 60 cases")

    fixtures = _normalize_fixtures(fixtures_document)
    cases = tuple(normalize_case(case, fixtures) for case in raw_cases)

    case_ids = [case.case_id for case in cases]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("duplicate case id")
    for category in CATEGORIES:
        if sum(case.category == category for case in cases) != 10:
            raise ValueError(f"unexpected case count for category: {category}")

    return EvaluationDataset(
        dataset_id=cases_document["dataset_id"],
        version=cases_document["version"],
        description=cases_document["description"],
        repetitions_per_case=cases_document["repetitions_per_case"],
        cases=cases,
    )


def _format_fixture(fixture: FixtureContent) -> str:
    payload = json.dumps(
        fixture.content,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return f"{fixture.fixture_id} ({fixture.fixture_type}): {payload}"


def prepare_messages(case: NormalizedCase) -> list[BaseMessage]:
    """Prepare provider-neutral messages for one normalized case."""
    messages: list[BaseMessage] = []
    if case.cv_evidence:
        evidence = "\n".join(_format_fixture(f) for f in case.cv_evidence)
        messages.append(
            SystemMessage(content=f"Candidate CV evidence (synthetic):\n{evidence}")
        )
    if case.jd_context:
        context = "\n".join(_format_fixture(f) for f in case.jd_context)
        messages.append(
            SystemMessage(
                content=(
                    "Job description context (not evidence of candidate "
                    f"qualifications):\n{context}"
                )
            )
        )

    if case.response_schema is not None:
        messages.extend(build_structured_messages(case.prompt, case.response_schema))
    else:
        messages.append(HumanMessage(content=case.prompt))
    return messages
