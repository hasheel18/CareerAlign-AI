"""Offline tests for structured-output core types and local validation."""

from __future__ import annotations

import json
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness.adapters.base import ModelAdapter  # noqa: E402
from experiments.llm_evaluation.harness.config import (  # noqa: E402
    CANDIDATE_MODELS,
    PROJECT_ROOT,
)
from experiments.llm_evaluation.harness.errors import (  # noqa: E402
    ErrorCategory,
    ErrorInfo,
    ModelInvocationError,
)
from experiments.llm_evaluation.harness.response import AdapterResponse  # noqa: E402
from experiments.llm_evaluation.harness.structured import (  # noqa: E402
    STABLE_REASON_CODES,
    StructuredResult,
    StructuredStatus,
    build_structured_messages,
    invoke_structured,
    parse_structured_response,
    validate_schema,
    validate_structured_value,
)

CONFIG = CANDIDATE_MODELS[0]
DUPLICATE_OBJECT_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    },
    "uniqueItems": True,
}


@pytest.fixture(scope="module")
def structured_cases() -> dict[str, dict[str, Any]]:
    """Load the 10 Structured output cases from the committed dataset."""
    path = PROJECT_ROOT / "evaluation" / "datasets" / "llm_evaluation_cases.json"
    with path.open(encoding="utf-8") as handle:
        document = json.load(handle)
    return {
        case["id"]: case
        for case in document["cases"]
        if case["category"] == "Structured output"
    }


def _response(content: str = "{}") -> AdapterResponse:
    return AdapterResponse(
        provider=CONFIG.provider,
        model_id=CONFIG.model_id,
        content=content,
    )


def test_status_values() -> None:
    assert {status.value for status in StructuredStatus} == {
        "valid",
        "invalid_json",
        "schema_violation",
        "missing_output",
    }


def test_structured_result_is_frozen_and_preserves_response() -> None:
    response = _response("{}")
    result = StructuredResult(
        status=StructuredStatus.VALID,
        response=response,
        value={"ok": True},
    )

    assert result.response is response
    assert result.value == {"ok": True}
    assert result.error is None
    assert result.reason is None
    with pytest.raises(FrozenInstanceError):
        result.status = StructuredStatus.MISSING_OUTPUT  # type: ignore[misc]


def test_dataset_response_schemas_are_valid(
    structured_cases: dict[str, dict[str, Any]],
) -> None:
    assert len(structured_cases) == 10
    for case_id, case in structured_cases.items():
        assert case_id.startswith("P2-STRUCTURED-")
        validate_schema(case["response_schema"])


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"a": {"type": "string"}}, "pattern": "x"},
        {"type": "string", "minimum": 1},
        {"type": "array", "items": {"type": "string"}, "$ref": "other"},
        {"type": "string", "oneOf": [{"type": "string"}]},
        {"type": "object", "properties": {"a": {"pattern": "x", "type": "string"}}},
    ],
)
def test_validate_schema_rejects_unsupported_keywords(schema: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="unsupported keyword"):
        validate_schema(schema)


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        ({}, "missing type"),
        ({"type": "null"}, "unsupported type"),
        ({"type": "object", "required": ["a"]}, "required requires properties"),
        (
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "required": ["b"],
            },
            "required names must be declared",
        ),
        (
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "required": ["a", "a"],
            },
            "duplicate names",
        ),
        (
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "additionalProperties": True,
            },
            "additionalProperties must be false",
        ),
        ({"type": "string", "properties": {"a": {"type": "string"}}}, "only valid for objects"),
        ({"type": "object", "items": {"type": "string"}}, "only valid for arrays"),
        (
            {"type": "array", "items": {"type": "string"}, "minItems": -1},
            "non-negative integer",
        ),
        (
            {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 2},
            "minItems must not exceed",
        ),
        (
            {"type": "array", "items": {"type": "string"}, "uniqueItems": "yes"},
            "uniqueItems must be a boolean",
        ),
        ({"type": "integer", "enum": ["x"]}, "enum values must match"),
        ({"type": "string", "enum": []}, "enum must be a non-empty list"),
    ],
)
def test_validate_schema_rejects_invalid_definitions(
    schema: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_schema(schema)


def test_validate_structured_value_rejects_invalid_schema() -> None:
    with pytest.raises(ValueError, match="unsupported keyword"):
        validate_structured_value({"a": 1}, {"type": "object", "pattern": "x"})


def test_dataset_schemas_accept_well_formed_values(
    structured_cases: dict[str, dict[str, Any]],
) -> None:
    values: dict[str, Any] = {
        "P2-STRUCTURED-001": {"summary": "done", "status": "ok"},
        "P2-STRUCTURED-002": [
            {"id": "a", "text": "first"},
            {"id": "b", "text": "second"},
            {"id": "c", "text": "third"},
        ],
        "P2-STRUCTURED-003": {"supported": True, "reasons": ["one"]},
        "P2-STRUCTURED-004": {
            "title": "Data Analyst",
            "requirements": ["SQL", "pandas", "dashboards"],
        },
        "P2-STRUCTURED-005": {"score": 5, "note": "complete"},
        "P2-STRUCTURED-006": {
            "evidence": {"source_id": "cv-001", "quote": "Python"}
        },
        "P2-STRUCTURED-007": {"candidate_id": "cv-001", "review_status": "ok"},
        "P2-STRUCTURED-008": {"decision": "yes", "next_step": "export"},
        "P2-STRUCTURED-009": ["alpha", "beta", "gamma"],
        "P2-STRUCTURED-010": {"passed": False, "details": "manual review"},
    }

    assert set(values) == set(structured_cases)
    for case_id, value in values.items():
        assert (
            validate_structured_value(value, structured_cases[case_id]["response_schema"])
            is None
        ), case_id


@pytest.mark.parametrize(
    ("schema", "value", "reason"),
    [
        ({"type": "object"}, [], "type_mismatch"),
        ({"type": "array"}, {}, "type_mismatch"),
        ({"type": "number"}, float("nan"), "type_mismatch"),
        ({"type": "integer"}, True, "type_mismatch"),
        ({"type": "boolean"}, 1, "type_mismatch"),
        ({"type": "integer", "enum": [0, 1]}, True, "type_mismatch"),
        ({"type": "string", "enum": ["ok"]}, "bad", "enum_mismatch"),
        (
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "required": ["a"],
            },
            {},
            "missing_required",
        ),
        (
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "additionalProperties": False,
            },
            {"a": "ok", "extra": 1},
            "additional_property",
        ),
        (
            {"type": "array", "items": {"type": "string"}, "minItems": 2},
            ["only"],
            "too_few_items",
        ),
        (
            {"type": "array", "items": {"type": "string"}, "maxItems": 2},
            ["a", "b", "c"],
            "too_many_items",
        ),
        (
            {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 3,
                "maxItems": 3,
                "uniqueItems": True,
            },
            ["alpha", "beta", "beta"],
            "duplicate_items",
        ),
        (
            DUPLICATE_OBJECT_SCHEMA,
            [{"a": 1, "b": 2}, {"b": 2, "a": 1}],
            "duplicate_items",
        ),
        (
            {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                    "required": ["x"],
                },
            },
            [{}],
            "missing_required",
        ),
        (
            {
                "type": "object",
                "properties": {
                    "evidence": {
                        "type": "object",
                        "properties": {"quote": {"type": "string"}},
                        "required": ["quote"],
                        "additionalProperties": False,
                    }
                },
            },
            {"evidence": {"quote": 5}},
            "type_mismatch",
        ),
    ],
)
def test_validate_structured_value_reason_codes(
    schema: dict[str, Any], value: Any, reason: str
) -> None:
    assert validate_structured_value(value, schema) == reason


@pytest.mark.parametrize(
    "case_id",
    [
        "P2-STRUCTURED-003",
        "P2-STRUCTURED-004",
        "P2-STRUCTURED-005",
        "P2-STRUCTURED-006",
    ],
)
def test_extra_top_level_properties_are_allowed_where_unspecified(
    case_id: str, structured_cases: dict[str, dict[str, Any]]
) -> None:
    base_values: dict[str, Any] = {
        "P2-STRUCTURED-003": {"supported": True, "reasons": []},
        "P2-STRUCTURED-004": {
            "title": "Data Analyst",
            "requirements": ["SQL", "pandas", "dashboards"],
        },
        "P2-STRUCTURED-005": {"score": 0, "note": "note"},
        "P2-STRUCTURED-006": {"evidence": {"source_id": "cv-001", "quote": "q"}},
    }
    value = dict(base_values[case_id])
    value["extra"] = "allowed"

    assert (
        validate_structured_value(value, structured_cases[case_id]["response_schema"])
        is None
    )


def test_nested_additional_properties_are_still_enforced(
    structured_cases: dict[str, dict[str, Any]]
) -> None:
    schema = structured_cases["P2-STRUCTURED-006"]["response_schema"]
    value = {"evidence": {"source_id": "cv-001", "quote": "q", "extra": 1}}

    assert validate_structured_value(value, schema) == "additional_property"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {
                "status": StructuredStatus.VALID,
                "value": None,
            },
            "VALID result requires a parsed value",
        ),
        (
            {
                "status": StructuredStatus.VALID,
                "value": 1,
                "reason": "unexpected",
            },
            "VALID result must not carry error or reason",
        ),
        (
            {
                "status": StructuredStatus.INVALID_JSON,
                "error": "bad JSON",
            },
            "INVALID_JSON result requires a reason",
        ),
        (
            {
                "status": StructuredStatus.INVALID_JSON,
                "value": {},
                "error": "bad JSON",
                "reason": "json_decode",
            },
            "INVALID_JSON result must not carry a parsed value",
        ),
        (
            {"status": StructuredStatus.SCHEMA_VIOLATION},
            "SCHEMA_VIOLATION result requires a reason",
        ),
        (
            {"status": StructuredStatus.MISSING_OUTPUT},
            "MISSING_OUTPUT result requires a reason",
        ),
        (
            {"status": "valid", "value": 1},
            "status must be a StructuredStatus",
        ),
    ],
)
def test_structured_result_rejects_inconsistent_states(
    kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        StructuredResult(response=_response(), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"status": StructuredStatus.VALID, "value": False},
        {
            "status": StructuredStatus.INVALID_JSON,
            "error": "bad JSON",
            "reason": "json_decode",
        },
        {"status": StructuredStatus.SCHEMA_VIOLATION, "reason": "type_mismatch"},
        {"status": StructuredStatus.MISSING_OUTPUT, "reason": "empty_output"},
    ],
)
def test_structured_result_accepts_consistent_states(kwargs: dict[str, Any]) -> None:
    result = StructuredResult(response=_response(), **kwargs)
    assert result.status is kwargs["status"]


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        ([], "schema must be a mapping"),
        ("string", "schema must be a mapping"),
        ({"type": 1}, "unsupported type"),
        ({"type": "object", "properties": []}, "properties must be a non-empty mapping"),
        ({"type": "object", "properties": {}}, "properties must be a non-empty mapping"),
        ({"type": "array", "items": "string"}, "schema must be a mapping"),
        (
            {"type": "array", "items": {"type": "object", "properties": {"a": "string"}}},
            "schema must be a mapping",
        ),
        (
            {"type": "object", "properties": {"a": {"type": "string"}}, "required": "a"},
            "required must be a list",
        ),
        (
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "required": [""],
            },
            "required must be a list",
        ),
        (
            {"type": "array", "items": {"type": "string"}, "maxItems": True},
            "non-negative integer",
        ),
        ({"type": "string", "enum": "ok"}, "enum must be a non-empty list"),
        ({"type": "object", "enum": [object()]}, "enum values must be JSON-compatible"),
        (
            {"type": "number", "enum": [float("inf")]},
            "enum values must be JSON-compatible",
        ),
    ],
)
def test_validate_schema_additional_invalid_cases(
    schema: Any, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_schema(schema)


@pytest.mark.parametrize(
    ("schema", "value", "expected"),
    [
        ({"type": "number"}, 0.5, None),
        ({"type": "number"}, float("inf"), "type_mismatch"),
        ({"type": "number"}, -float("inf"), "type_mismatch"),
        ({"type": "number", "enum": [1]}, 1.0, None),
        ({"type": "number", "enum": [0]}, -0.0, None),
        ({"type": "number", "enum": [-0.0]}, 0, None),
        (
            {"type": "array", "items": {"type": "number"}, "uniqueItems": True},
            [1, 1.0],
            "duplicate_items",
        ),
        (
            {"type": "array", "items": {"type": "number"}, "uniqueItems": True},
            [-0.0, 0],
            "duplicate_items",
        ),
        (
            {"type": "array", "items": {"type": "number"}, "uniqueItems": True},
            [-0.0, -0],
            "duplicate_items",
        ),
        ({"type": "array", "uniqueItems": True}, [1, True], None),
        ({"type": "array", "uniqueItems": True}, [False, 0], None),
        ({"type": "array", "uniqueItems": False}, ["a", "a"], None),
        ({"type": "array"}, [1, {"a": 2}, True], None),
    ],
)
def test_numeric_equality_and_unconstrained_arrays(
    schema: dict[str, Any], value: Any, expected: str | None
) -> None:
    assert validate_structured_value(value, schema) == expected


def test_nested_enum_mismatch(structured_cases: dict[str, dict[str, Any]]) -> None:
    schema = structured_cases["P2-STRUCTURED-001"]["response_schema"]
    assert (
        validate_structured_value({"summary": "done", "status": "bad"}, schema)
        == "enum_mismatch"
    )


def test_nested_item_additional_property(
    structured_cases: dict[str, dict[str, Any]]
) -> None:
    schema = structured_cases["P2-STRUCTURED-002"]["response_schema"]
    value = [
        {"id": "a", "text": "x"},
        {"id": "b", "text": "y"},
        {"id": "c", "text": "z", "extra": 1},
    ]
    assert validate_structured_value(value, schema) == "additional_property"


_PROMPT = "Reply with one record."
_PROMPT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"b": {"type": "string"}, "a": {"type": "integer"}},
    "required": ["a", "b"],
}
_PROMPT_SCHEMA_JSON = (
    '{"properties":{"a":{"type":"integer"},"b":{"type":"string"}},'
    '"required":["a","b"],"type":"object"}'
)
_FIXED_INSTRUCTION = (
    "Return exactly one JSON value that conforms to the JSON Schema below. "
    "Do not include prose, explanations, or Markdown code fences."
)


def test_build_structured_messages_exact_content() -> None:
    messages = build_structured_messages(_PROMPT, _PROMPT_SCHEMA)

    assert len(messages) == 1
    assert isinstance(messages[0], HumanMessage)
    assert messages[0].content == (
        f"{_PROMPT}\n\n{_FIXED_INSTRUCTION}\n\n{_PROMPT_SCHEMA_JSON}"
    )


def test_build_structured_messages_preserves_prompt_and_is_deterministic() -> None:
    first = build_structured_messages(_PROMPT, _PROMPT_SCHEMA)
    second = build_structured_messages(_PROMPT, _PROMPT_SCHEMA)

    assert first[0].content.startswith(f"{_PROMPT}\n\n")
    assert first[0].content == second[0].content
    assert " " not in _PROMPT_SCHEMA_JSON


def test_build_structured_messages_rejects_invalid_schema() -> None:
    with pytest.raises(ValueError, match="unsupported keyword"):
        build_structured_messages(_PROMPT, {"type": "object", "pattern": "x"})


def test_build_structured_messages_is_provider_neutral() -> None:
    content = build_structured_messages(_PROMPT, _PROMPT_SCHEMA)[0].content.lower()
    for marker in ("google", "groq", "gemini", "gpt-oss", "with_structured_output"):
        assert marker not in content


@pytest.mark.parametrize("content", ["", "   ", "\n\t "])
def test_parse_structured_response_missing_output(content: str) -> None:
    response = _response(content)
    schema = {"type": "object"}

    result = parse_structured_response(response, schema)

    assert result.status is StructuredStatus.MISSING_OUTPUT
    assert result.reason == "empty_output"
    assert result.error == "empty output"
    assert result.value is None
    assert result.response is response


@pytest.mark.parametrize(
    "content",
    [
        '```json\n{"summary":"x","status":"ok"}\n```',
        'Here is the result: {"summary":"x","status":"ok"}',
        '{"summary":"x","status":"ok",}',
        '{"summary":"x","status":"ok"} {"extra":1}',
        '{"summary":"x","status":',
        "NaN",
        "Infinity",
        "-Infinity",
        '{"summary":"x","status":"ok","score":NaN}',
    ],
)
def test_parse_structured_response_rejects_non_json(content: str) -> None:
    response = _response(content)
    schema = {"type": "object"}

    result = parse_structured_response(response, schema)

    assert result.status is StructuredStatus.INVALID_JSON
    assert result.reason == "json_decode"
    assert result.value is None
    assert result.response is response


def test_parse_structured_response_error_is_sanitized() -> None:
    response = _response("SECRET_TOKEN is not JSON")
    result = parse_structured_response(response, {"type": "object"})

    assert "SECRET_TOKEN" not in str(result.error)


@pytest.mark.parametrize(
    ("case_id", "content", "reason"),
    [
        ("P2-STRUCTURED-001", '{"summary":5,"status":"ok"}', "type_mismatch"),
        ("P2-STRUCTURED-001", '{"summary":"x","status":"bad"}', "enum_mismatch"),
        ("P2-STRUCTURED-001", '{"summary":"x"}', "missing_required"),
        (
            "P2-STRUCTURED-001",
            '{"summary":"x","status":"ok","extra":1}',
            "additional_property",
        ),
        (
            "P2-STRUCTURED-002",
            '[{"id":"a","text":"x"},{"id":"b","text":"y"}]',
            "too_few_items",
        ),
        (
            "P2-STRUCTURED-002",
            '[{"id":"a","text":"x"},{"id":"b","text":"y"},'
            '{"id":"c","text":"z"},{"id":"d","text":"w"}]',
            "too_many_items",
        ),
        ("P2-STRUCTURED-009", '["alpha","beta","beta"]', "duplicate_items"),
        (
            "P2-STRUCTURED-006",
            '{"evidence":{"source_id":"cv-001","quote":"q","extra":1}}',
            "additional_property",
        ),
    ],
)
def test_parse_structured_response_schema_violation_reasons(
    case_id: str,
    content: str,
    reason: str,
    structured_cases: dict[str, dict[str, Any]],
) -> None:
    result = parse_structured_response(
        _response(content), structured_cases[case_id]["response_schema"]
    )

    assert result.status is StructuredStatus.SCHEMA_VIOLATION
    assert result.reason == reason
    assert result.value is None


def test_parse_structured_response_valid_and_response_identity(
    structured_cases: dict[str, dict[str, Any]]
) -> None:
    response = _response('{"summary":"x","status":"ok"}')
    schema = structured_cases["P2-STRUCTURED-001"]["response_schema"]

    result = parse_structured_response(response, schema)

    assert result.status is StructuredStatus.VALID
    assert result.value == {"summary": "x", "status": "ok"}
    assert result.response is response
    assert result.reason is None
    with pytest.raises(FrozenInstanceError):
        result.status = StructuredStatus.MISSING_OUTPUT  # type: ignore[misc]


def test_parse_structured_response_uses_content_not_raw_content() -> None:
    response = AdapterResponse(
        provider=CONFIG.provider,
        model_id=CONFIG.model_id,
        content='{"summary":"from-content","status":"ok"}',
        raw_content='{"summary":"from-raw","status":"bad"}',
    )
    schema = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "status": {"type": "string", "enum": ["ok"]},
        },
        "required": ["summary", "status"],
        "additionalProperties": False,
    }

    result = parse_structured_response(response, schema)

    assert result.value == {"summary": "from-content", "status": "ok"}
    assert response.raw_content == '{"summary":"from-raw","status":"bad"}'


def test_parse_structured_response_rejects_invalid_schema_before_content() -> None:
    with pytest.raises(ValueError, match="unsupported keyword"):
        parse_structured_response(
            _response("not JSON"), {"type": "object", "pattern": "x"}
        )


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('["delta","epsilon","zeta"]', StructuredStatus.VALID),
        ('["beta","alpha","gamma"]', StructuredStatus.SCHEMA_VIOLATION),
    ],
)
def test_semantic_ascending_lexicographic(
    content: str,
    expected: StructuredStatus,
    structured_cases: dict[str, dict[str, Any]],
) -> None:
    schema = structured_cases["P2-STRUCTURED-009"]["response_schema"]
    constraints = {"array_order": "ascending_lexicographic"}

    result = parse_structured_response(_response(content), schema, constraints)

    assert result.status is expected
    if expected is StructuredStatus.SCHEMA_VIOLATION:
        assert result.reason == "array_order"


def test_semantic_ordering_ignored_when_absent(
    structured_cases: dict[str, dict[str, Any]]
) -> None:
    schema = structured_cases["P2-STRUCTURED-009"]["response_schema"]
    result = parse_structured_response(_response('["beta","alpha","gamma"]'), schema)
    assert result.status is StructuredStatus.VALID


def test_semantic_constraints_none_is_accepted(
    structured_cases: dict[str, dict[str, Any]]
) -> None:
    schema = structured_cases["P2-STRUCTURED-009"]["response_schema"]
    result = parse_structured_response(
        _response('["beta","alpha","gamma"]'), schema, None
    )
    assert result.status is StructuredStatus.VALID


@pytest.mark.parametrize(
    ("schema", "content"),
    [
        ({"type": "object"}, '{"a":1}'),
        ({"type": "array"}, "[1,2]"),
    ],
)
def test_semantic_ordering_requires_string_array(
    schema: dict[str, Any], content: str
) -> None:
    result = parse_structured_response(
        _response(content), schema, {"array_order": "ascending_lexicographic"}
    )
    assert result.status is StructuredStatus.SCHEMA_VIOLATION
    assert result.reason == "array_order"


@pytest.mark.parametrize(
    "constraints",
    [
        {"unexpected": "value"},
        {"array_order": "descending"},
        {"array_order": None},
        ["array_order"],
        [],
        "",
        0,
    ],
)
def test_semantic_unknown_constraints_raise(
    constraints: Any, structured_cases: dict[str, dict[str, Any]]
) -> None:
    schema = structured_cases["P2-STRUCTURED-009"]["response_schema"]
    with pytest.raises(ValueError, match="semantic|array_order") as exc_info:
        parse_structured_response(_response('["a","b","c"]'), schema, constraints)
    assert "unexpected" not in str(exc_info.value)


def test_stable_reason_codes_are_complete_and_used(
    structured_cases: dict[str, dict[str, Any]]
) -> None:
    assert STABLE_REASON_CODES == frozenset(
        {
            "type_mismatch",
            "enum_mismatch",
            "missing_required",
            "additional_property",
            "too_few_items",
            "too_many_items",
            "duplicate_items",
            "empty_output",
            "json_decode",
            "array_order",
        }
    )

    schema = structured_cases["P2-STRUCTURED-009"]["response_schema"]
    results = [
        parse_structured_response(_response(""), schema),
        parse_structured_response(_response("not JSON"), schema),
        parse_structured_response(_response('["a","a","b"]'), schema),
        parse_structured_response(
            _response('["b","a","c"]'),
            schema,
            {"array_order": "ascending_lexicographic"},
        ),
    ]
    assert all(result.reason in STABLE_REASON_CODES for result in results)


class FakeAdapter:
    """Minimal ModelAdapter implementation with scripted responses."""

    def __init__(
        self,
        config: Any,
        response: AdapterResponse | None = None,
        error: Exception | None = None,
    ) -> None:
        self._config = config
        self.response = response
        self.error = error
        self.calls: list[tuple[list[Any], dict[str, Any]]] = []

    @property
    def config(self) -> Any:
        return self._config

    def invoke(self, messages: Any, *, tools: Any = None) -> AdapterResponse:
        self.calls.append((list(messages), {"tools": tools}))
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


def _adapter_response(config: Any, content: str) -> AdapterResponse:
    return AdapterResponse(
        provider=config.provider,
        model_id=config.model_id,
        content=content,
    )


def test_invoke_structured_success_uses_messages_and_no_tools(
    structured_cases: dict[str, dict[str, Any]]
) -> None:
    config = CANDIDATE_MODELS[0]
    schema = structured_cases["P2-STRUCTURED-001"]["response_schema"]
    response = _adapter_response(config, '{"summary":"x","status":"ok"}')
    adapter = FakeAdapter(config, response=response)

    result = invoke_structured(adapter, _PROMPT, schema)

    assert isinstance(adapter, ModelAdapter)
    assert result.status is StructuredStatus.VALID
    assert result.value == {"summary": "x", "status": "ok"}
    assert result.response is response
    assert len(adapter.calls) == 1
    messages, kwargs = adapter.calls[0]
    assert messages == build_structured_messages(_PROMPT, schema)
    assert kwargs == {"tools": None}


def test_invoke_structured_invalid_schema_skips_adapter() -> None:
    config = CANDIDATE_MODELS[0]
    adapter = FakeAdapter(config, response=_adapter_response(config, "{}"))

    with pytest.raises(ValueError, match="unsupported keyword"):
        invoke_structured(adapter, _PROMPT, {"type": "object", "pattern": "x"})

    assert adapter.calls == []


@pytest.mark.parametrize(
    ("constraints", "message"),
    [
        ({"array_order": None}, "unsupported array_order value"),
        (["array_order"], "semantic_constraints must be a mapping"),
        ([], "semantic_constraints must be a mapping"),
        ("", "semantic_constraints must be a mapping"),
        (0, "semantic_constraints must be a mapping"),
        ({"unexpected": "x"}, "unsupported semantic constraint(s) present"),
    ],
)
def test_invoke_structured_malformed_constraints_skip_adapter(
    constraints: Any,
    message: str,
    structured_cases: dict[str, dict[str, Any]],
) -> None:
    config = CANDIDATE_MODELS[0]
    schema = structured_cases["P2-STRUCTURED-009"]["response_schema"]
    adapter = FakeAdapter(
        config,
        response=_adapter_response(config, 'SECRET_TOKEN ["a","b","c"]'),
    )

    with pytest.raises(ValueError) as exc_info:
        invoke_structured(adapter, _PROMPT, schema, constraints)

    assert message in str(exc_info.value)
    assert "SECRET_TOKEN" not in str(exc_info.value)
    assert "unexpected" not in str(exc_info.value)
    assert adapter.calls == []


def test_invoke_structured_accepts_empty_constraints(
    structured_cases: dict[str, dict[str, Any]]
) -> None:
    config = CANDIDATE_MODELS[0]
    schema = structured_cases["P2-STRUCTURED-001"]["response_schema"]
    response = _adapter_response(config, '{"summary":"x","status":"ok"}')
    adapter = FakeAdapter(config, response=response)

    result = invoke_structured(adapter, _PROMPT, schema, {})

    assert result.status is StructuredStatus.VALID
    assert result.value == {"summary": "x", "status": "ok"}
    assert result.response is response
    assert len(adapter.calls) == 1


@pytest.mark.parametrize(
    ("content", "status", "reason"),
    [
        ('{"summary":5,"status":"ok"}', StructuredStatus.SCHEMA_VIOLATION, "type_mismatch"),
        ("not JSON", StructuredStatus.INVALID_JSON, "json_decode"),
        ("", StructuredStatus.MISSING_OUTPUT, "empty_output"),
    ],
)
def test_invoke_structured_status_paths(
    content: str,
    status: StructuredStatus,
    reason: str,
    structured_cases: dict[str, dict[str, Any]],
) -> None:
    config = CANDIDATE_MODELS[0]
    schema = structured_cases["P2-STRUCTURED-001"]["response_schema"]
    response = _adapter_response(config, content)
    adapter = FakeAdapter(config, response=response)

    result = invoke_structured(adapter, _PROMPT, schema)

    assert result.status is status
    assert result.reason == reason
    assert result.reason in STABLE_REASON_CODES
    assert result.response is response
    assert result.value is None


@pytest.mark.parametrize(
    ("content", "status", "reason"),
    [
        ('["alpha","beta","gamma"]', StructuredStatus.VALID, None),
        ('["delta","epsilon","zeta"]', StructuredStatus.VALID, None),
        (
            '["beta","alpha","gamma"]',
            StructuredStatus.SCHEMA_VIOLATION,
            "array_order",
        ),
    ],
)
def test_invoke_structured_semantic_ordering(
    content: str,
    status: StructuredStatus,
    reason: str | None,
    structured_cases: dict[str, dict[str, Any]],
) -> None:
    config = CANDIDATE_MODELS[0]
    schema = structured_cases["P2-STRUCTURED-009"]["response_schema"]
    response = _adapter_response(config, content)
    adapter = FakeAdapter(config, response=response)

    result = invoke_structured(
        adapter,
        _PROMPT,
        schema,
        {"array_order": "ascending_lexicographic"},
    )

    assert result.status is status
    assert result.reason == reason
    assert result.response is response
    if status is StructuredStatus.SCHEMA_VIOLATION:
        assert result.status is StructuredStatus.SCHEMA_VIOLATION
        assert result.reason == "array_order"
        assert result.value is None
    else:
        assert result.value is not None
    if reason is not None:
        assert reason in STABLE_REASON_CODES


def test_invoke_structured_propagates_model_invocation_error_identity(
    structured_cases: dict[str, dict[str, Any]]
) -> None:
    config = CANDIDATE_MODELS[0]
    schema = structured_cases["P2-STRUCTURED-001"]["response_schema"]
    error = ModelInvocationError(
        ErrorInfo(
            category=ErrorCategory.AUTHENTICATION,
            message="Authentication failed.",
            exception_type="AuthError",
            status_code=401,
            retryable=False,
        ),
        attempts=1,
    )
    adapter = FakeAdapter(config, error=error)

    with pytest.raises(ModelInvocationError) as exc_info:
        invoke_structured(adapter, _PROMPT, schema)

    assert exc_info.value is error
    assert len(adapter.calls) == 1


@pytest.mark.parametrize("config", CANDIDATE_MODELS)
def test_invoke_structured_is_provider_neutral(
    config: Any, structured_cases: dict[str, dict[str, Any]]
) -> None:
    schema = structured_cases["P2-STRUCTURED-001"]["response_schema"]
    response = _adapter_response(config, '{"summary":"x","status":"ok"}')
    adapter = FakeAdapter(config, response=response)

    result = invoke_structured(adapter, _PROMPT, schema)

    assert result.status is StructuredStatus.VALID
    assert result.value == {"summary": "x", "status": "ok"}
    assert result.response is response
    assert adapter.calls[0][0] == build_structured_messages(_PROMPT, schema)
    assert result.response.provider is config.provider
