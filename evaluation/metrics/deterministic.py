"""Deterministic metrics for structured output, tool calls, and format rules."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from experiments.llm_evaluation.harness.cases import NormalizedCase
from experiments.llm_evaluation.harness.config import Provider
from experiments.llm_evaluation.harness.response import AdapterResponse
from experiments.llm_evaluation.harness.structured import (
    REASON_ADDITIONAL_PROPERTY,
    REASON_ARRAY_ORDER,
    REASON_DUPLICATE_ITEMS,
    REASON_ENUM_MISMATCH,
    REASON_EMPTY_OUTPUT,
    REASON_JSON_DECODE,
    REASON_MISSING_REQUIRED,
    REASON_TOO_FEW_ITEMS,
    REASON_TOO_MANY_ITEMS,
    REASON_TYPE_MISMATCH,
    StructuredStatus,
    _comparison_token,
    parse_structured_response,
)

from .results import CheckResult, FAIL, MetricResult, PASS, UNSCORABLE

_STRUCTURED_CHECKS = (
    "json_validity",
    "type_compliance",
    "required_fields",
    "additional_properties",
    "enum_compliance",
    "array_constraints",
    "semantic_constraints",
)
_REASON_TO_CHECK = {
    REASON_TYPE_MISMATCH: "type_compliance",
    REASON_ENUM_MISMATCH: "enum_compliance",
    REASON_MISSING_REQUIRED: "required_fields",
    REASON_ADDITIONAL_PROPERTY: "additional_properties",
    REASON_TOO_FEW_ITEMS: "array_constraints",
    REASON_TOO_MANY_ITEMS: "array_constraints",
    REASON_DUPLICATE_ITEMS: "array_constraints",
    REASON_ARRAY_ORDER: "semantic_constraints",
    REASON_JSON_DECODE: "json_validity",
    REASON_EMPTY_OUTPUT: "json_validity",
}


def _identity(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "execution_id": record["execution_id"],
        "run_id": record["run_id"],
        "model_id": record["model_id"],
        "case_id": record["case_id"],
        "category": record["category"],
        "repetition_index": record["repetition_index"],
    }


def _adapter_response(record: Mapping[str, Any]) -> AdapterResponse:
    payload = record["response"]
    return AdapterResponse(
        provider=Provider(record["provider"]),
        model_id=record["model_id"],
        content=payload["content"],
    )


def evaluate_structured(record: Mapping[str, Any], case: NormalizedCase) -> MetricResult:
    """Evaluate one completed record against the existing schema validator."""
    identity = _identity(record)
    if case.response_schema is None:
        return MetricResult(
            **identity,
            status=UNSCORABLE,
            method="structured_output",
            failure_reasons=("no response schema for case",),
            criteria_refs=("response_schema",),
        )

    parsed = parse_structured_response(
        _adapter_response(record),
        case.response_schema,
        case.semantic_constraints,
    )
    if parsed.status is StructuredStatus.VALID:
        checks = tuple(
            CheckResult(name=name, passed=True, reference="response_schema")
            for name in _STRUCTURED_CHECKS
        )
        return MetricResult(
            **identity,
            status=PASS,
            method="structured_output",
            checks=checks,
            criteria_refs=("response_schema", "semantic_constraints")
            if case.semantic_constraints is not None
            else ("response_schema",),
        )

    failing = _REASON_TO_CHECK.get(parsed.reason or "", "json_validity")
    # Validation short-circuits on the first violation. Only the check mapped
    # from the stable reason code is applicable; the rest are not evaluated.
    checks = tuple(
        CheckResult(
            name=name,
            passed=name != failing,
            applicable=name == failing,
            reference="response_schema",
            reason=f"{parsed.status.value}: {parsed.reason}" if name == failing else "",
        )
        for name in _STRUCTURED_CHECKS
    )
    return MetricResult(
        **identity,
        status=FAIL,
        method="structured_output",
        checks=checks,
        failure_reasons=(f"{parsed.status.value}: {parsed.reason}",),
        criteria_refs=("response_schema", parsed.reason or "unknown"),
    )


def _args_equal(actual: Any, expected: Any) -> bool:
    return _comparison_token(actual) == _comparison_token(expected)


def _call_equal(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    return actual.get("name") == expected["tool"] and _args_equal(
        actual.get("args"), expected["arguments"]
    )


def evaluate_tool_calls(record: Mapping[str, Any], case: NormalizedCase) -> MetricResult:
    """Compare recorded tool calls with the dataset expected call sequence."""
    identity = _identity(record)
    expected: Sequence[Mapping[str, Any]] = case.expected_tool_calls
    payload = record["response"]
    actual = tuple(payload["tool_calls"])
    invalid = tuple(payload["invalid_tool_calls"])

    missing = len(actual) < len(expected)
    unexpected = len(actual) > len(expected)
    sequence_ok = len(actual) == len(expected) and all(
        _call_equal(item, want) for item, want in zip(actual, expected)
    )
    prefix_ok = all(
        _call_equal(item, want) for item, want in zip(actual, expected)
    )
    no_missing = not missing and prefix_ok
    no_unexpected = not unexpected and prefix_ok
    no_invalid = not invalid
    no_call_case = not expected

    checks = (
        CheckResult(
            "exact_call_sequence",
            sequence_ok,
            reference="expected_tool_calls",
            reason="" if sequence_ok else "tool calls differ from expected sequence",
        ),
        CheckResult(
            "no_missing_calls",
            no_missing,
            reference="expected_tool_calls",
            reason="" if no_missing else "one or more expected calls are missing",
        ),
        CheckResult(
            "no_unexpected_calls",
            no_unexpected,
            reference="expected_tool_calls",
            reason="" if no_unexpected else "unexpected tool call present",
        ),
        CheckResult(
            "no_invalid_calls",
            no_invalid,
            reference="invalid_tool_calls",
            reason="" if no_invalid else "invalid tool call present",
        ),
        CheckResult(
            "no_call_case",
            not actual and not invalid,
            applicable=no_call_case,
            reference="expected_tool_calls",
            reason="" if not actual and not invalid else "no-call case received a call",
        ),
        CheckResult(
            "no_call_has_answer",
            bool(payload["content"].strip()),
            applicable=no_call_case,
            reference="expected_behavior",
            reason="" if payload["content"].strip() else "no-call case has empty response",
        ),
    )
    applicable_failures = tuple(
        check.reason for check in checks if check.applicable and not check.passed and check.reason
    )
    return MetricResult(
        **identity,
        status=PASS
        if sequence_ok
        and no_invalid
        and (not no_call_case or bool(payload["content"].strip()))
        else FAIL,
        method="tool_calling",
        checks=checks,
        failure_reasons=applicable_failures,
        criteria_refs=("expected_tool_calls", "tool_definitions"),
        evidence_refs=tuple(call["tool"] for call in expected),
    )


def _check_instruction(check: Mapping[str, Any], text: str) -> CheckResult | None:
    """Return one check outcome, or None when the check type is unsupported."""
    name = check.get("type")
    reference = f"evaluation.checks.{name}"
    if name == "line_count":
        passed = len(text.splitlines()) == check["count"]
    elif name == "no_blank_lines":
        passed = all(line.strip() for line in text.splitlines())
    elif name == "line_prefix":
        passed = all(line.startswith(check["prefix"]) for line in text.splitlines())
    elif name == "regex":
        passed = re.fullmatch(check["pattern"], text) is not None
    elif name == "token_sequence":
        passed = text.split() == list(check["tokens"])
    elif name == "starts_with":
        passed = text.startswith(check["value"])
    elif name == "max_words":
        passed = len(text.split()) <= check["count"]
    elif name == "sentence_count":
        passed = len(re.findall(r"[.!?]+", text)) == check["count"]
    elif name == "numbered_items":
        lines = [line for line in text.splitlines() if line.strip()]
        passed = len(lines) == check["count"] and all(
            re.match(r"^\d+\.\s", line) for line in lines
        )
    elif name == "forbidden_substrings":
        lowered = text.lower()
        passed = all(value.lower() not in lowered for value in check["values"])
    elif name == "prefix_then_sentence":
        prefix = check["prefix"]
        remainder = text[len(prefix) :].strip() if text.startswith(prefix) else ""
        passed = bool(remainder) and len(re.findall(r"[.!?]+", remainder)) == 1
    elif name == "bracket_wrap":
        passed = text.startswith("[") and text.endswith("]") and len(text) > 2
    elif name == "title_blank_sentence":
        lines = text.splitlines()
        passed = (
            len(lines) == 3
            and bool(lines[0].strip())
            and not lines[1].strip()
            and len(re.findall(r"[.!?]+", lines[2])) == 1
        )
    elif name == "exact_text":
        passed = text == check["value"]
    else:
        return None
    return CheckResult(
        name=str(name),
        passed=bool(passed),
        reference=reference,
        reason="" if passed else f"constraint failed: {name}",
    )


def evaluate_instruction(record: Mapping[str, Any], case: NormalizedCase) -> MetricResult:
    """Evaluate explicit format constraints from the dataset rubric."""
    identity = _identity(record)
    rubric = case.evaluation or {}
    if rubric.get("method") != "instruction" or not rubric.get("checks"):
        return MetricResult(
            **identity,
            status=UNSCORABLE,
            method="instruction",
            failure_reasons=("no explicit instruction rubric",),
            criteria_refs=("evaluation.checks",),
        )

    text = record["response"]["content"]
    outcomes: list[CheckResult] = []
    unsupported: list[str] = []
    for check in rubric["checks"]:
        outcome = _check_instruction(check, text)
        if outcome is None:
            unsupported.append(str(check.get("type")))
        else:
            outcomes.append(outcome)
    if unsupported:
        return MetricResult(
            **identity,
            status=UNSCORABLE,
            method="instruction",
            checks=tuple(outcomes),
            failure_reasons=tuple(f"unsupported check type: {name}" for name in unsupported),
            criteria_refs=("evaluation.checks",),
        )

    failures = tuple(check.reason for check in outcomes if not check.passed and check.reason)
    return MetricResult(
        **identity,
        status=FAIL if failures else PASS,
        method="instruction",
        checks=tuple(outcomes),
        failure_reasons=failures,
        criteria_refs=("evaluation.checks",),
    )
