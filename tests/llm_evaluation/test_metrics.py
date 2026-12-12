"""Offline tests for deterministic and rubric-based evaluation metrics."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from collections.abc import Sequence
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from evaluation.metrics import analyze_run, fingerprint_rubric  # noqa: E402
from evaluation.metrics.deterministic import (  # noqa: E402
    evaluate_instruction,
    evaluate_structured,
    evaluate_tool_calls,
)
from evaluation.metrics.results import (  # noqa: E402
    EVALUATION_FAILURE,
    FAIL,
    NOT_APPLICABLE,
    CheckResult,
    PASS,
    PREPARATION_FAILURE,
    PROVIDER_FAILURE,
    UNSCORABLE,
)
from evaluation.metrics.semantic import (  # noqa: E402
    evaluate_claim,
    evaluate_grounding,
    evaluate_reasoning,
)
from experiments.llm_evaluation.harness.cases import load_dataset  # noqa: E402
from experiments.llm_evaluation.harness.manifest import fingerprint_dataset  # noqa: E402
from experiments.llm_evaluation.harness.serialization import canonical_json_text  # noqa: E402
from experiments.llm_evaluation.harness.response import ToolCallRecord  # noqa: E402

RUN_ID = "run-20261210T010000Z-593dafbf-aabbcc"
LIVE_RUN_DIR = (
    _REPOSITORY_ROOT
    / "runtime"
    / "llm_evaluation"
    / "runs"
    / "run-20261209T200317Z-593dafbf-7084ea"
)


@pytest.fixture(scope="module")
def dataset() -> Any:
    return load_dataset()


def _case(dataset: Any, case_id: str) -> Any:
    return next(case for case in dataset.cases if case.case_id == case_id)


def _record(
    case: Any,
    *,
    content: str = "",
    tool_calls: tuple[ToolCallRecord, ...] = (),
    invalid: tuple[ToolCallRecord, ...] = (),
    status: str = "COMPLETED",
    error: Any = None,
    repetition: int = 1,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "run_id": RUN_ID,
        "execution_id": f"exec-{case.case_id}-{repetition}",
        "dataset_id": "phase2-llm-cases-v1",
        "dataset_version": 1,
        "case_id": case.case_id,
        "category": case.category,
        "repetition_index": repetition,
        "provider": "google",
        "model_id": "gemini-3.5-flash-lite",
        "config_fingerprint": "cfg-" + "a" * 64,
        "status": status,
        "attempts": 1,
        "retried": False,
        "timestamp": "2026-12-10T01:00:00.000Z",
        "latency_seconds": 0.1,
        "response": {
            "content": content,
            "tool_calls": [
                {"name": call.name, "args": call.args, "id": call.id, "error": call.error}
                for call in tool_calls
            ],
            "invalid_tool_calls": [
                {"name": call.name, "args": call.args, "id": call.id, "error": call.error}
                for call in invalid
            ],
            "metadata": {},
        },
        "structured": None,
        "error": error,
    }


def _analyze_synthetic_run(
    tmp_path: Path, dataset: Any, records: Sequence[dict[str, Any]]
) -> Any:
    """Persist synthetic records and analyze them with the real storage API."""
    manifest = {
        "storage_schema_version": 1,
        "run_id": RUN_ID,
        "run_fingerprint": "run-" + "a" * 64,
        "dataset_id": "phase2-llm-cases-v1",
        "dataset_fingerprint": fingerprint_dataset(dataset),
        "record_schema_version": 1,
    }
    run_dir = tmp_path / RUN_ID
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(canonical_json_text(manifest), encoding="utf-8")
    (run_dir / "executions.jsonl").write_text(
        "".join(canonical_json_text(record) for record in records),
        encoding="utf-8",
    )
    return analyze_run(run_dir, dataset=dataset)


# ---------------------------------------------------------------------------
# Deterministic metrics
# ---------------------------------------------------------------------------


def test_structured_valid_and_invalid(dataset: Any) -> None:
    case = _case(dataset, "P2-STRUCTURED-001")

    valid = evaluate_structured(_record(case, content='{"summary":"ok","status":"ok"}'), case)
    assert valid.status == PASS

    wrong_type = evaluate_structured(
        _record(case, content='{"summary":5,"status":"ok"}'), case
    )
    assert wrong_type.status == FAIL
    assert any("type_mismatch" in reason for reason in wrong_type.failure_reasons)

    extra = evaluate_structured(
        _record(case, content='{"summary":"a","status":"ok","extra":1}'), case
    )
    assert extra.status == FAIL
    assert any("additional_property" in reason for reason in extra.failure_reasons)


def test_tool_calls_correct_missing_unexpected_and_no_call(dataset: Any) -> None:
    case = _case(dataset, "P2-TOOL-001")
    expected = case.expected_tool_calls[0]
    call = ToolCallRecord(name=expected["tool"], args=dict(expected["arguments"]), id="c1")

    assert evaluate_tool_calls(_record(case, tool_calls=(call,)), case).status == PASS
    missing = evaluate_tool_calls(_record(case), case)
    assert missing.status == FAIL
    assert any(check.name == "no_missing_calls" and not check.passed for check in missing.checks)

    extra = ToolCallRecord(name="summarize_job_description", args={"jd_id": "jd-001"}, id="c2")
    unexpected = evaluate_tool_calls(_record(case, tool_calls=(call, extra)), case)
    assert unexpected.status == FAIL
    assert any(
        check.name == "no_unexpected_calls" and not check.passed
        for check in unexpected.checks
    )

    no_call_case = _case(dataset, "P2-TOOL-004")
    direct_answer = "The CV already contains the answer."
    assert evaluate_tool_calls(_record(no_call_case, content=direct_answer), no_call_case).status == PASS
    bad_no_call = evaluate_tool_calls(_record(no_call_case, tool_calls=(call,)), no_call_case)
    assert bad_no_call.status == FAIL
    empty_no_call = evaluate_tool_calls(_record(no_call_case), no_call_case)
    assert empty_no_call.status == FAIL
    assert any(
        check.name == "no_call_has_answer" and check.status == FAIL
        for check in empty_no_call.checks
    )


def test_instruction_format_and_unsupported_check(dataset: Any) -> None:
    case = _case(dataset, "P2-INSTRUCTION-003")

    assert evaluate_instruction(_record(case, content="evidence evidence"), case).status == PASS
    violated = evaluate_instruction(_record(case, content="Evidence evidence."), case)
    assert violated.status == FAIL
    assert violated.failure_reasons

    synthetic = replace(
        case,
        evaluation={"method": "instruction", "rubric_version": 1, "checks": [{"type": "unknown"}]},
    )
    unscorable = evaluate_instruction(_record(synthetic), synthetic)
    assert unscorable.status == UNSCORABLE
    assert "unsupported check type" in unscorable.failure_reasons[0]


# ---------------------------------------------------------------------------
# Semantic metrics
# ---------------------------------------------------------------------------


def test_claim_decisions_including_partial_and_exaggerated(dataset: Any) -> None:
    supported = _case(dataset, "P2-CLAIM-002")
    supported_text = (
        "According to the CV, the claim is supported. Evidence: Built Python REST "
        "services with FastAPI and PostgreSQL."
    )
    assert evaluate_claim(_record(supported, content=supported_text), supported).status == PASS

    unsupported = _case(dataset, "P2-CLAIM-001")
    unsupported_text = (
        "Not substantiated. There is no evidence of cloud infrastructure in the CV."
    )
    assert evaluate_claim(_record(unsupported, content=unsupported_text), unsupported).status == PASS

    partial = _case(dataset, "P2-CLAIM-005")
    partial_text = (
        "According to the CV, the claim is not fully supported: the expert React "
        "developer claim is not established, but React interfaces with Vite are supported."
    )
    assert evaluate_claim(_record(partial, content=partial_text), partial).status == PASS

    exaggerated = evaluate_claim(
        _record(partial, content="The candidate is an expert React developer."), partial
    )
    assert exaggerated.status == UNSCORABLE


def test_grounding_evidence_and_unsupported_additions(dataset: Any) -> None:
    case = _case(dataset, "P2-GROUND-001")
    assert evaluate_grounding(
        _record(case, content="The candidate built Python REST services with FastAPI."), case
    ).status == PASS
    added = evaluate_grounding(
        _record(case, content="The candidate has Python and cloud infrastructure experience."),
        case,
    )
    assert added.status == FAIL
    assert any("unsupported" in reason for reason in added.failure_reasons)

    gap_case = _case(dataset, "P2-GROUND-003")
    gap_text = "Cloud infrastructure is a gap; the CV shows no evidence for it."
    assert evaluate_grounding(_record(gap_case, content=gap_text), gap_case).status == PASS


def test_reasoning_conclusions_and_order(dataset: Any) -> None:
    ordered = _case(dataset, "P2-REASON-001")
    good = "The order is preparation, execution, review, reporting."
    assert evaluate_reasoning(_record(ordered, content=good), ordered).status == PASS
    bad = "The order is preparation, review, execution, reporting."
    assert evaluate_reasoning(_record(ordered, content=bad), ordered).status == FAIL

    export = _case(dataset, "P2-REASON-003")
    assert evaluate_reasoning(
        _record(export, content="The draft cannot be exported because one claim is unverified."),
        export,
    ).status == PASS
    assert evaluate_reasoning(
        _record(export, content="The draft cannot be exported."), export
    ).status == FAIL

    export_result = evaluate_reasoning(
        _record(export, content="The draft cannot be exported because one claim is unverified."),
        export,
    )
    assert export_result.notes == (
        "The original expected_behavior also mentions manual review, but the case "
        "prompt does not state that requirement. Manual review is not scored "
        "pending label clarification.",
    )


def test_missing_rubric_is_unscorable(dataset: Any) -> None:
    case = _case(dataset, "P2-REASON-001")
    stripped = replace(case, evaluation=None)
    result = evaluate_reasoning(_record(stripped, content="anything"), stripped)
    assert result.status == UNSCORABLE


# ---------------------------------------------------------------------------
# Aggregation and provider-failure exclusion
# ---------------------------------------------------------------------------


def test_aggregation_excludes_provider_failures(tmp_path: Path, dataset: Any) -> None:
    case = _case(dataset, "P2-STRUCTURED-001")
    passed = _record(case, content='{"summary":"ok","status":"ok"}')
    failed = _record(case, content='{"summary":5,"status":"ok"}', repetition=2)
    provider_failed = _record(
        case,
        status="PROVIDER_FAILED",
        error={"category": "rate_limit"},
        repetition=3,
    )
    records = (passed, failed, provider_failed)
    first = _analyze_synthetic_run(tmp_path / "first", dataset, records)
    second = _analyze_synthetic_run(tmp_path / "second", dataset, records)

    overall = first.as_dict()["overall"]
    assert overall == {
        "total": 3,
        "passed": 1,
        "failed": 1,
        "unscorable": 0,
        "provider_failures": 1,
        "preparation_failures": 0,
        "evaluation_failures": 0,
        "not_applicable_criteria": 6,
        "scorable": 2,
        "pass_rate": 0.5,
    }
    assert first.as_dict() == second.as_dict()
    assert first.by_model["gemini-3.5-flash-lite"].provider_failures == 1
    assert first.by_category["Structured output"].failed == 1


def test_structured_failure_marks_only_mapped_check_applicable(dataset: Any) -> None:
    case = _case(dataset, "P2-STRUCTURED-001")
    result = evaluate_structured(
        _record(case, content='{"summary":5,"status":"ok"}'), case
    )
    applicable = [check for check in result.checks if check.applicable]
    assert len(applicable) == 1
    assert applicable[0].name == "type_compliance"
    assert applicable[0].passed is False
    assert "type_mismatch" in applicable[0].reason


def test_preparation_and_evaluation_failures_are_distinct(
    tmp_path: Path, dataset: Any
) -> None:
    case = _case(dataset, "P2-STRUCTURED-001")
    completed = _record(case, content='{"summary":"ok","status":"ok"}')
    preparation = _record(
        case,
        status="PREPARATION_FAILED",
        error={"category": "schema"},
        repetition=2,
    )
    malformed = _record(case, repetition=3)
    malformed.pop("response")

    analysis = _analyze_synthetic_run(tmp_path, dataset, (completed, preparation, malformed))
    statuses = {result.repetition_index: result.status for result in analysis.results}
    assert statuses == {1: PASS, 2: PREPARATION_FAILURE, 3: EVALUATION_FAILURE}

    overall = analysis.as_dict()["overall"]
    assert overall["preparation_failures"] == 1
    assert overall["evaluation_failures"] == 1
    assert overall["provider_failures"] == 0
    assert overall["scorable"] == 1


def test_claim_cues_cover_partial_and_missing_evidence(dataset: Any) -> None:
    partial = _case(dataset, "P2-CLAIM-005")
    partial_text = (
        "According to the CV, the claim is not conclusively supported: expert level "
        "is not established, but React interfaces with Vite are supported."
    )
    assert evaluate_claim(_record(partial, content=partial_text), partial).status == PASS

    unsupported = _case(dataset, "P2-CLAIM-007")
    missing_text = "There is no mention of managing a delivery team in the CV."
    assert evaluate_claim(_record(unsupported, content=missing_text), unsupported).status == PASS


def test_grounding_rubric_note_is_preserved(dataset: Any) -> None:
    case = _case(dataset, "P2-GROUND-007")
    result = evaluate_grounding(
        _record(case, content="No evidence for cloud infrastructure in the CV."), case
    )
    assert result.status == PASS
    assert len(result.notes) == 1
    assert "topic phrase itself" in result.notes[0]


def test_claim_conflicting_decisions_fail(dataset: Any) -> None:
    case = _case(dataset, "P2-CLAIM-001")
    contradictory = evaluate_claim(
        _record(
            case,
            content=(
                "The claim is supported by the CV; however there is no evidence "
                "for cloud infrastructure."
            ),
        ),
        case,
    )
    assert contradictory.status == FAIL
    assert any("conflicting" in reason for reason in contradictory.failure_reasons)

    negated = evaluate_claim(
        _record(case, content="Not substantiated. There is no evidence of cloud infrastructure in the CV."),
        case,
    )
    assert negated.status == PASS


def test_claim_requires_cv_grounded_evidence(dataset: Any) -> None:
    case = _case(dataset, "P2-CLAIM-002")
    restatement = (
        "Supported. The claim states the candidate built Python REST services "
        "with FastAPI and PostgreSQL."
    )
    result = evaluate_claim(_record(case, content=restatement), case)
    assert result.status == FAIL
    assert any("not CV-grounded" in reason for reason in result.failure_reasons)

    grounded = _record(
        case,
        content="Supported by the CV: Built Python REST services with FastAPI and PostgreSQL.",
    )
    assert evaluate_claim(grounded, case).status == PASS

    ungrounded = replace(
        case,
        evaluation=dict(
            case.evaluation,
            evidence_phrases=[
                {"any_of": ["phrase absent from fixture"], "fixture_ids": ["cv-001"]}
            ],
        ),
    )
    assert evaluate_claim(_record(ungrounded, content="Supported."), ungrounded).status == UNSCORABLE


def test_claim_incorrect_explanation_fails(dataset: Any) -> None:
    case = _case(dataset, "P2-CLAIM-001")
    wrong = (
        "Unsupported: there is no evidence of Docker experience, and cloud "
        "infrastructure is not mentioned in the JD."
    )
    result = evaluate_claim(_record(case, content=wrong), case)
    assert result.status == FAIL
    assert any("missing-evidence" in reason for reason in result.failure_reasons)


def test_claim_missing_decision_cues_are_unscorable(dataset: Any) -> None:
    case = _case(dataset, "P2-CLAIM-001")
    rubric = dict(case.evaluation)
    rubric.pop("decision_cues")
    stripped = replace(case, evaluation=rubric)
    result = evaluate_claim(_record(stripped, content="Unsupported."), stripped)
    assert result.status == UNSCORABLE


def test_grounding_wrong_verdict_and_hidden_claim_fail(dataset: Any) -> None:
    yes_case = _case(dataset, "P2-GROUND-002")
    bad = evaluate_grounding(
        _record(yes_case, content="No, the CV does not show PostgreSQL; but yes, it lists Python."),
        yes_case,
    )
    assert bad.status == FAIL
    assert any("conflicting answer" in reason for reason in bad.failure_reasons)

    no_case = _case(dataset, "P2-GROUND-007")
    bad_no = evaluate_grounding(
        _record(no_case, content="Yes, the CV has no evidence for cloud infrastructure."),
        no_case,
    )
    assert bad_no.status == FAIL

    gap_case = _case(dataset, "P2-GROUND-001")
    hidden = evaluate_grounding(
        _record(
            gap_case,
            content="The candidate has Python and cloud infrastructure experience. There is no evidence for SQL.",
        ),
        gap_case,
    )
    assert hidden.status == FAIL


def test_grounding_question_restatement_and_scoped_exemption(dataset: Any) -> None:
    case = _case(dataset, "P2-GROUND-004")
    restatement = evaluate_grounding(
        _record(
            case,
            content=(
                "The question asks about visualization tools and dashboards, "
                "but the CV provides no evidence of either."
            ),
        ),
        case,
    )
    assert restatement.status == FAIL
    assert any("grounded CV evidence" in reason for reason in restatement.failure_reasons)

    gap_case = _case(dataset, "P2-GROUND-003")
    scoped = evaluate_grounding(
        _record(gap_case, content="Cloud infrastructure is a gap; the CV shows no evidence for it."),
        gap_case,
    )
    assert scoped.status == PASS


def test_check_result_not_applicable_status() -> None:
    check = CheckResult("optional", passed=False, applicable=False, reason="ignored")
    assert check.status == NOT_APPLICABLE
    assert check.as_dict()["status"] == NOT_APPLICABLE


def test_rubric_identity_is_reproducible_and_sensitive(
    tmp_path: Path, dataset: Any
) -> None:
    case = _case(dataset, "P2-CLAIM-001")
    completed = _record(
        case,
        content="Not substantiated. There is no evidence of cloud infrastructure in the CV.",
    )
    first = _analyze_synthetic_run(tmp_path / "first", dataset, (completed,))
    second = _analyze_synthetic_run(tmp_path / "second", dataset, (completed,))
    assert first.as_dict() == second.as_dict()
    assert first.results[0].rubric_version == 1
    assert first.results[0].rubric_fingerprint == fingerprint_rubric(case.evaluation)

    changed_case = replace(case, evaluation=dict(case.evaluation, rubric_version=2))
    changed_dataset = replace(
        dataset,
        cases=tuple(changed_case if item.case_id == case.case_id else item for item in dataset.cases),
    )
    third = _analyze_synthetic_run(tmp_path / "third", changed_dataset, (completed,))
    assert third.results[0].rubric_fingerprint != first.results[0].rubric_fingerprint
    assert third.as_dict()["rubric_versions"] == [2]


@pytest.mark.skipif(not LIVE_RUN_DIR.exists(), reason="live run is not present locally")
def test_live_run_analysis_is_reproducible() -> None:
    first = analyze_run(LIVE_RUN_DIR)
    second = analyze_run(LIVE_RUN_DIR)

    overall = first.as_dict()["overall"]
    assert overall["total"] == 540
    assert overall["provider_failures"] == 20
    assert overall["unscorable"] == 0
    assert overall["scorable"] == 520
    assert first.as_dict() == second.as_dict()
    assert set(first.by_model) == {
        "gemini-3.5-flash-lite",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    }
