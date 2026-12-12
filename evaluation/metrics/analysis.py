"""Offline analysis of persisted evaluation runs using the metrics layer."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from experiments.llm_evaluation.harness.cases import EvaluationDataset, load_dataset
from experiments.llm_evaluation.harness.manifest import fingerprint_dataset
from experiments.llm_evaluation.harness.storage import read_manifest, read_records

from .deterministic import (
    evaluate_instruction,
    evaluate_structured,
    evaluate_tool_calls,
)
from .results import (
    EVALUATION_FAILURE,
    PREPARATION_FAILURE,
    PROVIDER_FAILURE,
    SCORING_METHOD_VERSION,
    UNSCORABLE,
    CountSummary,
    MetricResult,
    RunAnalysis,
    fingerprint_rubric,
    summarize,
)
from .semantic import evaluate_claim, evaluate_grounding, evaluate_reasoning

_LIMITATIONS = (
    "Provider failures are excluded from answer-quality scoring.",
    "Semantic rubrics use explicit dataset labels and lexical phrase checks; "
    "they are not a semantic judge.",
    "Evidence references are phrase-based and do not prove the cited text was "
    "understood correctly.",
    "No universal weighted score is produced; categories are reported separately.",
    "Dataset fingerprint identifies execution inputs; rubric fingerprint identifies scoring definitions.",
)

_CATEGORY_EVALUATORS = {
    "Structured output": evaluate_structured,
    "Tool calling": evaluate_tool_calls,
    "Instruction following": evaluate_instruction,
    "Reasoning": evaluate_reasoning,
    "Grounding": evaluate_grounding,
    "Claim verification": evaluate_claim,
}


def _execution_failure(record: dict[str, Any]) -> MetricResult:
    """Classify a non-completed execution without treating it as an answer."""
    error = record.get("error") or {}
    category = error.get("category", "unknown")
    provider_failed = record["status"] == "PROVIDER_FAILED"
    stage = "provider" if provider_failed else "preparation"
    return MetricResult(
        execution_id=record["execution_id"],
        run_id=record["run_id"],
        model_id=record["model_id"],
        case_id=record["case_id"],
        category=record["category"],
        repetition_index=record["repetition_index"],
        status=PROVIDER_FAILURE if provider_failed else PREPARATION_FAILURE,
        method="execution_reliability",
        failure_reasons=(f"{stage} failure: {category}",),
        criteria_refs=(
            ("provider_execution",) if provider_failed else ("preparation_execution",)
        ),
    )


def _evaluation_failure(record: dict[str, Any], exc: Exception) -> MetricResult:
    """Report a metric error without echoing untrusted response content."""
    return MetricResult(
        execution_id=record["execution_id"],
        run_id=record["run_id"],
        model_id=record["model_id"],
        case_id=record["case_id"],
        category=record["category"],
        repetition_index=record["repetition_index"],
        status=EVALUATION_FAILURE,
        method="metric_evaluation",
        failure_reasons=(f"evaluator error: {type(exc).__name__}",),
        criteria_refs=("execution_record",),
    )


def _with_rubric_identity(
    result: MetricResult, case: Any | None
) -> MetricResult:
    """Attach the rubric version and fingerprint actually used for a case."""
    if case is None or case.evaluation is None:
        return result
    return replace(
        result,
        rubric_version=case.evaluation.get("rubric_version"),
        rubric_fingerprint=fingerprint_rubric(case.evaluation),
    )


def analyze_run(
    run_dir: Path,
    *,
    dataset: EvaluationDataset | None = None,
) -> RunAnalysis:
    """Analyze one persisted run without modifying its records or manifest."""
    if not isinstance(run_dir, Path):
        raise TypeError("run_dir must be a Path")
    manifest = read_manifest(run_dir / "manifest.json")
    records = read_records(run_dir / "executions.jsonl")

    source = dataset if dataset is not None else load_dataset()
    expected_fingerprint = fingerprint_dataset(source)
    if manifest.get("dataset_fingerprint") != expected_fingerprint:
        raise ValueError("dataset fingerprint does not match run manifest")
    cases = {case.case_id: case for case in source.cases}

    results: list[MetricResult] = []
    for record in records:
        case = cases.get(record["case_id"])
        if record["status"] != "COMPLETED":
            results.append(_with_rubric_identity(_execution_failure(record), case))
            continue
        evaluator = _CATEGORY_EVALUATORS.get(record["category"])
        if case is None or evaluator is None:
            unsupported = MetricResult(
                execution_id=record["execution_id"],
                run_id=record["run_id"],
                model_id=record["model_id"],
                case_id=record["case_id"],
                category=record["category"],
                repetition_index=record["repetition_index"],
                status=UNSCORABLE,
                method="unsupported",
                failure_reasons=("no evaluator for case or category",),
                criteria_refs=("execution_record",),
            )
            results.append(_with_rubric_identity(unsupported, case))
            continue
        try:
            outcome = evaluator(record, case)
        except Exception as exc:
            # A malformed record is an evaluation failure, never a wrong answer.
            outcome = _evaluation_failure(record, exc)
        results.append(_with_rubric_identity(outcome, case))

    by_model: dict[str, list[MetricResult]] = defaultdict(list)
    by_category: dict[str, list[MetricResult]] = defaultdict(list)
    by_pair: dict[tuple[str, str], list[MetricResult]] = defaultdict(list)
    for result in results:
        by_model[result.model_id].append(result)
        by_category[result.category].append(result)
        by_pair[(result.model_id, result.category)].append(result)

    def counts(items: list[MetricResult]) -> CountSummary:
        return summarize(items)

    return RunAnalysis(
        run_id=str(manifest["run_id"]),
        run_fingerprint=str(manifest["run_fingerprint"]),
        dataset_id=str(manifest["dataset_id"]),
        dataset_fingerprint=str(manifest["dataset_fingerprint"]),
        method_version=SCORING_METHOD_VERSION,
        results=tuple(results),
        by_model={key: counts(value) for key, value in sorted(by_model.items())},
        by_category={key: counts(value) for key, value in sorted(by_category.items())},
        by_model_category={key: counts(value) for key, value in sorted(by_pair.items())},
        rubric_versions=tuple(
            sorted(
                {result.rubric_version for result in results},
                key=lambda value: (value is not None, str(value)),
            )
        ),
        rubric_fingerprints=tuple(
            sorted({result.rubric_fingerprint for result in results if result.rubric_fingerprint})
        ),
        limitations=_LIMITATIONS,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Directory containing manifest.json and executions.jsonl",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Omit the per-execution result list from JSON output",
    )
    args = parser.parse_args(argv)
    analysis = analyze_run(args.run_dir)
    print(
        json.dumps(
            analysis.as_dict(include_results=not args.summary_only),
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
