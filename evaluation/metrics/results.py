"""Result types for deterministic, reproducible evaluation metrics."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SCORING_METHOD_VERSION = "metrics-v1"

PASS = "PASS"
FAIL = "FAIL"
UNSCORABLE = "UNSCORABLE"
# Per-criterion state for checks that do not apply to a case. It is not a
# MetricResult status because a result normally mixes applicable and
# non-applicable criteria.
NOT_APPLICABLE = "NOT_APPLICABLE"
PROVIDER_FAILURE = "PROVIDER_FAILURE"
PREPARATION_FAILURE = "PREPARATION_FAILURE"
EVALUATION_FAILURE = "EVALUATION_FAILURE"

STATUSES = (
    PASS,
    FAIL,
    UNSCORABLE,
    PROVIDER_FAILURE,
    PREPARATION_FAILURE,
    EVALUATION_FAILURE,
)


def fingerprint_rubric(rubric: Mapping[str, Any] | None) -> str | None:
    """Return a canonical fingerprint of the rubric actually used for scoring.

    This is deliberately independent of the dataset fingerprint: rubrics are
    optional and excluded from dataset fingerprinting, so a rubric change must
    be visible in reports without altering the original run contract.
    """
    if rubric is None:
        return None
    canonical = json.dumps(
        rubric,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return "rb-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CheckResult:
    """One criterion outcome produced by a metric evaluator."""

    name: str
    passed: bool
    applicable: bool = True
    reference: str = ""
    reason: str = ""

    @property
    def status(self) -> str:
        if not self.applicable:
            return NOT_APPLICABLE
        return PASS if self.passed else FAIL

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "applicable": self.applicable,
            "status": self.status,
            "reference": self.reference,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MetricResult:
    """Quality evaluation for one persisted execution record."""

    execution_id: str
    run_id: str
    model_id: str
    case_id: str
    category: str
    repetition_index: int
    status: str
    method: str
    method_version: str = SCORING_METHOD_VERSION
    checks: tuple[CheckResult, ...] = ()
    failure_reasons: tuple[str, ...] = ()
    criteria_refs: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    rubric_version: int | str | None = None
    rubric_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError("unsupported evaluation status")
        for field in ("execution_id", "run_id", "model_id", "case_id", "category"):
            if not isinstance(getattr(self, field), str) or not getattr(self, field):
                raise ValueError(f"{field} must be a non-empty string")

    def as_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "run_id": self.run_id,
            "model_id": self.model_id,
            "case_id": self.case_id,
            "category": self.category,
            "repetition_index": self.repetition_index,
            "status": self.status,
            "method": self.method,
            "method_version": self.method_version,
            "checks": [check.as_dict() for check in self.checks],
            "failure_reasons": list(self.failure_reasons),
            "criteria_refs": list(self.criteria_refs),
            "evidence_refs": list(self.evidence_refs),
            "notes": list(self.notes),
            "rubric_version": self.rubric_version,
            "rubric_fingerprint": self.rubric_fingerprint,
        }


@dataclass(frozen=True)
class CountSummary:
    """Counts for one model, category, or model/category pair."""

    total: int
    passed: int
    failed: int
    unscorable: int
    provider_failures: int
    preparation_failures: int = 0
    evaluation_failures: int = 0
    not_applicable_criteria: int = 0

    @property
    def scorable(self) -> int:
        return self.passed + self.failed

    @property
    def pass_rate(self) -> float | None:
        if not self.scorable:
            return None
        return round(self.passed / self.scorable, 4)

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "unscorable": self.unscorable,
            "provider_failures": self.provider_failures,
            "preparation_failures": self.preparation_failures,
            "evaluation_failures": self.evaluation_failures,
            "not_applicable_criteria": self.not_applicable_criteria,
            "scorable": self.scorable,
            "pass_rate": self.pass_rate,
        }


def summarize(results: Sequence[MetricResult]) -> CountSummary:
    """Aggregate one slice of metric results without weighting categories."""
    counts = {
        status: 0
        for status in (
            PASS,
            FAIL,
            UNSCORABLE,
            PROVIDER_FAILURE,
            PREPARATION_FAILURE,
            EVALUATION_FAILURE,
        )
    }
    for result in results:
        counts[result.status] += 1
    return CountSummary(
        total=len(results),
        passed=counts[PASS],
        failed=counts[FAIL],
        unscorable=counts[UNSCORABLE],
        provider_failures=counts[PROVIDER_FAILURE],
        preparation_failures=counts[PREPARATION_FAILURE],
        evaluation_failures=counts[EVALUATION_FAILURE],
        not_applicable_criteria=sum(
            1 for result in results for check in result.checks if not check.applicable
        ),
    )


@dataclass(frozen=True)
class RunAnalysis:
    """Complete offline analysis of one persisted evaluation run."""

    run_id: str
    run_fingerprint: str
    dataset_id: str
    dataset_fingerprint: str
    method_version: str
    results: tuple[MetricResult, ...]
    by_model: Mapping[str, CountSummary]
    by_category: Mapping[str, CountSummary]
    by_model_category: Mapping[tuple[str, str], CountSummary]
    rubric_versions: tuple[Any, ...] = ()
    rubric_fingerprints: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def as_dict(self, *, include_results: bool = True) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "run_fingerprint": self.run_fingerprint,
            "dataset_id": self.dataset_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "method_version": self.method_version,
            "rubric_versions": list(self.rubric_versions),
            "rubric_fingerprints": list(self.rubric_fingerprints),
            "overall": summarize(self.results).as_dict(),
            "by_model": {key: value.as_dict() for key, value in self.by_model.items()},
            "by_category": {
                key: value.as_dict() for key, value in self.by_category.items()
            },
            "by_model_category": {
                f"{model}|{category}": value.as_dict()
                for (model, category), value in self.by_model_category.items()
            },
            "results": (
                [result.as_dict() for result in self.results] if include_results else []
            ),
            "limitations": list(self.limitations),
        }
