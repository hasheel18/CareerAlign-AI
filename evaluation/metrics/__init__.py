"""Evaluation metrics for the Phase 2 LLM evaluation harness.

The package provides deterministic metrics for structured output, tool calls,
and instruction formats, plus rubric-based metrics for reasoning, grounding,
and claim verification. All metrics operate on persisted execution records and
never contact a provider.
"""

from .analysis import analyze_run
from .results import (
    EVALUATION_FAILURE,
    FAIL,
    NOT_APPLICABLE,
    PASS,
    PREPARATION_FAILURE,
    PROVIDER_FAILURE,
    UNSCORABLE,
    CheckResult,
    CountSummary,
    MetricResult,
    fingerprint_rubric,
    RunAnalysis,
    SCORING_METHOD_VERSION,
)

__all__ = [
    "analyze_run",
    "CheckResult",
    "CountSummary",
    "EVALUATION_FAILURE",
    "FAIL",
    "NOT_APPLICABLE",
    "MetricResult",
    "fingerprint_rubric",
    "PASS",
    "PREPARATION_FAILURE",
    "PROVIDER_FAILURE",
    "RunAnalysis",
    "SCORING_METHOD_VERSION",
    "UNSCORABLE",
]
