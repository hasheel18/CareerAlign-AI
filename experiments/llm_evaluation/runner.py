"""Automated execution runner for the Phase 2 LLM evaluation harness.

The runner wires together the existing dataset loader, provider-neutral
adapters, execution record factories, and ``RunStore`` persistence. It performs
no scoring or model selection and never reads credentials; an authorized caller
injects an adapter factory.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .harness.adapters.base import ModelAdapter
from .harness.cases import EvaluationDataset, NormalizedCase, load_dataset, prepare_messages
from .harness.config import CANDIDATE_MODELS, ModelConfig
from .harness.errors import ModelInvocationError, summarize_error
from .harness.records import (
    PreparationErrorCategory,
    completed_record,
    preparation_failed_record,
    provider_failed_record,
)
from .harness.structured import StructuredResult, invoke_structured
from .harness.storage import ConflictingExecutionError, RunStore, StorageError

AdapterFactory = Callable[[ModelConfig], ModelAdapter]

_STATUS_KEYS = ("COMPLETED", "PROVIDER_FAILED", "PREPARATION_FAILED")


@dataclass(frozen=True)
class RunnerSummary:
    """Counts and identities produced by one runner invocation."""

    run_id: str
    run_fingerprint: str
    dataset_id: str
    dataset_fingerprint: str
    repetitions: int
    selected_cases: tuple[str, ...]
    skipped_cases: tuple[str, ...]
    models: tuple[str, ...]
    expected_executions: int
    attempted_executions: int
    stored_executions: int
    completed: int
    provider_failed: int
    preparation_failed: int
    duplicate_executions: int
    conflicts: int
    skipped_executions: int
    manifest: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe summary with explicit success/failure counts."""
        return {
            "run_id": self.run_id,
            "run_fingerprint": self.run_fingerprint,
            "dataset_id": self.dataset_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "repetitions": self.repetitions,
            "selected_cases": list(self.selected_cases),
            "skipped_cases": list(self.skipped_cases),
            "models": list(self.models),
            "expected_executions": self.expected_executions,
            "attempted_executions": self.attempted_executions,
            "stored_executions": self.stored_executions,
            "successes": self.completed,
            "failures": self.provider_failed + self.preparation_failed,
            "completed": self.completed,
            "provider_failed": self.provider_failed,
            "preparation_failed": self.preparation_failed,
            "duplicate_executions": self.duplicate_executions,
            "conflicts": self.conflicts,
            "skipped_executions": self.skipped_executions,
            "counts_by_status": {
                "COMPLETED": self.completed,
                "PROVIDER_FAILED": self.provider_failed,
                "PREPARATION_FAILED": self.preparation_failed,
            },
            "manifest": dict(self.manifest),
        }


def _select_cases(
    dataset: EvaluationDataset,
    case_ids: Sequence[str] | None,
    categories: Sequence[str] | None,
) -> tuple[tuple[NormalizedCase, ...], tuple[str, ...]]:
    by_id = {case.case_id: case for case in dataset.cases}
    selected = dataset.cases

    if case_ids is not None:
        requested = tuple(case_ids)
        if not all(isinstance(value, str) and value for value in requested):
            raise ValueError("case_ids must contain non-empty strings")
        missing = [value for value in requested if value not in by_id]
        if missing:
            raise ValueError("unknown case id(s) requested")
        selected = tuple(by_id[value] for value in requested)

    if categories is not None:
        allowed = frozenset(categories)
        if not all(isinstance(value, str) and value for value in allowed):
            raise ValueError("categories must contain non-empty strings")
        known = {case.category for case in dataset.cases}
        unknown = allowed - known
        if unknown:
            raise ValueError("unknown category/categories requested")
        selected = tuple(case for case in selected if case.category in allowed)

    if not selected:
        raise ValueError("no cases selected")
    selected_ids = frozenset(case.case_id for case in selected)
    skipped = tuple(
        case.case_id for case in dataset.cases if case.case_id not in selected_ids
    )
    return tuple(selected), skipped


def _provider_failure_from(
    exc: Exception,
    *,
    run_id: str,
    dataset: EvaluationDataset,
    case: NormalizedCase,
    config: ModelConfig,
    repetition: int,
    started: float,
) -> Any:
    """Return a sanitized provider-failed record for an invocation error."""
    if isinstance(exc, ModelInvocationError):
        error = exc
        if error.latency_seconds is None:
            error = ModelInvocationError(
                error.info,
                attempts=error.attempts,
                latency_seconds=round(time.perf_counter() - started, 3),
            )
    else:
        error = ModelInvocationError(
            summarize_error(exc),
            attempts=1,
            latency_seconds=round(time.perf_counter() - started, 3),
        )
    return provider_failed_record(
        run_id=run_id,
        dataset=dataset,
        case=case,
        config=config,
        repetition_index=repetition,
        error=error,
    )


def _execute_case(
    *,
    adapter: ModelAdapter,
    run_id: str,
    dataset: EvaluationDataset,
    case: NormalizedCase,
    config: ModelConfig,
    repetition: int,
) -> Any:
    """Execute one case/repetition and return one immutable execution record."""
    started = time.perf_counter()
    structured_result: StructuredResult | None = None
    try:
        if case.category == "Structured output":
            structured_result = invoke_structured(
                adapter,
                case.prompt,
                case.response_schema,
                case.semantic_constraints,
            )
            response = structured_result.response
        else:
            response = adapter.invoke(
                prepare_messages(case),
                tools=case.tool_definitions or None,
            )
    except ModelInvocationError as exc:
        return _provider_failure_from(
            exc,
            run_id=run_id,
            dataset=dataset,
            case=case,
            config=config,
            repetition=repetition,
            started=started,
        )
    except ValueError:
        return preparation_failed_record(
            run_id=run_id,
            dataset=dataset,
            case=case,
            config=config,
            repetition_index=repetition,
            category=(
                PreparationErrorCategory.SCHEMA
                if case.response_schema is not None
                else PreparationErrorCategory.MESSAGE_PREPARATION
            ),
        )
    except Exception as exc:
        return _provider_failure_from(
            exc,
            run_id=run_id,
            dataset=dataset,
            case=case,
            config=config,
            repetition=repetition,
            started=started,
        )

    return completed_record(
        run_id=run_id,
        dataset=dataset,
        case=case,
        config=config,
        repetition_index=repetition,
        response=response,
        structured_result=structured_result,
    )


def run_evaluations(
    *,
    adapter_factory: AdapterFactory,
    dataset: EvaluationDataset | None = None,
    models: Sequence[ModelConfig] | None = None,
    case_ids: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
    repetitions: int | None = None,
    root: Path | None = None,
    sync: bool = True,
) -> RunnerSummary:
    """Execute selected cases through configured models and persist records.

    ``adapter_factory`` is the only source of model clients; the runner never
    reads credentials. A factory failure produces sanitized preparation-failed
    records for that model and does not stop other models.
    """
    if not callable(adapter_factory):
        raise ValueError("adapter_factory must be callable")

    source = dataset if dataset is not None else load_dataset()
    if not isinstance(source, EvaluationDataset):
        raise ValueError("dataset must be an EvaluationDataset")

    model_list = tuple(CANDIDATE_MODELS if models is None else models)
    if not model_list or any(not isinstance(model, ModelConfig) for model in model_list):
        raise ValueError("models must be a non-empty sequence of ModelConfig")

    repetitions_value = (
        source.repetitions_per_case if repetitions is None else repetitions
    )
    if (
        not isinstance(repetitions_value, int)
        or isinstance(repetitions_value, bool)
        or repetitions_value < 1
    ):
        raise ValueError("repetitions must be a positive integer")

    selected, skipped = _select_cases(source, case_ids, categories)
    run_dataset = replace(
        source,
        cases=selected,
        repetitions_per_case=repetitions_value,
    )

    counts = {key: 0 for key in _STATUS_KEYS}
    seen_ids: set[str] = set()
    duplicates = 0
    conflicts = 0
    attempted = 0

    with RunStore.create(run_dataset, model_list, root=root, sync=sync) as store:
        run_id = store.run_id
        for model in model_list:
            try:
                adapter = adapter_factory(model)
            except Exception:
                adapter = None

            for case in selected:
                for repetition in range(1, repetitions_value + 1):
                    attempted += 1
                    if adapter is None:
                        record = preparation_failed_record(
                            run_id=run_id,
                            dataset=run_dataset,
                            case=case,
                            config=model,
                            repetition_index=repetition,
                            category=PreparationErrorCategory.CONFIGURATION,
                        )
                    else:
                        record = _execute_case(
                            adapter=adapter,
                            run_id=run_id,
                            dataset=run_dataset,
                            case=case,
                            config=model,
                            repetition=repetition,
                        )

                    try:
                        execution_id = store.append(record)
                    except ConflictingExecutionError:
                        conflicts += 1
                        continue
                    except StorageError:
                        raise

                    if execution_id in seen_ids:
                        duplicates += 1
                    else:
                        seen_ids.add(execution_id)
                    counts[record.status.value] += 1

        manifest = store.summary()

    return RunnerSummary(
        run_id=run_id,
        run_fingerprint=manifest["run_fingerprint"],
        dataset_id=manifest["dataset_id"],
        dataset_fingerprint=manifest["dataset_fingerprint"],
        repetitions=repetitions_value,
        selected_cases=tuple(case.case_id for case in selected),
        skipped_cases=skipped,
        models=tuple(model.model_id for model in model_list),
        expected_executions=manifest["expected_executions"],
        attempted_executions=attempted,
        stored_executions=len(seen_ids),
        completed=counts["COMPLETED"],
        provider_failed=counts["PROVIDER_FAILED"],
        preparation_failed=counts["PREPARATION_FAILED"],
        duplicate_executions=duplicates,
        conflicts=conflicts,
        skipped_executions=len(skipped) * repetitions_value * len(model_list),
        manifest=manifest,
    )
