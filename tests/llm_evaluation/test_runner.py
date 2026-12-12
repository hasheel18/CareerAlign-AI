"""Offline tests for the automated evaluation runner."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation import runner  # noqa: E402
from experiments.llm_evaluation.harness import storage  # noqa: E402
from experiments.llm_evaluation.harness.cases import load_dataset  # noqa: E402
from experiments.llm_evaluation.harness.config import CANDIDATE_MODELS  # noqa: E402
from experiments.llm_evaluation.harness.errors import (  # noqa: E402
    ErrorCategory,
    ErrorInfo,
    ModelInvocationError,
)
from experiments.llm_evaluation.harness.response import (  # noqa: E402
    AdapterResponse,
    ToolCallRecord,
)

USAGE = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
REASONING_CASE = "P2-REASON-001"
OTHER_CASE = "P2-REASON-002"
STRUCTURED_CASE = "P2-STRUCTURED-001"
TOOL_CASE = "P2-TOOL-001"


class FakeAdapter:
    """Provider-neutral adapter double with deterministic responses."""

    def __init__(
        self,
        config: Any,
        *,
        responder: Any = None,
        failure: BaseException | None = None,
    ) -> None:
        self._config = config
        self._responder = responder
        self._failure = failure
        self.calls: list[tuple[Any, Any]] = []

    @property
    def config(self) -> Any:
        return self._config

    def invoke(self, messages: Any, *, tools: Any = None) -> AdapterResponse:
        self.calls.append((messages, tools))
        if self._failure is not None:
            raise self._failure
        if self._responder is not None:
            return self._responder(tools, self._config)
        return AdapterResponse(
            provider=self._config.provider,
            model_id=self._config.model_id,
            content="ok",
            usage=dict(USAGE),
            latency_seconds=0.1,
            attempts=1,
        )


@pytest.fixture(scope="module")
def dataset() -> Any:
    return load_dataset()


def _factory_for(responder: Any = None, failure: BaseException | None = None) -> Any:
    created: list[FakeAdapter] = []

    def factory(config: Any) -> FakeAdapter:
        adapter = FakeAdapter(config, responder=responder, failure=failure)
        created.append(adapter)
        return adapter

    return factory, created


def _provider_error() -> ModelInvocationError:
    return ModelInvocationError(
        ErrorInfo(
            category=ErrorCategory.SERVER,
            message="The provider returned a transient server error.",
            exception_type="ProviderError",
            status_code=503,
            retryable=True,
        ),
        attempts=2,
        latency_seconds=0.5,
    )


def _json_responder(tools: Any, config: Any) -> AdapterResponse:
    return AdapterResponse(
        provider=config.provider,
        model_id=config.model_id,
        content='{"summary":"done","status":"ok"}',
        usage=dict(USAGE),
        latency_seconds=0.1,
        attempts=1,
    )


def _stored_records(summary: Any, root: Path) -> list[dict[str, Any]]:
    with storage.RunStore.open(summary.run_id, root=root) as store:
        return store.records()


# ---------------------------------------------------------------------------
# Successful execution and persistence
# ---------------------------------------------------------------------------


def test_successful_run_persists_records_and_summary(tmp_path: Path, dataset: Any) -> None:
    factory, created = _factory_for()

    summary = runner.run_evaluations(
        adapter_factory=factory,
        dataset=dataset,
        case_ids=(REASONING_CASE,),
        models=(CANDIDATE_MODELS[0],),
        repetitions=1,
        root=tmp_path / "runs",
    )

    assert summary.completed == 1
    assert summary.as_dict()["failures"] == 0
    assert summary.stored_executions == 1
    assert summary.expected_executions == 1
    assert summary.selected_cases == (REASONING_CASE,)
    assert len(created) == 1
    assert created[0].calls
    stored = _stored_records(summary, tmp_path / "runs")
    assert len(stored) == 1
    assert stored[0]["status"] == "COMPLETED"
    assert stored[0]["run_id"] == summary.run_id
    assert stored[0]["execution_id"].startswith("exec-")
    assert summary.as_dict()["successes"] == 1


def test_full_dataset_uses_manifest_expected_count(tmp_path: Path, dataset: Any) -> None:
    factory, _ = _factory_for()

    summary = runner.run_evaluations(
        adapter_factory=factory,
        dataset=dataset,
        root=tmp_path / "runs",
    )

    assert summary.expected_executions == 60 * 3 * 3
    assert summary.attempted_executions == 540
    assert summary.completed == 540
    assert summary.stored_executions == 540
    assert summary.skipped_cases == ()
    assert summary.manifest["actual_executions"] == 540


def test_structured_and_tool_cases_execute_through_harness(
    tmp_path: Path, dataset: Any
) -> None:
    def responder(tools: Any, config: Any) -> AdapterResponse:
        if tools:
            return AdapterResponse(
                provider=config.provider,
                model_id=config.model_id,
                content="",
                tool_calls=(
                    ToolCallRecord(
                        name=tools[0]["name"],
                        args={
                            name: (
                                "x"
                                if spec["type"] == "string"
                                else 1
                                if spec["type"] == "integer"
                                else 1.0
                                if spec["type"] == "number"
                                else True
                            )
                            for name, spec in tools[0]["parameters"]["properties"].items()
                        },
                        id="call-1",
                    ),
                ),
                usage=dict(USAGE),
                latency_seconds=0.1,
                attempts=1,
            )
        return _json_responder(tools, config)

    factory, _ = _factory_for(responder=responder)
    summary = runner.run_evaluations(
        adapter_factory=factory,
        dataset=dataset,
        case_ids=(STRUCTURED_CASE, TOOL_CASE),
        models=(CANDIDATE_MODELS[0],),
        repetitions=1,
        root=tmp_path / "runs",
    )

    assert summary.completed == 2
    stored = _stored_records(summary, tmp_path / "runs")
    statuses = {item["case_id"]: item for item in stored}
    assert statuses[STRUCTURED_CASE]["structured"]["status"] == "valid"
    assert statuses[TOOL_CASE]["response"]["tool_calls"]


# ---------------------------------------------------------------------------
# Selection, repetitions and models
# ---------------------------------------------------------------------------


def test_multiple_cases_repetitions_and_models(tmp_path: Path, dataset: Any) -> None:
    factory, created = _factory_for()

    summary = runner.run_evaluations(
        adapter_factory=factory,
        dataset=dataset,
        case_ids=(REASONING_CASE, OTHER_CASE),
        models=CANDIDATE_MODELS,
        repetitions=2,
        root=tmp_path / "runs",
    )

    assert len(created) == 3
    assert summary.expected_executions == 2 * 2 * 3
    assert summary.attempted_executions == 12
    assert summary.completed == 12
    assert len(_stored_records(summary, tmp_path / "runs")) == 12
    assert summary.skipped_executions == (60 - 2) * 2 * 3
    assert len(summary.skipped_cases) == 58


def test_category_filter_selects_only_matching_cases(tmp_path: Path, dataset: Any) -> None:
    factory, _ = _factory_for()

    summary = runner.run_evaluations(
        adapter_factory=factory,
        dataset=dataset,
        categories=("Grounding",),
        repetitions=1,
        models=(CANDIDATE_MODELS[0],),
        root=tmp_path / "runs",
    )

    assert summary.completed == 10
    assert all(
        item["category"] == "Grounding"
        for item in _stored_records(summary, tmp_path / "runs")
    )


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------


def test_provider_failure_is_recorded_and_run_continues(
    tmp_path: Path, dataset: Any
) -> None:
    factory, _ = _factory_for(failure=_provider_error())

    summary = runner.run_evaluations(
        adapter_factory=factory,
        dataset=dataset,
        case_ids=(REASONING_CASE, OTHER_CASE),
        models=(CANDIDATE_MODELS[0],),
        repetitions=1,
        root=tmp_path / "runs",
    )

    assert summary.completed == 0
    assert summary.provider_failed == 2
    stored = _stored_records(summary, tmp_path / "runs")
    assert len(stored) == 2
    assert all(item["status"] == "PROVIDER_FAILED" for item in stored)
    assert all(item["error"]["category"] == "server" for item in stored)


def test_adapter_factory_failure_creates_configuration_preparation_records(
    tmp_path: Path, dataset: Any
) -> None:
    def failing_factory(config: Any) -> Any:
        raise RuntimeError("missing credentials")

    summary = runner.run_evaluations(
        adapter_factory=failing_factory,
        dataset=dataset,
        case_ids=(REASONING_CASE,),
        models=(CANDIDATE_MODELS[0],),
        repetitions=2,
        root=tmp_path / "runs",
    )

    assert summary.preparation_failed == 2
    stored = _stored_records(summary, tmp_path / "runs")
    assert all(item["error"]["category"] == "configuration" for item in stored)


def test_schema_preparation_failure_is_recorded(
    tmp_path: Path, dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def invalid_schema(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("invalid schema")

    monkeypatch.setattr(runner, "invoke_structured", invalid_schema)
    factory, _ = _factory_for()

    summary = runner.run_evaluations(
        adapter_factory=factory,
        dataset=dataset,
        case_ids=(STRUCTURED_CASE,),
        models=(CANDIDATE_MODELS[0],),
        repetitions=1,
        root=tmp_path / "runs",
    )

    assert summary.preparation_failed == 1
    stored = _stored_records(summary, tmp_path / "runs")
    assert stored[0]["error"]["category"] == "schema"


def test_message_preparation_failure_is_recorded(
    tmp_path: Path, dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failed_prepare(case: Any) -> Any:
        raise ValueError("message preparation failed")

    monkeypatch.setattr(runner, "prepare_messages", failed_prepare)
    factory, _ = _factory_for()

    summary = runner.run_evaluations(
        adapter_factory=factory,
        dataset=dataset,
        case_ids=(REASONING_CASE,),
        models=(CANDIDATE_MODELS[0],),
        repetitions=1,
        root=tmp_path / "runs",
    )

    assert summary.preparation_failed == 1
    assert _stored_records(summary, tmp_path / "runs")[0]["error"]["category"] == (
        "message_preparation"
    )


def test_conflict_does_not_stop_remaining_executions(
    tmp_path: Path, dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FlakyStore(storage.RunStore):
        calls = 0

        def append(self, record: Any) -> str:
            type(self).calls += 1
            if type(self).calls == 2:
                raise storage.ConflictingExecutionError("conflict")
            return super().append(record)

    monkeypatch.setattr(runner, "RunStore", FlakyStore)
    factory, _ = _factory_for()

    summary = runner.run_evaluations(
        adapter_factory=factory,
        dataset=dataset,
        case_ids=(REASONING_CASE, OTHER_CASE),
        models=(CANDIDATE_MODELS[0],),
        repetitions=1,
        root=tmp_path / "runs",
    )

    assert summary.attempted_executions == 2
    assert summary.conflicts == 1
    assert summary.completed == 1
    assert summary.stored_executions == 1


# ---------------------------------------------------------------------------
# Identity, fingerprints and lifecycle
# ---------------------------------------------------------------------------


def test_fingerprints_match_existing_contracts(tmp_path: Path, dataset: Any) -> None:
    from experiments.llm_evaluation.harness.manifest import (
        fingerprint_dataset,
        fingerprint_run,
    )

    factory, _ = _factory_for()
    summary = runner.run_evaluations(
        adapter_factory=factory,
        dataset=dataset,
        case_ids=(REASONING_CASE,),
        repetitions=2,
        root=tmp_path / "runs",
    )

    expected_dataset = fingerprint_dataset(
        replace(dataset, cases=(dataset.cases[0],), repetitions_per_case=2)
    )
    assert summary.dataset_fingerprint == expected_dataset
    assert summary.run_fingerprint == summary.manifest["run_fingerprint"]
    assert summary.run_fingerprint.startswith("run-")
    assert summary.dataset_fingerprint.startswith("ds-")


def test_store_is_closed_and_can_be_reopened(tmp_path: Path, dataset: Any) -> None:
    factory, _ = _factory_for()

    summary = runner.run_evaluations(
        adapter_factory=factory,
        dataset=dataset,
        case_ids=(REASONING_CASE,),
        models=(CANDIDATE_MODELS[0],),
        repetitions=1,
        root=tmp_path / "runs",
    )

    with storage.RunStore.open(summary.run_id, root=tmp_path / "runs") as store:
        assert store.summary()["actual_executions"] == 1


def test_invalid_selection_is_rejected_before_writing(tmp_path: Path, dataset: Any) -> None:
    factory, _ = _factory_for()

    with pytest.raises(ValueError, match="unknown case id"):
        runner.run_evaluations(
            adapter_factory=factory,
            dataset=dataset,
            case_ids=("P2-MISSING-001",),
            root=tmp_path / "runs",
        )

    with pytest.raises(ValueError, match="repetitions"):
        runner.run_evaluations(
            adapter_factory=factory,
            dataset=dataset,
            case_ids=(REASONING_CASE,),
            repetitions=0,
            root=tmp_path / "runs",
        )
