"""Offline tests for evaluation run storage and idempotent persistence."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness import storage  # noqa: E402
from experiments.llm_evaluation.harness.cases import load_dataset  # noqa: E402
from experiments.llm_evaluation.harness.config import CANDIDATE_MODELS  # noqa: E402
from experiments.llm_evaluation.harness.errors import (  # noqa: E402
    ErrorCategory,
    ErrorInfo,
    ModelInvocationError,
)
from experiments.llm_evaluation.harness.manifest import (  # noqa: E402
    fingerprint_dataset,
    fingerprint_run,
)
from experiments.llm_evaluation.harness.records import (  # noqa: E402
    PreparationErrorCategory,
    completed_record,
    preparation_failed_record,
    provider_failed_record,
)
from experiments.llm_evaluation.harness.response import AdapterResponse  # noqa: E402
from experiments.llm_evaluation.harness.serialization import (  # noqa: E402
    canonical_json_text,
    record_to_json_dict,
)

CONFIG = CANDIDATE_MODELS[0]
RUN_ID = "run-20261210T004500Z-593dafbf-8a31c2"
OTHER_RUN_ID = "run-20261210T004501Z-593dafbf-11cc44"
TIMESTAMP = "2026-12-10T00:45:07.482Z"
USAGE = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
FINGERPRINT = "run-" + "a" * 64


@pytest.fixture(scope="module")
def dataset() -> Any:
    return load_dataset()


@pytest.fixture
def store(tmp_path: Path, dataset: Any) -> storage.RunStore:
    return storage.RunStore.create(dataset, CANDIDATE_MODELS, root=tmp_path / "runs")


def _case(dataset: Any, case_id: str = "P2-REASON-001") -> Any:
    return next(case for case in dataset.cases if case.case_id == case_id)


def _response(content: str = "ok") -> AdapterResponse:
    return AdapterResponse(
        provider=CONFIG.provider,
        model_id=CONFIG.model_id,
        content=content,
        usage=dict(USAGE),
        latency_seconds=0.5,
        raw_content={"secret": "RAW_SECRET"},
        metadata={"finish_reason": "stop", "api_key": "META_SECRET"},
        attempts=1,
    )


def _completed(
    dataset: Any,
    *,
    repetition: int = 1,
    run_id: str = RUN_ID,
    content: str = "ok",
) -> Any:
    return completed_record(
        run_id=run_id,
        dataset=dataset,
        case=_case(dataset),
        config=CONFIG,
        repetition_index=repetition,
        response=_response(content),
        timestamp=TIMESTAMP,
    )


def _provider_failed(dataset: Any, *, repetition: int = 1) -> Any:
    error = ModelInvocationError(
        ErrorInfo(
            category=ErrorCategory.SERVER,
            message="The provider returned a transient server error.",
            exception_type="ProviderError",
            status_code=503,
            retryable=True,
        ),
        attempts=2,
        latency_seconds=1.25,
    )
    return provider_failed_record(
        run_id=RUN_ID,
        dataset=dataset,
        case=_case(dataset),
        config=CONFIG,
        repetition_index=repetition,
        error=error,
        timestamp=TIMESTAMP,
    )


def _preparation_failed(dataset: Any, *, repetition: int = 1) -> Any:
    return preparation_failed_record(
        run_id=RUN_ID,
        dataset=dataset,
        case=_case(dataset),
        config=CONFIG,
        repetition_index=repetition,
        category=PreparationErrorCategory.SCHEMA,
        timestamp=TIMESTAMP,
    )


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


# ---------------------------------------------------------------------------
# Run identity
# ---------------------------------------------------------------------------


def test_make_run_id_format() -> None:
    value = storage.make_run_id(
        FINGERPRINT, timestamp="20261210T004500Z", suffix="8a31c2"
    )

    assert value == f"run-20261210T004500Z-{'a' * 8}-8a31c2"
    assert storage._RUN_ID_RE.fullmatch(value)


def test_make_run_id_is_filesystem_safe() -> None:
    value = storage.make_run_id(
        FINGERPRINT, timestamp="20261210T004500Z", suffix="8a31c2"
    )

    assert Path(value).name == value
    assert "/" not in value and "\\" not in value and ".." not in value
    assert all(character.isalnum() or character in "-TZ" for character in value)


def test_make_run_id_is_unique_for_identical_configuration_and_timestamp() -> None:
    first = storage.make_run_id(FINGERPRINT, timestamp="20261210T004500Z")
    second = storage.make_run_id(FINGERPRINT, timestamp="20261210T004500Z")

    assert first != second
    assert storage.make_run_id(
        FINGERPRINT, timestamp="20261210T004500Z", suffix="8a31c2"
    ) == storage.make_run_id(FINGERPRINT, timestamp="20261210T004500Z", suffix="8a31c2")


@pytest.mark.parametrize(
    "fingerprint", ["", "not-a-fingerprint", "run-" + "g" * 64, "ds-" + "a" * 64]
)
def test_make_run_id_rejects_invalid_fingerprint(fingerprint: str) -> None:
    with pytest.raises(ValueError, match="run_fingerprint"):
        storage.make_run_id(fingerprint, timestamp="20261210T004500Z")


@pytest.mark.parametrize(
    "run_id",
    [
        "",
        "../evil",
        "run-../evil",
        "run-20261210T004500Z-aaaaaaaa-8a31c2/child",
        "run-20261210T004500Z-aaaaaaaa-8a31c2\\child",
        "run-2026-12-10T00:45:00Z-aaaaaaaa-8a31c2",
    ],
)
def test_validate_run_id_rejects_traversal_and_invalid_ids(run_id: str) -> None:
    with pytest.raises(ValueError, match="invalid run id"):
        storage.validate_run_id(run_id)


def test_validate_run_id_accepts_generated_id() -> None:
    value = storage.make_run_id(FINGERPRINT)

    assert storage.validate_run_id(value) == value


def test_open_rejects_invalid_run_id_before_path_use(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid run id"):
        storage.RunStore.open("../evil", root=tmp_path / "runs")


def test_default_storage_root_is_inside_ignored_runtime() -> None:
    root = storage.default_storage_root()

    assert root.parts[-3:] == ("runtime", "llm_evaluation", "runs")


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def test_manifest_is_canonical_json(store: storage.RunStore) -> None:
    text = store.manifest_path.read_text(encoding="utf-8")

    assert text == canonical_json_text(store.summary())
    assert text.endswith("\n") and not text.endswith("\n\n")


def test_manifest_has_correct_fingerprints_and_counts(
    store: storage.RunStore, dataset: Any
) -> None:
    manifest = store.summary()

    assert manifest["run_fingerprint"] == fingerprint_run(dataset, CANDIDATE_MODELS)
    assert manifest["dataset_fingerprint"] == fingerprint_dataset(dataset)
    assert manifest["dataset_id"] == dataset.dataset_id
    assert manifest["dataset_version"] == dataset.version
    assert manifest["repetitions_per_case"] == dataset.repetitions_per_case
    assert manifest["expected_executions"] == 60 * 3 * 3
    assert manifest["actual_executions"] == 0
    assert manifest["files"] == {
        "manifest": storage.MANIFEST_FILENAME,
        "executions": storage.EXECUTIONS_FILENAME,
    }
    assert manifest["run_id"] == store.run_id


def test_manifest_models_are_sanitized(store: storage.RunStore, tmp_path: Path) -> None:
    text = store.manifest_path.read_text(encoding="utf-8")
    models = store.summary()["models"]

    assert len(models) == 3
    assert {model["api_key_env"] for model in models} == {"GOOGLE_API_KEY", "GROQ_API_KEY"}
    assert all("config_fingerprint" in model and "provider" in model for model in models)
    assert "SECRET" not in text
    assert "raw_content" not in text
    assert str(tmp_path) not in text
    assert str(Path.cwd()) not in text
    assert "C:\\" not in text


def test_build_manifest_rejects_empty_models(dataset: Any) -> None:
    with pytest.raises(ValueError, match="models must not be empty"):
        storage.build_manifest(
            run_id=RUN_ID,
            dataset=dataset,
            dataset_fingerprint=fingerprint_dataset(dataset),
            run_fingerprint=fingerprint_run(dataset, CANDIDATE_MODELS),
            models=(),
        )


def test_write_manifest_atomic_updates_and_cleans_temp(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    storage.write_manifest_atomic(path, {"a": 1})

    storage.write_manifest_atomic(path, {"a": 2})

    assert path.read_text(encoding="utf-8") == '{"a":2}\n'
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob(".manifest.json.*")) == []


def test_write_manifest_atomic_failure_keeps_original_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "manifest.json"
    storage.write_manifest_atomic(path, {"a": 1})
    before = path.read_bytes()

    def fail_replace(source: Any, target: Any) -> None:
        raise OSError("replacement failed")

    monkeypatch.setattr(storage.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        storage.write_manifest_atomic(path, {"a": 2})

    assert path.read_bytes() == before
    assert list(tmp_path.glob(".manifest.json.*")) == []


def test_read_manifest_rejects_unsupported_schema_version(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(
        canonical_json_text({"storage_schema_version": 2, "run_id": RUN_ID}),
        encoding="utf-8",
    )

    with pytest.raises(storage.UnsupportedSchemaError, match="unsupported"):
        storage.read_manifest(path)


# ---------------------------------------------------------------------------
# JSONL persistence
# ---------------------------------------------------------------------------


def test_append_single_record(store: storage.RunStore, dataset: Any) -> None:
    record = _completed(dataset)

    assert store.append(record) == record.execution_id
    lines = _lines(store.executions_path)
    assert len(lines) == 1
    assert json.loads(lines[0]) == record_to_json_dict(record)


def test_append_multiple_records(store: storage.RunStore, dataset: Any) -> None:
    store.append(_completed(dataset, repetition=1))
    store.append(_completed(dataset, repetition=2))
    store.append(_completed(dataset, repetition=3))

    lines = _lines(store.executions_path)
    assert len(lines) == 3
    assert [json.loads(line)["repetition_index"] for line in lines] == [1, 2, 3]


def test_jsonl_is_utf8_with_lf_and_one_newline_per_record(
    store: storage.RunStore, dataset: Any
) -> None:
    record = _completed(dataset, content="café — 日本語 🚀")

    store.append(record)

    data = store.executions_path.read_bytes()
    text = data.decode("utf-8")
    assert b"\r" not in data
    assert "café — 日本語 🚀" in text
    assert "\\u" not in text
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert text.count("\n") == 1


def test_serializer_is_used_and_raw_content_is_not_persisted(
    store: storage.RunStore, dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []
    original = storage.record_to_json_text

    def recording_serialize(record: Any) -> str:
        calls.append(record)
        return original(record)

    monkeypatch.setattr(storage, "record_to_json_text", recording_serialize)
    record = _completed(dataset)

    store.append(record)

    assert calls == [record]
    assert "RAW_SECRET" not in store.executions_path.read_text(encoding="utf-8")
    assert "META_SECRET" not in store.executions_path.read_text(encoding="utf-8")
    assert "raw_content" not in record_to_json_dict(record)["response"]


def test_record_schema_version_is_checked_before_writing(
    store: storage.RunStore, dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(storage, "RECORD_SCHEMA_VERSION", 2)

    with pytest.raises(storage.UnsupportedSchemaError, match="schema version"):
        store.append(_completed(dataset))

    assert store.executions_path.read_bytes() == b""


def test_non_record_input_is_rejected(store: storage.RunStore) -> None:
    with pytest.raises(storage.StorageError, match="must be an ExecutionRecord"):
        store.append("not-a-record")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


def test_identical_record_appended_twice_is_no_op(
    store: storage.RunStore, dataset: Any
) -> None:
    record = _completed(dataset)

    assert store.append(record) == store.append(record)
    assert len(_lines(store.executions_path)) == 1
    assert store.summary()["actual_executions"] == 1
    assert store.summary()["counts_by_status"]["COMPLETED"] == 1


def test_conflicting_content_for_same_execution_id_raises(
    store: storage.RunStore, dataset: Any
) -> None:
    first = _completed(dataset, content="first")
    changed = _completed(dataset, content="second")
    assert first.execution_id == changed.execution_id

    store.append(first)
    with pytest.raises(storage.ConflictingExecutionError, match="different content"):
        store.append(changed)

    assert len(_lines(store.executions_path)) == 1


def test_different_execution_ids_are_accepted(store: storage.RunStore, dataset: Any) -> None:
    store.append(_completed(dataset, repetition=1))
    store.append(_completed(dataset, repetition=2))

    assert len(_lines(store.executions_path)) == 2


def test_cross_run_duplicates_are_allowed(tmp_path: Path, dataset: Any) -> None:
    first_store = storage.RunStore.create(
        dataset, CANDIDATE_MODELS, root=tmp_path / "runs", run_id=RUN_ID
    )
    second_store = storage.RunStore.create(
        dataset, CANDIDATE_MODELS, root=tmp_path / "runs", run_id=OTHER_RUN_ID
    )

    first = _completed(dataset, run_id=RUN_ID)
    second = _completed(dataset, run_id=OTHER_RUN_ID)
    assert first.execution_id != second.execution_id

    first_store.append(first)
    second_store.append(second)

    assert len(_lines(first_store.executions_path)) == 1
    assert len(_lines(second_store.executions_path)) == 1


def test_dedupe_index_is_rebuilt_after_reopening(
    store: storage.RunStore, tmp_path: Path, dataset: Any
) -> None:
    first = _completed(dataset, repetition=1)
    store.append(first)
    run_id = store.run_id
    store.close()

    reopened = storage.RunStore.open(run_id, root=tmp_path / "runs")
    assert reopened.append(first) == first.execution_id
    assert len(_lines(reopened.executions_path)) == 1

    reopened.append(_completed(dataset, repetition=2))
    assert len(_lines(reopened.executions_path)) == 2


# ---------------------------------------------------------------------------
# Summary and lifecycle
# ---------------------------------------------------------------------------


def test_all_execution_statuses_are_persisted(
    store: storage.RunStore, dataset: Any
) -> None:
    completed = _completed(dataset, repetition=1)
    provider_failed = _provider_failed(dataset, repetition=2)
    preparation_failed = _preparation_failed(dataset, repetition=3)

    store.append(completed)
    store.append(provider_failed)
    store.append(preparation_failed)

    stored = store.records()
    assert [item["status"] for item in stored] == [
        "COMPLETED",
        "PROVIDER_FAILED",
        "PREPARATION_FAILED",
    ]
    assert stored[0]["response"] is not None
    assert stored[0]["error"] is None
    assert stored[1]["response"] is None
    assert stored[1]["error"] is not None
    assert stored[2]["error"]["category"] == "schema"
    summary = store.summary()
    assert summary["actual_executions"] == 3
    assert summary["counts_by_status"] == {
        "COMPLETED": 1,
        "PROVIDER_FAILED": 1,
        "PREPARATION_FAILED": 1,
    }


def test_context_manager_closes_store(tmp_path: Path, dataset: Any) -> None:
    with storage.RunStore.create(dataset, CANDIDATE_MODELS, root=tmp_path / "runs") as store:
        store.append(_completed(dataset))

    with pytest.raises(storage.StorageError, match="closed"):
        store.append(_completed(dataset))


def test_records_and_summary_return_copies(store: storage.RunStore, dataset: Any) -> None:
    store.append(_completed(dataset))

    records = store.records()
    records[0]["status"] = "changed"
    summary = store.summary()
    summary["actual_executions"] = 99

    assert store.records()[0]["status"] == "COMPLETED"
    assert store.summary()["actual_executions"] == 1


# ---------------------------------------------------------------------------
# Single active instance per run directory
# ---------------------------------------------------------------------------


def test_second_instance_for_same_run_is_rejected(
    store: storage.RunStore, tmp_path: Path
) -> None:
    with pytest.raises(storage.StorageError, match="active store"):
        storage.RunStore.open(store.run_id, root=tmp_path / "runs")


def test_creating_same_run_while_owner_is_active_is_rejected(
    store: storage.RunStore, tmp_path: Path, dataset: Any
) -> None:
    with pytest.raises(storage.StorageError, match="already exists"):
        storage.RunStore.create(
            dataset, CANDIDATE_MODELS, root=tmp_path / "runs", run_id=store.run_id
        )


def test_another_run_directory_remains_available(
    store: storage.RunStore, tmp_path: Path, dataset: Any
) -> None:
    other = storage.RunStore.create(dataset, CANDIDATE_MODELS, root=tmp_path / "runs")

    assert other.run_id != store.run_id
    other.append(_completed(dataset))
    other.close()


def test_close_releases_registration(
    store: storage.RunStore, tmp_path: Path, dataset: Any
) -> None:
    run_id = store.run_id
    store.close()

    reopened = storage.RunStore.open(run_id, root=tmp_path / "runs")
    assert reopened.run_id == run_id
    reopened.append(_completed(dataset))
    reopened.close()


def test_context_manager_exit_releases_registration_on_exception(
    tmp_path: Path, dataset: Any
) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with storage.RunStore.create(dataset, CANDIDATE_MODELS, root=tmp_path / "runs") as store:
            run_id = store.run_id
            raise RuntimeError("boom")

    reopened = storage.RunStore.open(run_id, root=tmp_path / "runs")
    assert reopened.run_id == run_id
    reopened.close()


def test_repeated_close_cannot_release_a_newer_instance(
    store: storage.RunStore, tmp_path: Path
) -> None:
    run_id = store.run_id
    store.close()
    newer = storage.RunStore.open(run_id, root=tmp_path / "runs")

    store.close()

    with pytest.raises(storage.StorageError, match="active store"):
        storage.RunStore.open(run_id, root=tmp_path / "runs")
    newer.close()


def test_failed_initialization_does_not_reserve_run_directory(
    tmp_path: Path, dataset: Any
) -> None:
    store = storage.RunStore.create(dataset, CANDIDATE_MODELS, root=tmp_path / "runs")
    run_id = store.run_id
    original_manifest = store.manifest_path.read_bytes()
    store.close()
    store.manifest_path.write_text("not JSON", encoding="utf-8")

    with pytest.raises(storage.StorageError, match="not valid JSON"):
        storage.RunStore.open(run_id, root=tmp_path / "runs")

    store.manifest_path.write_bytes(original_manifest)
    recovered = storage.RunStore.open(run_id, root=tmp_path / "runs")
    assert recovered.run_id == run_id
    recovered.close()


def test_two_instance_duplicate_append_scenario_is_blocked(
    store: storage.RunStore, tmp_path: Path, dataset: Any
) -> None:
    with pytest.raises(storage.StorageError, match="active store"):
        storage.RunStore.open(store.run_id, root=tmp_path / "runs")

    store.append(_completed(dataset))
    assert len(_lines(store.executions_path)) == 1
