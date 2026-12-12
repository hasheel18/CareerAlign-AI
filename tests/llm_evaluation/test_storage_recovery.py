"""Offline tests for JSONL crash recovery, concurrency, and durability."""

from __future__ import annotations

import json
import sys
import threading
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
from experiments.llm_evaluation.harness.records import completed_record  # noqa: E402
from experiments.llm_evaluation.harness.response import AdapterResponse  # noqa: E402
from experiments.llm_evaluation.harness.serialization import (  # noqa: E402
    canonical_json_text,
    record_to_json_dict,
)

RUN_ID = "run-20261210T004500Z-593dafbf-8a31c2"
TIMESTAMP = "2026-12-10T00:45:07.482Z"
USAGE = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}


@pytest.fixture(scope="module")
def dataset() -> Any:
    return load_dataset()


def _completed(dataset: Any, *, repetition: int = 1) -> Any:
    return completed_record(
        run_id=RUN_ID,
        dataset=dataset,
        case=next(case for case in dataset.cases if case.case_id == "P2-REASON-001"),
        config=CANDIDATE_MODELS[0],
        repetition_index=repetition,
        response=AdapterResponse(
            provider=CANDIDATE_MODELS[0].provider,
            model_id=CANDIDATE_MODELS[0].model_id,
            content="ok",
            usage=dict(USAGE),
            latency_seconds=0.5,
            attempts=1,
        ),
        timestamp=TIMESTAMP,
    )


def _new_store(tmp_path: Path, dataset: Any, *, sync: bool = True) -> storage.RunStore:
    return storage.RunStore.create(
        dataset, CANDIDATE_MODELS, root=tmp_path / "runs", sync=sync
    )


def _append_raw(path: Path, payload: bytes) -> None:
    with path.open("ab") as handle:
        handle.write(payload)


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


class _PartialWriteHandle:
    """Append handle that writes half a record and then fails."""

    def __init__(self, handle: Any) -> None:
        self._handle = handle

    def write(self, text: str) -> int:
        self._handle.write(text[: max(1, len(text) // 2)])
        self._handle.flush()
        raise OSError("partial write")

    def flush(self) -> None:
        self._handle.flush()

    def fileno(self) -> int:
        return self._handle.fileno()

    def __enter__(self) -> _PartialWriteHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        self._handle.close()
        return False


class _FdSentinelHandle:
    """Handle that reports a known sentinel fd to an fsync spy."""

    def __init__(self, handle: Any, sentinel: int) -> None:
        self._handle = handle
        self._sentinel = sentinel

    def write(self, text: str) -> int:
        return self._handle.write(text)

    def flush(self) -> None:
        self._handle.flush()

    def fileno(self) -> int:
        return self._sentinel

    def truncate(self, size: int | None = None) -> int:
        return self._handle.truncate(size)

    def __enter__(self) -> _FdSentinelHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        self._handle.close()
        return False


_RECORD_FSYNC_FD = 987654321
_RECOVERY_FSYNC_FD = 987654322


@pytest.fixture
def fsync_spy(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record fds passed to fsync and tag executions-file handles."""
    calls: list[int] = []
    real_open = storage.Path.open

    def spy_fsync(fd: int) -> None:
        calls.append(fd)

    def tagged_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = real_open(self, mode, *args, **kwargs)
        if self.name != storage.EXECUTIONS_FILENAME:
            return handle
        if mode == "a":
            return _FdSentinelHandle(handle, _RECORD_FSYNC_FD)
        if mode == "r+b":
            return _FdSentinelHandle(handle, _RECOVERY_FSYNC_FD)
        return handle

    monkeypatch.setattr(storage.os, "fsync", spy_fsync)
    monkeypatch.setattr(storage.Path, "open", tagged_open)
    return calls


# ---------------------------------------------------------------------------
# Crash recovery
# ---------------------------------------------------------------------------


def test_incomplete_trailing_line_is_detected_and_repaired(
    tmp_path: Path, dataset: Any
) -> None:
    store = _new_store(tmp_path, dataset)
    first = _completed(dataset)
    store.append(first)
    valid_bytes = store.executions_path.read_bytes()
    _append_raw(store.executions_path, b'{"schema_version":1,"run_id"')
    store.close()

    reopened = storage.RunStore.open(store.run_id, root=tmp_path / "runs")

    assert reopened.recovery is not None
    assert reopened.recovery.reason == "missing terminating newline"
    assert reopened.executions_path.read_bytes() == valid_bytes
    assert len(reopened.records()) == 1

    second = _completed(dataset, repetition=2)
    reopened.append(second)

    data = reopened.executions_path.read_bytes()
    assert data.count(b"\n") == 2
    assert [item["execution_id"] for item in reopened.records()] == [
        first.execution_id,
        second.execution_id,
    ]
    for line in _lines(reopened.executions_path):
        assert json.loads(line)["status"] == "COMPLETED"


def test_valid_preceding_records_are_preserved(tmp_path: Path, dataset: Any) -> None:
    store = _new_store(tmp_path, dataset)
    first = _completed(dataset, repetition=1)
    second = _completed(dataset, repetition=2)
    store.append(first)
    store.append(second)
    expected = store.records()
    valid_bytes = store.executions_path.read_bytes()
    _append_raw(store.executions_path, b'{"partial": true')
    store.close()

    reopened = storage.RunStore.open(store.run_id, root=tmp_path / "runs")

    assert reopened.records() == expected
    assert reopened.executions_path.read_bytes() == valid_bytes


def test_read_records_rejects_incomplete_trailing_data(
    tmp_path: Path, dataset: Any
) -> None:
    store = _new_store(tmp_path, dataset)
    store.append(_completed(dataset))
    _append_raw(store.executions_path, b'{"partial": true')

    with pytest.raises(storage.IncompleteRecordError, match="incomplete"):
        storage.read_records(store.executions_path)


def test_malformed_complete_line_fails_safely(tmp_path: Path, dataset: Any) -> None:
    store = _new_store(tmp_path, dataset)
    store.append(_completed(dataset))
    _append_raw(store.executions_path, b'{"not valid json"}\n')
    before = store.executions_path.read_bytes()
    store.close()

    with pytest.raises(storage.InvalidRecordError, match="not valid JSON"):
        storage.RunStore.open(store.run_id, root=tmp_path / "runs")

    assert store.executions_path.read_bytes() == before


def test_unsupported_schema_version_line_fails_safely(
    tmp_path: Path, dataset: Any
) -> None:
    store = _new_store(tmp_path, dataset)
    record = _completed(dataset)
    store.append(record)
    invalid = record_to_json_dict(record)
    invalid["schema_version"] = 2
    _append_raw(
        store.executions_path,
        (canonical_json_text(invalid)).encode("utf-8"),
    )
    before = store.executions_path.read_bytes()
    store.close()

    with pytest.raises(storage.UnsupportedSchemaError, match="schema version"):
        storage.RunStore.open(store.run_id, root=tmp_path / "runs")

    assert store.executions_path.read_bytes() == before


def test_manifest_counts_are_reconciled_after_recovery(
    tmp_path: Path, dataset: Any
) -> None:
    store = _new_store(tmp_path, dataset)
    before = store.summary()
    store.append(_completed(dataset))
    _append_raw(store.executions_path, b'{"schema_version":1,')
    store.close()

    reopened = storage.RunStore.open(store.run_id, root=tmp_path / "runs")
    summary = reopened.summary()

    assert summary["expected_executions"] == 540
    assert summary["actual_executions"] == 1
    assert summary["counts_by_status"] == {
        "COMPLETED": 1,
        "PROVIDER_FAILED": 0,
        "PREPARATION_FAILED": 0,
    }
    assert summary["recovery"] == reopened.recovery.as_dict()
    assert summary["updated_at"] >= before["updated_at"]
    assert reopened.manifest_path.read_text(encoding="utf-8") == canonical_json_text(summary)


def test_reopening_recovered_store_is_stable(tmp_path: Path, dataset: Any) -> None:
    store = _new_store(tmp_path, dataset)
    store.append(_completed(dataset))
    _append_raw(store.executions_path, b'{"cut off"')
    store.close()

    recovered = storage.RunStore.open(store.run_id, root=tmp_path / "runs")
    recovered_bytes = recovered.executions_path.read_bytes()
    recovered_records = recovered.records()
    recovered.close()

    again = storage.RunStore.open(store.run_id, root=tmp_path / "runs")

    assert again.recovery is None
    assert again.executions_path.read_bytes() == recovered_bytes
    assert again.records() == recovered_records
    assert again.summary()["actual_executions"] == 1


def test_recovery_information_is_sanitized(tmp_path: Path, dataset: Any) -> None:
    store = _new_store(tmp_path, dataset)
    store.append(_completed(dataset))
    _append_raw(store.executions_path, b'{"marker":"SUPER_SECRET_FRAGMENT"')
    store.close()

    reopened = storage.RunStore.open(store.run_id, root=tmp_path / "runs")
    manifest_text = reopened.manifest_path.read_text(encoding="utf-8")

    assert "SUPER_SECRET_FRAGMENT" not in str(reopened.recovery.as_dict())
    assert "SUPER_SECRET_FRAGMENT" not in manifest_text


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


def test_concurrent_thread_appends_do_not_interleave(
    tmp_path: Path, dataset: Any
) -> None:
    store = _new_store(tmp_path, dataset)
    errors: list[BaseException] = []
    barrier = threading.Barrier(6)

    def worker(index: int) -> None:
        try:
            barrier.wait()
            store.append(_completed(dataset, repetition=index))
        except BaseException as exc:  # pragma: no cover - failure reporting only
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(1, 7)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    lines = _lines(store.executions_path)
    assert len(lines) == 6
    parsed = [json.loads(line) for line in lines]
    assert len({item["execution_id"] for item in parsed}) == 6
    assert store.summary()["actual_executions"] == 6
    assert store.summary()["counts_by_status"]["COMPLETED"] == 6


def test_duplicate_detection_is_correct_under_threaded_access(
    tmp_path: Path, dataset: Any
) -> None:
    store = _new_store(tmp_path, dataset)
    record = _completed(dataset)
    errors: list[BaseException] = []
    barrier = threading.Barrier(6)

    def worker() -> None:
        try:
            barrier.wait()
            store.append(record)
        except BaseException as exc:  # pragma: no cover - failure reporting only
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(_lines(store.executions_path)) == 1
    assert store.summary()["actual_executions"] == 1


# ---------------------------------------------------------------------------
# Durability settings
# ---------------------------------------------------------------------------


def test_record_append_fsync_is_proven_with_sentinel_fd(
    tmp_path: Path, dataset: Any, fsync_spy: list[int]
) -> None:
    with _new_store(tmp_path, dataset, sync=True) as store:
        store.append(_completed(dataset))

    # Manifest writes use real fds; this sentinel can only come from the
    # executions.jsonl append handle's fileno().
    assert _RECORD_FSYNC_FD in fsync_spy


def test_sync_false_skips_record_and_manifest_fsync(
    tmp_path: Path, dataset: Any, fsync_spy: list[int]
) -> None:
    with _new_store(tmp_path, dataset, sync=False) as store:
        store.append(_completed(dataset))

    assert fsync_spy == []


def test_recovery_fsyncs_even_with_sync_false(
    tmp_path: Path, dataset: Any, fsync_spy: list[int]
) -> None:
    store = _new_store(tmp_path, dataset, sync=False)
    store.append(_completed(dataset))
    _append_raw(store.executions_path, b'{"partial": true')
    store.close()
    fsync_spy.clear()

    with storage.RunStore.open(store.run_id, root=tmp_path / "runs", sync=False) as reopened:
        assert reopened.recovery is not None

    assert _RECOVERY_FSYNC_FD in fsync_spy


# ---------------------------------------------------------------------------
# Append failure handling and rollback
# ---------------------------------------------------------------------------


def test_serialization_failure_leaves_file_and_state_unchanged(
    tmp_path: Path, dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _new_store(tmp_path, dataset)
    before_bytes = store.executions_path.read_bytes()
    before_summary = store.summary()
    before_records = store.records()

    def fail_serialize(record: Any) -> str:
        raise ValueError("serialize failed")

    monkeypatch.setattr(storage, "record_to_json_text", fail_serialize)

    with pytest.raises(storage.StorageError, match="serialize"):
        store.append(_completed(dataset))

    assert store.executions_path.read_bytes() == before_bytes
    assert store.summary() == before_summary
    assert store.records() == before_records


def test_partial_jsonl_write_is_rolled_back(
    tmp_path: Path, dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _new_store(tmp_path, dataset)
    before_bytes = store.executions_path.read_bytes()
    before_summary = store.summary()
    real_open = storage.Path.open

    def partial_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = real_open(self, mode, *args, **kwargs)
        if mode == "a" and self == store.executions_path:
            return _PartialWriteHandle(handle)
        return handle

    monkeypatch.setattr(storage.Path, "open", partial_open)
    with pytest.raises(storage.StorageError, match="append"):
        store.append(_completed(dataset))

    assert store.executions_path.read_bytes() == before_bytes
    assert store.summary() == before_summary
    assert not store.requires_reopen

    monkeypatch.undo()
    store.append(_completed(dataset))
    assert len(_lines(store.executions_path)) == 1
    assert store.summary()["actual_executions"] == 1


def test_record_fsync_failure_is_rolled_back(
    tmp_path: Path, dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _new_store(tmp_path, dataset)
    before_bytes = store.executions_path.read_bytes()
    real_fsync = storage.os.fsync
    state = {"count": 0}

    def fail_first_fsync(fd: int) -> None:
        state["count"] += 1
        if state["count"] == 1:
            raise OSError("record fsync failed")
        return real_fsync(fd)

    monkeypatch.setattr(storage.os, "fsync", fail_first_fsync)

    with pytest.raises(storage.StorageError, match="append"):
        store.append(_completed(dataset))

    # First call is the record append; the rollback fsync is the second call.
    assert state["count"] >= 1
    assert store.executions_path.read_bytes() == before_bytes
    assert store.summary()["actual_executions"] == 0


def test_manifest_failure_rolls_back_append_and_allows_retry(
    tmp_path: Path, dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _new_store(tmp_path, dataset)
    before_bytes = store.executions_path.read_bytes()
    original = storage.write_manifest_atomic
    state = {"fail": True}

    def flaky_write(path: Path, payload: Any, *, sync: bool = True) -> None:
        if state["fail"]:
            raise OSError("manifest update failed")
        original(path, payload, sync=sync)

    monkeypatch.setattr(storage, "write_manifest_atomic", flaky_write)

    with pytest.raises(storage.StorageError, match="manifest"):
        store.append(_completed(dataset))

    assert store.executions_path.read_bytes() == before_bytes
    assert store.summary()["actual_executions"] == 0
    assert store.records() == []
    assert not store.requires_reopen

    state["fail"] = False
    execution_id = store.append(_completed(dataset))

    assert execution_id
    assert len(_lines(store.executions_path)) == 1
    assert store.summary()["actual_executions"] == 1


def test_rollback_failure_blocks_appends_until_reopen(
    tmp_path: Path, dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _new_store(tmp_path, dataset)

    def failed_rollback(path: Path, size: int) -> None:
        raise OSError("rollback failed")

    def failed_manifest(path: Path, payload: Any, *, sync: bool = True) -> None:
        raise OSError("manifest update failed")

    monkeypatch.setattr(storage, "_truncate_to", failed_rollback)
    monkeypatch.setattr(storage, "write_manifest_atomic", failed_manifest)

    with pytest.raises(storage.StorageError, match="reopen"):
        store.append(_completed(dataset))

    assert store.requires_reopen
    persisted = store.executions_path.read_bytes()
    with pytest.raises(storage.StorageError, match="reopen"):
        store.append(_completed(dataset, repetition=2))
    assert store.executions_path.read_bytes() == persisted

    store.close()
    monkeypatch.undo()

    reopened = storage.RunStore.open(store.run_id, root=tmp_path / "runs")
    assert len(reopened.records()) == 1
    assert reopened.summary()["actual_executions"] == 1
    assert reopened.summary()["counts_by_status"]["COMPLETED"] == 1


def test_manifest_replacement_error_requires_reopen(
    tmp_path: Path, dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _new_store(tmp_path, dataset)
    original = storage.write_manifest_atomic

    def replace_then_fail(path: Path, payload: Any, *, sync: bool = True) -> None:
        original(path, payload, sync=sync)
        raise OSError("error after replacement")

    monkeypatch.setattr(storage, "write_manifest_atomic", replace_then_fail)

    with pytest.raises(storage.StorageError, match="reopen"):
        store.append(_completed(dataset))

    assert store.requires_reopen
    assert len(_lines(store.executions_path)) == 1

    store.close()
    monkeypatch.undo()
    reopened = storage.RunStore.open(store.run_id, root=tmp_path / "runs")
    assert len(reopened.records()) == 1
    assert reopened.summary()["actual_executions"] == 1
