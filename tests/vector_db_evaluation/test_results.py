"""Offline tests for Phase 4 result schemas, fingerprints, and aggregation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from experiments.vector_db_evaluation.results import (
    CONTROL_BACKEND,
    MODE_PERFORMANCE,
    ROLE_CANDIDATE,
    SCHEMA_VERSION,
    STATUS_COMPLETED,
    STATUS_FAILED,
    BackendRunResult,
    EnvironmentInfo,
    ParityRecord,
    aggregate_runs,
    backend_fingerprint_value,
    canonical_json,
    capture_environment,
    dependency_fingerprint_value,
    environment_fingerprint_value,
    load_parity_record,
    load_run_result,
    make_failed_run_result,
    parity_record_from_dict,
    run_result_from_dict,
    save_parity_record,
    save_run_result,
    save_summary,
    thread_env,
)


def _environment() -> EnvironmentInfo:
    return EnvironmentInfo(
        python_version="3.13.5",
        implementation="CPython",
        platform="test-platform",
        processor="test-cpu",
        cpu_count=4,
        package_versions={"numpy": "2.5.5", "chromadb": "1.5.9"},
        thread_settings={"configured_threads": 1, "OMP_NUM_THREADS": "1"},
    )


def _common() -> dict[str, Any]:
    environment = _environment()
    return {
        "schema_version": SCHEMA_VERSION,
        "group_id": "vdb-group-test",
        "run_id": "vdb-run-test",
        "repetition": 1,
        "status": STATUS_COMPLETED,
        "role": ROLE_CANDIDATE,
        "backend": "faiss_cpu",
        "constructed_via": "backends.build_adapter",
        "backend_fingerprint": backend_fingerprint_value("faiss_cpu"),
        "dataset_fingerprint": "emb-test",
        "vector_fingerprint": "vdb-test",
        "encoder": {"model_id": "all-MiniLM-L6-v2"},
        "dependency_fingerprint": dependency_fingerprint_value(environment),
        "environment_fingerprint": environment_fingerprint_value(environment),
        "environment": environment,
        "config": {"k": 10},
        "limitations": ("test limitation",),
    }


def _run_result(**overrides: Any) -> BackendRunResult:
    payload = _common()
    payload.update(
        {
            "mode": MODE_PERFORMANCE,
            "build": {"elapsed_seconds": 0.5},
            "query": {"p50_seconds": 0.1, "p95_seconds": 0.2, "queries_per_second": 40.0},
            "memory": {"checkpoints": {"h_full": 1000}},
            "storage": {"bytes": 4096},
            "persistence": {"status": "verified", "save_method": "explicit_save"},
            "metrics": {"macro": {"means": {"ndcg_at_10": 0.5}}},
            "failure": None,
        }
    )
    payload.update(overrides)
    return BackendRunResult(**payload)


def test_canonical_json_is_deterministic() -> None:
    first = canonical_json({"b": 1, "a": [2, 3]})
    second = canonical_json({"a": [2, 3], "b": 1})
    assert first == second
    assert first.endswith("\n")


def test_fingerprints_are_stable_and_distinct() -> None:
    environment = _environment()
    assert backend_fingerprint_value("faiss_cpu") == backend_fingerprint_value("faiss_cpu")
    assert backend_fingerprint_value("faiss_cpu") != backend_fingerprint_value("chroma")
    assert backend_fingerprint_value(CONTROL_BACKEND).startswith("vdbbe-")
    assert dependency_fingerprint_value(environment).startswith("vdbdep-")
    assert environment_fingerprint_value(environment).startswith("vdbenv-")
    with pytest.raises(ValueError, match="unknown backend"):
        backend_fingerprint_value("numpy")


def test_capture_environment_records_child_thread_vars() -> None:
    env = capture_environment(threads=1, child_thread_vars=thread_env(1))
    assert env.thread_settings["child_env_verified"] is True
    assert env.thread_settings["OMP_NUM_THREADS"] == "1"
    with pytest.raises(ValueError, match="does not match"):
        capture_environment(threads=1, child_thread_vars={"OMP_NUM_THREADS": "2", **{
            name: "1" for name in thread_env(1) if name != "OMP_NUM_THREADS"
        }})
    with pytest.raises(ValueError, match="does not match"):
        capture_environment(threads=1, child_thread_vars=thread_env(2))


def test_run_result_schema_validates_and_roundtrips(tmp_path: Path) -> None:
    result = _run_result()
    path = save_run_result(result, tmp_path)
    loaded = load_run_result(path)

    assert loaded == result
    assert loaded.as_dict()["persistence"]["status"] == "verified"
    with pytest.raises(ValueError, match="unsupported schema_version"):
        run_result_from_dict({**result.as_dict(), "schema_version": 99})


def test_failed_run_requires_failure_information() -> None:
    with pytest.raises(ValueError, match="must retain failure"):
        _run_result(status=STATUS_FAILED, failure=None)
    failed = _run_result(status=STATUS_FAILED, failure={"reason": "child failed"})
    assert failed.as_dict()["failure"] == {"reason": "child failed"}


def test_failed_run_factory_preserves_context() -> None:
    failed = make_failed_run_result(
        group_id="vdb-group-test",
        run_id="vdb-failed",
        repetition=2,
        backend="chroma",
        config={"k": 10},
        environment=_environment(),
        dataset_fingerprint="emb-test",
        vector_fingerprint="vdb-test",
        encoder={"model_id": "all-MiniLM-L6-v2"},
        reason="child run failed",
        detail="returncode=1",
    )
    assert failed.status == STATUS_FAILED
    assert failed.constructed_via == "backends.build_adapter"
    assert failed.failure is not None
    assert failed.failure["detail"] == "returncode=1"


def test_parity_record_roundtrips_and_preserves_control(tmp_path: Path) -> None:
    environment = _environment()
    record = ParityRecord(
        schema_version=SCHEMA_VERSION,
        group_id="vdb-group-test",
        run_id="vdb-check-test",
        status=STATUS_COMPLETED,
        role=ROLE_CANDIDATE,
        backend="qdrant_local",
        constructed_via="backends.build_adapter",
        backend_fingerprint=backend_fingerprint_value("qdrant_local"),
        dataset_fingerprint="emb-test",
        vector_fingerprint="vdb-test",
        encoder={"model_id": "all-MiniLM-L6-v2"},
        dependency_fingerprint=dependency_fingerprint_value(environment),
        environment_fingerprint=environment_fingerprint_value(environment),
        environment=environment,
        config={"k": 10},
        control={"role": "control", "backend": CONTROL_BACKEND},
        metrics={"macro": {"means": {"ndcg_at_10": 0.5}}},
        slices=({"slice": "full"},),
        parity={
            "baseline": {"role": "control"},
            "deltas_per_metric": {"ndcg_at_10": 0.0},
            "candidate": {"role": "candidate"},
        },
        failure=None,
        limitations=("no timing in correctness mode",),
    )
    path = save_parity_record(record, tmp_path)
    loaded = load_parity_record(path)

    assert loaded == record
    assert loaded.as_dict()["persistence"] is None
    assert loaded.control is not None
    assert parity_record_from_dict(record.as_dict()) == record


def test_aggregate_runs_excludes_failures_and_does_not_rank() -> None:
    successful = _run_result(run_id="vdb-1")
    failed = make_failed_run_result(
        group_id="vdb-group-test",
        run_id="vdb-2",
        repetition=2,
        backend="faiss_cpu",
        config={"k": 10},
        environment=_environment(),
        dataset_fingerprint="emb-test",
        vector_fingerprint="vdb-test",
        encoder={"model_id": "all-MiniLM-L6-v2"},
        reason="child failed",
    )
    summary = aggregate_runs(
        [successful, failed],
        group_id="vdb-group-test",
        config={"k": 10},
        dataset_fingerprint="emb-test",
        vector_fingerprint="vdb-test",
    )

    assert summary.total_runs == 2
    assert summary.successful_runs == 1
    assert summary.failed_runs[0]["run_id"] == "vdb-2"
    assert summary.metric_means["ndcg_at_10"] == pytest.approx(0.5)
    assert summary.build_seconds_mean == pytest.approx(0.5)
    assert summary.storage_bytes == (4096,)
    assert summary.persistence_verified_runs == 1
    assert "backend" not in summary.as_dict()["metric_means"]
    assert "winner" not in summary.as_dict()


def test_save_summary_uses_backend_specific_path(tmp_path: Path) -> None:
    summary = aggregate_runs(
        [_run_result()],
        group_id="vdb-group-test",
        config={"k": 10},
        dataset_fingerprint="emb-test",
        vector_fingerprint="vdb-test",
    )
    path = save_summary(summary, tmp_path)
    assert path.name == "faiss_cpu.json"
