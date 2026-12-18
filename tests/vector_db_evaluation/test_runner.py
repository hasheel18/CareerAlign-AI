"""Offline tests for the Phase 4 runner using injected fakes only."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from experiments.embedding_evaluation.measurement import MemorySnapshot
from experiments.embedding_evaluation.metrics import METRIC_KEYS
from experiments.vector_db_evaluation.metrics import evaluate_backend
from experiments.vector_db_evaluation.results import (
    CONTROL_BACKEND,
    MODE_CORRECTNESS,
    MODE_PERFORMANCE,
    ROLE_CANDIDATE,
    STATUS_COMPLETED,
    STATUS_FAILED,
    THREAD_ENV_NAMES,
    backend_fingerprint_value,
    canonical_json,
    thread_env,
)
from experiments.vector_db_evaluation.runner import (
    BenchmarkConfig,
    ProcessOutcome,
    RunDependencies,
    build_child_command,
    config_from_dict,
    execute_correctness,
    execute_single_run,
    main,
    run_all,
    save_frozen_vector_set,
)

from .conftest import (
    FakeAdapter,
    FakeAdapterFactory,
    FakeControl,
    FakeMemoryProvider,
    StepClock,
    rank_frozen,
)


def _config(**overrides: Any) -> BenchmarkConfig:
    payload: dict[str, Any] = {
        "repetitions": 1,
        "threads": 1,
        "k": 10,
        "warmup_calls": 1,
        "measured_repetitions": 2,
        "sampling_interval_ms": 25.0,
        "roundtrip_tolerance": 1e-5,
    }
    payload.update(overrides)
    return BenchmarkConfig(**payload)


def _frozen_path(tmp_path: Path, phase4_vectors: Any) -> Path:
    return save_frozen_vector_set(phase4_vectors, tmp_path / "frozen" / "vectors.json")


def _snapshots() -> FakeMemoryProvider:
    return FakeMemoryProvider(
        (
            MemorySnapshot(1000, 1000, "ok"),
            MemorySnapshot(2000, 3000, "ok"),
            MemorySnapshot(2500, 4000, "ok"),
        )
    )


def _dependencies(
    *,
    adapter_factory: Any,
    dataset: Any,
    clock: StepClock | None = None,
    provider: FakeMemoryProvider | None = None,
    sleep: Any = None,
    control_factory: Any = None,
) -> RunDependencies:
    return RunDependencies(
        clock=clock or StepClock(),
        sampler_clock=StepClock(step=0.025),
        sleep=sleep or (lambda seconds: time.sleep(min(float(seconds), 0.001))),
        memory_provider=provider or _snapshots(),
        dataset_loader=lambda: dataset,
        adapter_factory=adapter_factory,
        control_factory=control_factory,
    )


def test_config_validation_and_serialization(tmp_path: Path) -> None:
    config = _config(
        repetitions=2,
        filters=(("category", "technical_skills"),),
        backends=("faiss_cpu",),
        root=tmp_path,
    )
    config.validate()
    data = config.as_dict()
    assert data["filters"] == [["category", "technical_skills"]]
    assert data["backends"] == ["faiss_cpu"]
    assert config_from_dict(data).k == 10

    with pytest.raises(ValueError, match="unapproved backend"):
        _config(backends=("numpy-exact",)).validate()
    with pytest.raises(ValueError, match="unapproved filter field"):
        _config(filters=(("text", "anything"),)).validate()
    with pytest.raises(ValueError, match="k must be"):
        _config(k=0)


def test_frozen_artifact_roundtrip_preserves_identity(tmp_path: Path, phase4_vectors: Any) -> None:
    from experiments.vector_db_evaluation.runner import load_frozen_vector_set

    path = _frozen_path(tmp_path, phase4_vectors)
    loaded = load_frozen_vector_set(path)

    assert loaded.fingerprint == phase4_vectors.fingerprint
    assert loaded.dataset_fingerprint == phase4_vectors.dataset_fingerprint
    assert loaded.passage_ids == phase4_vectors.passage_ids
    assert loaded.query_ids == phase4_vectors.query_ids
    assert loaded.encoder == phase4_vectors.encoder
    assert os.path.exists(path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["fingerprint"] = "vdb-tampered"
    tampered = tmp_path / "tampered.json"
    tampered.write_text(canonical_json(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_frozen_vector_set(tampered)


def test_child_thread_environment_values() -> None:
    assert thread_env(1) == {name: "1" for name in THREAD_ENV_NAMES}
    assert thread_env(2)["OMP_NUM_THREADS"] == "2"


def test_execute_single_run_measures_all_phases_separately(
    tmp_path: Path, phase4_dataset: Any, phase4_vectors: Any
) -> None:
    factory = FakeAdapterFactory()
    deps = _dependencies(
        adapter_factory=factory,
        dataset=phase4_dataset,
        provider=_snapshots(),
    )
    config = _config(root=tmp_path, repetitions=1)
    path = _frozen_path(tmp_path, phase4_vectors)

    result = execute_single_run(
        config,
        backend="faiss_cpu",
        run_id="vdb-run-1",
        group_id="vdb-group-1",
        repetition=1,
        frozen_path=path,
        dependencies=deps,
    )

    assert result.status == STATUS_COMPLETED
    assert result.role == ROLE_CANDIDATE
    assert result.constructed_via == "backends.build_adapter"
    assert result.backend_fingerprint == backend_fingerprint_value("faiss_cpu")
    assert result.build is not None and result.build["elapsed_seconds"] == pytest.approx(0.5)
    assert result.query is not None
    assert result.query["measured_calls"] == 2
    assert result.query["elapsed_seconds"] == pytest.approx(1.0)
    assert result.query["p50_seconds"] == pytest.approx(0.5)
    assert result.query["queries_per_second"] == pytest.approx(4.0)
    assert result.memory is not None and result.memory["checkpoints"]["h_full"] == 4000
    assert result.storage is not None and result.storage["bytes"] > 0
    assert result.storage["measurement_point"] == "after_close_before_reopen"
    assert result.persistence is not None
    assert result.persistence["save_method"] == "explicit_save"
    assert result.persistence["save_duration_seconds"] == pytest.approx(0.5)
    assert result.persistence["close_duration_seconds"] == pytest.approx(0.5)
    assert result.persistence["reopen_duration_seconds"] == pytest.approx(0.5)
    assert result.persistence["status"] == "verified"
    assert result.persistence["roundtrip"]["rank_id_match"] is True
    assert result.persistence["roundtrip"]["query_count"] == 2
    assert result.metrics is not None and "macro" in result.metrics
    assert len(factory.created) == 2
    assert not (tmp_path / "tmp" / "vdb-run-1").exists()


def test_implicit_save_and_failed_roundtrip_are_recorded(
    tmp_path: Path, phase4_dataset: Any, phase4_vectors: Any
) -> None:
    class ImplicitSaveAdapter(FakeAdapter):
        save = None  # type: ignore[assignment]

    class ImplicitFactory:
        def __init__(self) -> None:
            self.created: list[Any] = []

        def __call__(self, name: str, **config: Any) -> Any:
            adapter = ImplicitSaveAdapter(**config)
            self.created.append(adapter)
            return adapter

    implicit_factory = ImplicitFactory()
    deps = _dependencies(
        adapter_factory=implicit_factory,
        dataset=phase4_dataset,
        provider=_snapshots(),
    )
    path = _frozen_path(tmp_path, phase4_vectors)
    result = execute_single_run(
        _config(root=tmp_path),
        backend="chroma",
        run_id="vdb-implicit",
        group_id="vdb-group-1",
        repetition=1,
        frozen_path=path,
        dependencies=deps,
    )
    assert result.persistence is not None
    assert result.persistence["save_method"] == "implicit_in_build"
    assert result.persistence["save_duration_seconds"] is None
    assert result.persistence["status"] == "verified"

    class DivergentAdapter(FakeAdapter):
        def query(self, query_id: str, k: int, filters: Any = None) -> Any:
            hits = super().query(query_id, k, filters)
            if self.opened:
                return tuple(
                    type(hit)(hit.item_id, hit.rank, hit.score + 5.0) for hit in hits
                )
            return hits

    class DivergentFactory:
        def __init__(self) -> None:
            self.created: list[Any] = []

        def __call__(self, name: str, **config: Any) -> Any:
            adapter = DivergentAdapter(**config)
            self.created.append(adapter)
            return adapter

    divergent = DivergentFactory()
    deps = _dependencies(
        adapter_factory=divergent,
        dataset=phase4_dataset,
        provider=_snapshots(),
    )
    failed = execute_single_run(
        _config(root=tmp_path),
        backend="faiss_cpu",
        run_id="vdb-divergent",
        group_id="vdb-group-1",
        repetition=1,
        frozen_path=path,
        dependencies=deps,
    )
    assert failed.status == STATUS_COMPLETED
    assert failed.persistence is not None
    assert failed.persistence["status"] == "failed"
    assert failed.persistence["roundtrip"]["rank_id_match"] is True
    assert failed.persistence["roundtrip"]["score_max_delta"] > 1e-5


def test_execute_correctness_uses_separate_numpy_control(
    tmp_path: Path, phase4_dataset: Any, phase4_vectors: Any
) -> None:
    factory = FakeAdapterFactory()
    control_factory = lambda dataset: FakeControl(dataset)  # noqa: E731
    deps = _dependencies(
        adapter_factory=factory,
        dataset=phase4_dataset,
        control_factory=control_factory,
    )
    config = _config(
        root=tmp_path,
        k=10,
        filters=(("category", "technical_skills"),),
    )
    path = _frozen_path(tmp_path, phase4_vectors)

    record = execute_correctness(
        config,
        backend="qdrant_local",
        run_id="vdb-check-1",
        group_id="vdb-group-1",
        repetition=1,
        frozen_path=path,
        dependencies=deps,
    )

    assert record.status == STATUS_COMPLETED
    assert record.constructed_via == "backends.build_adapter"
    assert record.parity is not None
    assert record.parity["baseline"]["constructed_via"] == "baseline.NumpyExactBaseline"
    assert record.parity["baseline"]["backend"] == CONTROL_BACKEND
    assert set(record.parity["deltas_per_metric"]) == set(METRIC_KEYS)
    assert len(record.slices) == 2
    assert record.as_dict()["persistence"] is None
    assert "build" not in record.as_dict() and "query" not in record.as_dict()
    assert len(factory.created) == 1


def test_child_command_carries_mode_backend_and_frozen_artifact(tmp_path: Path) -> None:
    command = build_child_command(
        _config(root=tmp_path),
        mode=MODE_PERFORMANCE,
        backend="chroma",
        run_id="vdb-run-1",
        group_id="vdb-group-1",
        repetition=2,
        frozen_path=tmp_path / "frozen.json",
    )
    assert "experiments.vector_db_evaluation.runner" in command
    assert "--child" in command
    assert command[command.index("--mode") + 1] == MODE_PERFORMANCE
    assert command[command.index("--backend") + 1] == "chroma"
    assert command[command.index("--frozen-path") + 1] == str(tmp_path / "frozen.json")


def test_run_all_performance_preserves_failures_and_aggregates(
    tmp_path: Path, phase4_dataset: Any, phase4_vectors: Any
) -> None:
    path = _frozen_path(tmp_path, phase4_vectors)
    config = _config(root=tmp_path, backends=("faiss_cpu",), repetitions=2)
    deps = _dependencies(
        adapter_factory=FakeAdapterFactory(),
        dataset=phase4_dataset,
        provider=_snapshots(),
    )
    seen_env: dict[str, str] = {}

    def process_runner(command: Any, *, cwd: Path, env: Any, timeout: int) -> ProcessOutcome:
        seen_env.update(env)
        backend = command[command.index("--backend") + 1]
        repetition = int(command[command.index("--repetition") + 1])
        result = execute_single_run(
            config,
            backend=backend,
            run_id=f"vdb-run-{repetition}",
            group_id="vdb-group-1",
            repetition=repetition,
            frozen_path=path,
            dependencies=deps,
        )
        return ProcessOutcome(0, canonical_json(result.as_dict()).strip(), "")

    results, summaries = run_all(
        config,
        mode=MODE_PERFORMANCE,
        process_runner=process_runner,
        group_id="vdb-group-1",
        dependencies=deps,
        frozen_path=path,
    )
    assert len(results) == 2
    assert all(item.status == STATUS_COMPLETED for item in results)
    assert len(summaries) == 1
    assert summaries[0].successful_runs == 2
    assert seen_env["OMP_NUM_THREADS"] == "1"
    assert len(list((tmp_path / "runs").glob("*.json"))) == 2
    assert (tmp_path / "summaries" / "faiss_cpu.json").exists()

    def failing_runner(command: Any, *, cwd: Path, env: Any, timeout: int) -> ProcessOutcome:
        return ProcessOutcome(1, "not json", "boom")

    failed_results, failed_summaries = run_all(
        _config(root=tmp_path, backends=("faiss_cpu",), repetitions=1),
        mode=MODE_PERFORMANCE,
        process_runner=failing_runner,
        group_id="vdb-group-2",
        dependencies=deps,
        frozen_path=path,
    )
    assert failed_results[0].status == STATUS_FAILED
    assert failed_summaries[0].failed_runs


def test_run_all_correctness_writes_parity_index(
    tmp_path: Path, phase4_dataset: Any, phase4_vectors: Any
) -> None:
    path = _frozen_path(tmp_path, phase4_vectors)
    config = _config(root=tmp_path, backends=("chroma",))

    def process_runner(command: Any, *, cwd: Path, env: Any, timeout: int) -> ProcessOutcome:
        result = execute_correctness(
            config,
            backend="chroma",
            run_id="vdb-check-1",
            group_id="vdb-group-1",
            repetition=1,
            frozen_path=path,
            dependencies=_dependencies(
                adapter_factory=FakeAdapterFactory(),
                dataset=phase4_dataset,
                control_factory=lambda dataset: FakeControl(dataset),
            ),
        )
        return ProcessOutcome(0, canonical_json(result.as_dict()).strip(), "")

    records, summaries = run_all(
        config,
        mode=MODE_CORRECTNESS,
        process_runner=process_runner,
        group_id="vdb-group-1",
        dependencies=_dependencies(adapter_factory=FakeAdapterFactory(), dataset=phase4_dataset),
        frozen_path=path,
    )
    assert len(records) == 1
    assert summaries == ()
    assert (tmp_path / "parity" / "index.json").exists()
    assert len(list((tmp_path / "parity").glob("vdb-check*.json"))) == 1


def test_normal_runs_require_existing_frozen_artifact_and_never_generate_vectors(
    tmp_path: Path, capsys: Any
) -> None:
    calls: list[str] = []

    def vector_factory() -> Any:
        calls.append("called")
        raise AssertionError("vector factory must not run outside --prepare-frozen")

    deps = RunDependencies(vector_factory=vector_factory)

    def unexpected_runner(command: Any, *, cwd: Path, env: Any, timeout: int) -> ProcessOutcome:
        pytest.fail("child process must not start without a frozen artifact")

    config = _config(root=tmp_path, backends=("faiss_cpu",))
    for mode in (MODE_PERFORMANCE, MODE_CORRECTNESS):
        with pytest.raises(ValueError, match="--prepare-frozen"):
            run_all(
                config,
                mode=mode,
                process_runner=unexpected_runner,
                dependencies=deps,
            )
        with pytest.raises(ValueError, match="--prepare-frozen"):
            run_all(
                config,
                mode=mode,
                process_runner=unexpected_runner,
                dependencies=deps,
                frozen_path=tmp_path / "missing.json",
            )

    assert calls == []

    assert main(["--root", str(tmp_path)], process_runner=unexpected_runner, dependencies=deps) == 2
    assert "--prepare-frozen" in capsys.readouterr().err
    assert calls == []


def test_cli_list_and_validate_only(capsys: Any) -> None:
    assert main(["--list-backends"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [item["backend"] for item in listed["candidates"]] == [
        "qdrant_local",
        "chroma",
        "faiss_cpu",
    ]
    assert listed["control"]["constructed_via"] == "baseline.NumpyExactBaseline"
    assert listed["control"]["performance_candidate"] is False

    assert main(["--validate-only"]) == 0
    validated = json.loads(capsys.readouterr().out)
    assert validated["k"] == 10
    assert main(["--backend", "numpy-exact", "--validate-only"]) == 2


def test_child_rejects_wrong_thread_environment(
    tmp_path: Path, phase4_dataset: Any, phase4_vectors: Any, monkeypatch: Any
) -> None:
    for name in THREAD_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    path = _frozen_path(tmp_path, phase4_vectors)
    deps = _dependencies(
        adapter_factory=FakeAdapterFactory(),
        dataset=phase4_dataset,
        provider=_snapshots(),
    )
    with pytest.raises(RuntimeError, match="OMP_NUM_THREADS"):
        execute_single_run(
            _config(root=tmp_path),
            backend="faiss_cpu",
            run_id="vdb-env",
            group_id="vdb-group-1",
            repetition=1,
            frozen_path=path,
            dependencies=deps,
            verify_env=True,
        )


def test_filtered_correctness_uses_pr1_metrics(tmp_path: Path, phase4_dataset: Any, phase4_vectors: Any) -> None:
    from experiments.embedding_evaluation.dataset import fingerprint_dataset

    from experiments.vector_db_evaluation.filters import FieldCondition, MetadataFilter
    from experiments.vector_db_evaluation.metrics import filtered_dataset_view

    filters = MetadataFilter((FieldCondition("category", "technical_skills"),))
    view = filtered_dataset_view(phase4_dataset, filters)
    hits = {
        query_id: rank_frozen(phase4_vectors, query_id, 10, filters)
        for query_id in phase4_vectors.query_ids
    }
    evaluation = evaluate_backend(
        phase4_vectors, phase4_dataset, hits, "faiss_cpu", filters=filters
    )
    assert evaluation.dataset_fingerprint != phase4_vectors.dataset_fingerprint
    assert evaluation.dataset_fingerprint == fingerprint_dataset(view)
    assert evaluation.macro.eligible_queries["ndcg_at_10"] == 2
