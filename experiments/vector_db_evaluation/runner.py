"""Phase 4 vector database benchmark runner and CLI.

Correctness (parity) and performance measurements are separate modes. Every
performance repetition runs in a fresh OS process so process high-water memory
is meaningful and native libraries do not coexist. Frozen vectors are generated
once and persisted; children load that artifact and never load a model.

No benchmark is executed by importing this module. Running this CLI to produce
results requires explicit authorization.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .measurement import (
    DEFAULT_SAMPLING_INTERVAL_MS,
    MemoryProvider,
    RssSampler,
    TimingConfig,
    build_backend_memory,
    cleanup_path,
    default_memory_provider,
    directory_footprint,
    measure_inference,
    queries_per_second,
    timed_call,
)
from .results import (
    CONTROL_BACKEND,
    MODE_CORRECTNESS,
    MODE_PERFORMANCE,
    ROLE_CANDIDATE,
    ROLE_CONTROL,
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
    make_failed_parity_record,
    make_failed_run_result,
    parity_record_from_dict,
    run_result_from_dict,
    save_parity_index,
    save_parity_record,
    save_run_result,
    save_summary,
    thread_env,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT_ROOT / "runtime" / "vector_db_evaluation"
DEFAULT_BACKENDS: tuple[str, ...] = ("qdrant_local", "chroma", "faiss_cpu")
DEFAULT_REPETITIONS = 3
DEFAULT_THREADS = 1
DEFAULT_K = 10
DEFAULT_WARMUP_CALLS = 3
DEFAULT_MEASURED_REPETITIONS = 3
DEFAULT_SAVE_INTERVAL_MS = DEFAULT_SAMPLING_INTERVAL_MS
DEFAULT_ROUNDTRIP_TOLERANCE = 1e-5
CHILD_TIMEOUT_SECONDS = 1800
FROZEN_ARTIFACT_VERSION = 1

__all__ = [
    "CHILD_TIMEOUT_SECONDS",
    "DEFAULT_BACKENDS",
    "DEFAULT_K",
    "DEFAULT_REPETITIONS",
    "DEFAULT_THREADS",
    "BenchmarkConfig",
    "ProcessOutcome",
    "RunDependencies",
    "build_child_command",
    "build_parser",
    "config_from_dict",
    "execute_correctness",
    "execute_single_run",
    "load_frozen_vector_set",
    "main",
    "run_all",
    "save_frozen_vector_set",
]


@dataclass(frozen=True)
class BenchmarkConfig:
    """Approved benchmark settings; all settings are explicitly recorded."""

    repetitions: int = DEFAULT_REPETITIONS
    threads: int = DEFAULT_THREADS
    k: int = DEFAULT_K
    warmup_calls: int = DEFAULT_WARMUP_CALLS
    measured_repetitions: int = DEFAULT_MEASURED_REPETITIONS
    sampling_interval_ms: float = DEFAULT_SAVE_INTERVAL_MS
    filters: tuple[tuple[str, str], ...] = ()
    backends: tuple[str, ...] = DEFAULT_BACKENDS
    roundtrip_tolerance: float = DEFAULT_ROUNDTRIP_TOLERANCE
    root: Path = DEFAULT_ROOT

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("repetitions", self.repetitions, 1),
            ("threads", self.threads, 1),
            ("k", self.k, 1),
            ("warmup_calls", self.warmup_calls, 0),
            ("measured_repetitions", self.measured_repetitions, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (
            isinstance(self.sampling_interval_ms, bool)
            or not isinstance(self.sampling_interval_ms, (int, float))
            or not 0 < float(self.sampling_interval_ms) < float("inf")
        ):
            raise ValueError("sampling_interval_ms must be a positive finite number")
        if (
            isinstance(self.roundtrip_tolerance, bool)
            or not isinstance(self.roundtrip_tolerance, (int, float))
            or not 0 <= float(self.roundtrip_tolerance) < float("inf")
        ):
            raise ValueError("roundtrip_tolerance must be a non-negative finite number")
        if not isinstance(self.root, Path):
            raise TypeError("root must be a Path")
        if not isinstance(self.filters, tuple) or not isinstance(self.backends, tuple):
            raise ValueError("filters and backends must be tuples")

    def validate(self) -> None:
        """Validate backend and filter names before any expensive work."""
        from .backends import BACKEND_NAMES
        from .filters import FILTER_FIELDS

        if set(self.backends) - set(BACKEND_NAMES):
            raise ValueError(f"unapproved backend: {sorted(set(self.backends) - set(BACKEND_NAMES))}")
        if not self.backends:
            raise ValueError("at least one backend is required")
        for field, value in self.filters:
            if field not in FILTER_FIELDS:
                raise ValueError(f"unapproved filter field: {field}")
            if not isinstance(value, str) or not value.strip():
                raise ValueError("filter value must be a non-empty string")

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        try:
            relative_root: str | None = str(self.root.relative_to(PROJECT_ROOT))
        except ValueError:
            relative_root = None
        return {
            "repetitions": self.repetitions,
            "threads": self.threads,
            "k": self.k,
            "warmup_calls": self.warmup_calls,
            "measured_repetitions": self.measured_repetitions,
            "sampling_interval_ms": float(self.sampling_interval_ms),
            "filters": [list(item) for item in self.filters],
            "backends": list(self.backends),
            "roundtrip_tolerance": float(self.roundtrip_tolerance),
            "runtime_root": relative_root,
        }


def config_from_dict(payload: Mapping[str, Any]) -> BenchmarkConfig:
    """Rebuild a config from the JSON passed to a child process."""
    data = dict(payload)
    root_value = data.get("runtime_root")
    root = PROJECT_ROOT / root_value if root_value else DEFAULT_ROOT
    return BenchmarkConfig(
        repetitions=int(data["repetitions"]),
        threads=int(data["threads"]),
        k=int(data["k"]),
        warmup_calls=int(data["warmup_calls"]),
        measured_repetitions=int(data["measured_repetitions"]),
        sampling_interval_ms=float(data["sampling_interval_ms"]),
        filters=tuple(tuple(item) for item in data["filters"]),
        backends=tuple(data["backends"]),
        roundtrip_tolerance=float(data["roundtrip_tolerance"]),
        root=root,
    )


@dataclass(frozen=True)
class RunDependencies:
    """Test seams for clocks, providers, loaders, and factories."""

    clock: Callable[[], float] = time.perf_counter
    sampler_clock: Callable[[], float] | None = None
    sleep: Callable[[float], None] | None = None
    memory_provider: MemoryProvider | None = None
    vector_factory: Callable[[], Any] | None = None
    dataset_loader: Callable[[], Any] | None = None
    adapter_factory: Callable[..., Any] | None = None
    control_factory: Callable[[Any], Any] | None = None


@dataclass(frozen=True)
class ProcessOutcome:
    """Captured result of one child process."""

    returncode: int
    stdout: str
    stderr: str


ProcessRunner = Callable[..., ProcessOutcome]


def default_process_runner(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout: int = CHILD_TIMEOUT_SECONDS,
) -> ProcessOutcome:
    """Run one child with the supplied environment captured at creation time."""
    completed = subprocess.run(
        list(command),
        cwd=str(cwd),
        env=dict(env),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return ProcessOutcome(completed.returncode, completed.stdout, completed.stderr)


def _child_environment(config: BenchmarkConfig) -> dict[str, str]:
    env = dict(os.environ)
    env.update(thread_env(config.threads))
    env["HF_HUB_OFFLINE"] = "1"
    return env


def _assert_thread_env(config: BenchmarkConfig) -> None:
    """Fail explicitly when a child did not receive the required CPU limits."""
    for name, value in thread_env(config.threads).items():
        actual = os.environ.get(name)
        if actual != value:
            raise RuntimeError(f"child {name} is {actual!r}, expected {value!r}")


def _new_identifier(prefix: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}-{uuid4().hex[:8]}"


def save_frozen_vector_set(vectors: Any, path: Path) -> Path:
    """Persist an immutable frozen vector artifact with canonical encoding."""
    import numpy as np

    from .vectors import FrozenVectorSet

    if not isinstance(vectors, FrozenVectorSet):
        raise TypeError("vectors must be a FrozenVectorSet")
    if not isinstance(path, Path):
        raise TypeError("path must be a Path")
    payload = {
        "schema_version": FROZEN_ARTIFACT_VERSION,
        "encoder": vectors.encoder.as_dict(),
        "dataset_id": vectors.dataset_id,
        "dataset_version": vectors.dataset_version,
        "dataset_fingerprint": vectors.dataset_fingerprint,
        "passage_ids": list(vectors.passage_ids),
        "query_ids": list(vectors.query_ids),
        "passage_vectors": np.ascontiguousarray(vectors.passage_vectors).tobytes().hex(),
        "query_vectors": np.ascontiguousarray(vectors.query_vectors).tobytes().hex(),
        "passage_metadata": [item.as_dict() for item in vectors.passage_metadata],
        "fingerprint": vectors.fingerprint,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(canonical_json(payload), encoding="utf-8")
    temporary.replace(path)
    return path


def load_frozen_vector_set(path: Path) -> Any:
    """Load and verify a frozen vector artifact; never generate embeddings."""
    import numpy as np

    from .vectors import FrozenEncoder, FrozenVectorSet, PassageMetadata

    if not isinstance(path, Path):
        raise TypeError("path must be a Path")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("frozen artifact must be a JSON object")
    if payload.get("schema_version") != FROZEN_ARTIFACT_VERSION:
        raise ValueError(f"unsupported frozen artifact version: {payload.get('schema_version')}")
    passage_ids = tuple(payload["passage_ids"])
    query_ids = tuple(payload["query_ids"])
    passage_vectors = np.frombuffer(
        bytes.fromhex(payload["passage_vectors"]), dtype=np.float64
    ).reshape(len(passage_ids), -1).copy()
    query_vectors = np.frombuffer(
        bytes.fromhex(payload["query_vectors"]), dtype=np.float64
    ).reshape(len(query_ids), -1).copy()
    vectors = FrozenVectorSet(
        encoder=FrozenEncoder(**payload["encoder"]),
        dataset_id=str(payload["dataset_id"]),
        dataset_version=int(payload["dataset_version"]),
        dataset_fingerprint=str(payload["dataset_fingerprint"]),
        passage_ids=passage_ids,
        query_ids=query_ids,
        passage_vectors=passage_vectors,
        query_vectors=query_vectors,
        passage_metadata=tuple(
            PassageMetadata(**item) for item in payload["passage_metadata"]
        ),
    )
    if vectors.fingerprint != payload["fingerprint"]:
        raise ValueError("frozen artifact fingerprint mismatch")
    return vectors


def _default_vector_factory(threads: int) -> Any:
    """One-time generation step via Phase 3, restricted to the local cache."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from experiments.embedding_evaluation.dataset import load_dataset
    from experiments.embedding_evaluation.formatting import formatter_for
    from experiments.embedding_evaluation.models import CpuExecutionConfig, load_model

    from .vectors import FROZEN_CANDIDATE, frozen_vectors_from_model

    dataset = load_dataset()
    model = load_model(
        candidate=FROZEN_CANDIDATE,
        execution=CpuExecutionConfig(threads=threads),
        formatter=formatter_for(FROZEN_CANDIDATE),
    )
    return frozen_vectors_from_model(dataset, model)


def _ensure_frozen(config: BenchmarkConfig, deps: RunDependencies, root: Path) -> Path:
    vectors = (
        deps.vector_factory()
        if deps.vector_factory is not None
        else _default_vector_factory(config.threads)
    )
    return save_frozen_vector_set(vectors, root / "frozen" / "vectors.json")


def _load_dataset(deps: RunDependencies) -> Any:
    if deps.dataset_loader is not None:
        return deps.dataset_loader()
    from experiments.embedding_evaluation.dataset import load_dataset

    return load_dataset()


def _adapter_factory(deps: RunDependencies) -> Callable[..., Any]:
    if deps.adapter_factory is not None:
        return deps.adapter_factory
    from .backends import build_adapter

    return build_adapter


def _control_factory(deps: RunDependencies) -> Callable[[Any], Any]:
    if deps.control_factory is not None:
        return deps.control_factory
    from .baseline import NumpyExactBaseline

    return NumpyExactBaseline


def _filter_slices(config: BenchmarkConfig) -> list[tuple[str, Any]]:
    from .filters import FieldCondition, MetadataFilter

    slices: list[tuple[str, Any]] = [("full", None)]
    for position, (field, value) in enumerate(config.filters, start=1):
        slices.append(
            (f"filter_{position}_{field}={value}", MetadataFilter((FieldCondition(field, value),)))
        )
    return slices


def _collect_hits(adapter: Any, query_ids: Sequence[str], k: int, filters: Any = None) -> dict[str, Any]:
    return {
        query_id: tuple(adapter.query(query_id, k, filters=filters)) for query_id in query_ids
    }


def _fingerprint_fields(backend: str, vectors: Any, environment: EnvironmentInfo) -> dict[str, Any]:
    return {
        "backend_fingerprint": backend_fingerprint_value(backend),
        "dataset_fingerprint": vectors.dataset_fingerprint,
        "vector_fingerprint": vectors.fingerprint,
        "encoder": dict(vectors.encoder.as_dict()),
        "dependency_fingerprint": dependency_fingerprint_value(environment),
        "environment_fingerprint": environment_fingerprint_value(environment),
    }


def _child_context(
    config: BenchmarkConfig,
    vectors: Any,
    *,
    backend: str,
    constructed_via: str,
    environment: EnvironmentInfo,
) -> dict[str, Any]:
    return {
        "backend": backend,
        "constructed_via": constructed_via,
        **_fingerprint_fields(backend, vectors, environment),
        "environment": environment,
        "config": config.as_dict(),
    }


def execute_correctness(
    config: BenchmarkConfig,
    *,
    backend: str,
    run_id: str,
    group_id: str,
    repetition: int,
    frozen_path: Path,
    dependencies: RunDependencies | None = None,
    verify_env: bool = False,
) -> ParityRecord:
    """Build the NumPy control and one factory candidate; evaluate parity."""
    from experiments.embedding_evaluation.dataset import fingerprint_dataset

    from .metrics import evaluate_backend, parity_deltas

    deps = dependencies or RunDependencies()
    if verify_env:
        _assert_thread_env(config)
    vectors = load_frozen_vector_set(frozen_path)
    dataset = _load_dataset(deps)
    if fingerprint_dataset(dataset) != vectors.dataset_fingerprint:
        raise ValueError("frozen vectors do not match the dataset")
    environment = capture_environment(
        threads=config.threads, child_thread_vars=thread_env(config.threads)
    )
    tmp_dir = config.root / "tmp" / f"{run_id}-{backend}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    adapter: Any = None
    try:
        control = _control_factory(deps)(dataset)
        control.build(vectors)
        adapter = _adapter_factory(deps)(backend, path=tmp_dir)
        adapter.build(vectors)
        query_ids = list(vectors.query_ids)
        slices: list[dict[str, Any]] = []
        for label, filters in _filter_slices(config):
            control_hits = _collect_hits(control, query_ids, config.k, filters)
            candidate_hits = _collect_hits(adapter, query_ids, config.k, filters)
            control_result = evaluate_backend(
                vectors, dataset, control_hits, CONTROL_BACKEND, filters=filters
            )
            candidate_result = evaluate_backend(
                vectors, dataset, candidate_hits, backend, filters=filters
            )
            deltas = parity_deltas(control_result, candidate_result)
            slices.append(
                {
                    "slice": label,
                    "filter": filters.as_dict() if filters is not None else None,
                    "view_fingerprint": control_result.dataset_fingerprint,
                    "control_metrics": control_result.as_dict(),
                    "candidate_metrics": candidate_result.as_dict(),
                    "deltas": deltas,
                }
            )
        full = slices[0]
        parity = {
            "baseline": {
                "role": ROLE_CONTROL,
                "backend": CONTROL_BACKEND,
                "constructed_via": "baseline.NumpyExactBaseline",
                "metrics": full["control_metrics"],
            },
            "deltas_per_metric": full["deltas"],
            "candidate": {
                "role": ROLE_CANDIDATE,
                "backend": backend,
                "constructed_via": "backends.build_adapter",
                "metrics": full["candidate_metrics"],
            },
        }
        record = ParityRecord(
            schema_version=SCHEMA_VERSION,
            group_id=group_id,
            run_id=run_id,
            status=STATUS_COMPLETED,
            role=ROLE_CANDIDATE,
            **_child_context(
                config,
                vectors,
                backend=backend,
                constructed_via="backends.build_adapter",
                environment=environment,
            ),
            control=full["control_metrics"],
            metrics=full["candidate_metrics"],
            slices=tuple(slices),
            parity=parity,
            failure=None,
            limitations=(
                "Correctness mode performs no timing, memory, or persistence measurement.",
                "The control is constructed with NumpyExactBaseline; factory candidates "
                "are constructed only with build_adapter().",
                "NumPy is never a candidate and never participates in performance runs.",
                "Filtered slices use the PR 1 filtered_dataset_view denominators.",
                "Parity deltas are measurements, not backend rankings.",
            ),
        )
        return record
    finally:
        close = getattr(adapter, "close", None)
        if callable(close):
            close()
        cleanup_path(tmp_dir)


def _roundtrip(
    *,
    reopened: Any,
    expected: Mapping[str, Sequence[Any]],
    query_ids: Sequence[str],
    k: int,
    tolerance: float,
) -> dict[str, Any]:
    actual = _collect_hits(reopened, query_ids, k)
    mismatches: list[dict[str, Any]] = []
    rank_id_ok = True
    score_deltas: list[float] = []
    for query_id in query_ids:
        expected_hits = tuple(expected.get(query_id, ()))
        actual_hits = tuple(actual.get(query_id, ()))
        if [item.item_id for item in expected_hits] != [item.item_id for item in actual_hits] or [
            item.rank for item in expected_hits
        ] != [item.rank for item in actual_hits]:
            rank_id_ok = False
            mismatches.append({"query_id": query_id, "reason": "id_or_rank_mismatch"})
            continue
        delta = max(
            (abs(left.score - right.score) for left, right in zip(expected_hits, actual_hits)),
            default=0.0,
        )
        score_deltas.append(delta)
        if delta > tolerance:
            mismatches.append(
                {"query_id": query_id, "reason": "score_mismatch", "score_delta": delta}
            )
    return {
        "status": "verified" if not mismatches else "failed",
        "query_count": len(query_ids),
        "rank_id_match": rank_id_ok,
        "score_max_delta": max(score_deltas) if score_deltas else None,
        "tolerance": float(tolerance),
        "mismatches": mismatches,
    }


def execute_single_run(
    config: BenchmarkConfig,
    *,
    backend: str,
    run_id: str,
    group_id: str,
    repetition: int,
    frozen_path: Path,
    dependencies: RunDependencies | None = None,
    verify_env: bool = False,
) -> BackendRunResult:
    """Build, warm, measure, persist, reopen, verify, and clean up one run."""
    from experiments.embedding_evaluation.dataset import fingerprint_dataset

    from .metrics import evaluate_backend

    deps = dependencies or RunDependencies()
    if verify_env:
        _assert_thread_env(config)
    vectors = load_frozen_vector_set(frozen_path)
    dataset = _load_dataset(deps)
    if fingerprint_dataset(dataset) != vectors.dataset_fingerprint:
        raise ValueError("frozen vectors do not match the dataset")
    environment = capture_environment(
        threads=config.threads, child_thread_vars=thread_env(config.threads)
    )
    run_dir = config.root / "tmp" / run_id
    build_dir = run_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    clock = deps.clock
    provider = deps.memory_provider or default_memory_provider()
    adapter: Any = None
    reopened: Any = None
    try:
        prebuild = provider.read()
        factory = _adapter_factory(deps)
        adapter = factory(backend, path=build_dir)
        build_observation, _ = timed_call(clock, "build", lambda: adapter.build(vectors))

        query_ids = list(vectors.query_ids)
        for _ in range(config.warmup_calls):
            _collect_hits(adapter, query_ids, config.k)
        prequery = provider.read()

        captured: dict[str, Any] = {}

        def query_fn() -> None:
            captured["hits"] = _collect_hits(adapter, query_ids, config.k)

        sampler_kwargs: dict[str, Any] = {
            "provider": provider,
            "interval_ms": config.sampling_interval_ms,
            "clock": deps.sampler_clock or time.perf_counter,
        }
        if deps.sleep is not None:
            sampler_kwargs["sleep"] = deps.sleep
        sampler = RssSampler(**sampler_kwargs)
        sampler.start()
        try:
            timing = measure_inference(
                clock,
                TimingConfig(warmup_calls=0, repetitions=config.measured_repetitions),
                query_fn,
                operation="query_sweep",
            )
        finally:
            sampler.stop()

        full = provider.read()
        sampling = sampler.stats()
        memory = build_backend_memory(
            prebuild=prebuild,
            prequery=prequery,
            full=full,
            sampled_rss_bytes=sampling.max_rss_bytes,
            sampling_interval_ms=sampling.observed_interval_ms,
            sampling=sampling,
        )
        query_stats = dict(timing.as_dict())
        query_stats["queries_per_second"] = queries_per_second(timing, len(query_ids))
        metrics = evaluate_backend(vectors, dataset, captured["hits"], backend).as_dict()

        # Persistence phases are timed separately and never folded into query latency.
        persistence: dict[str, Any] = {}
        save_fn = getattr(adapter, "save", None)
        if callable(save_fn):
            save_observation, _ = timed_call(clock, "persistence_save", save_fn)
            persistence["save_method"] = "explicit_save"
            persistence["save_duration_seconds"] = save_observation.elapsed_seconds
        else:
            persistence["save_method"] = "implicit_in_build"
            persistence["save_duration_seconds"] = None
        close_fn = getattr(adapter, "close", None)
        if callable(close_fn):
            close_observation, _ = timed_call(clock, "persistence_close", close_fn)
            persistence["close_duration_seconds"] = close_observation.elapsed_seconds
        else:
            persistence["close_duration_seconds"] = None

        footprint = directory_footprint(build_dir)
        storage = footprint.as_dict()
        storage["measurement_point"] = "after_close_before_reopen"

        open_fn = getattr(adapter, "open", None)
        if callable(open_fn):

            def reopen_fn() -> Any:
                fresh = factory(backend, path=build_dir)
                fresh.open(vectors)
                return fresh

            reopen_observation, reopened = timed_call(clock, "persistence_reopen", reopen_fn)
            persistence["reopen_duration_seconds"] = reopen_observation.elapsed_seconds
            persistence["reopened_adapter"] = backend
            result = _roundtrip(
                reopened=reopened,
                expected=captured["hits"],
                query_ids=query_ids,
                k=config.k,
                tolerance=config.roundtrip_tolerance,
            )
            persistence["status"] = result["status"]
            persistence["roundtrip"] = result
        else:
            persistence["reopen_duration_seconds"] = None
            persistence["reopened_adapter"] = None
            persistence["status"] = "not_applicable"
            persistence["reason"] = "adapter does not expose open()"
            persistence["roundtrip"] = {
                "status": "not_applicable",
                "query_count": len(query_ids),
                "rank_id_match": None,
                "score_max_delta": None,
                "tolerance": float(config.roundtrip_tolerance),
                "mismatches": [],
            }

        if persistence["save_duration_seconds"] is None:
            persistence.setdefault("limitations", []).append(
                "No explicit save() exists; persistence occurs within build() timing."
            )
        persistence.setdefault("limitations", []).extend(
            (
                "Post-reopen verification compares IDs and ranks exactly and scores "
                "within the recorded tolerance.",
                "Persistence and reopen timings are excluded from query latency.",
            )
        )

        limitations = (
            *memory.limitations,
            "Warm-up sweeps are excluded from latency; one measured call is a full query sweep.",
            "Build timing includes client creation, index creation, and vector insertion.",
            "No backend winner or production selection is inferred.",
        )
        return BackendRunResult(
            schema_version=SCHEMA_VERSION,
            group_id=group_id,
            run_id=run_id,
            repetition=repetition,
            mode=MODE_PERFORMANCE,
            status=STATUS_COMPLETED,
            role=ROLE_CANDIDATE,
            **_child_context(
                config,
                vectors,
                backend=backend,
                constructed_via="backends.build_adapter",
                environment=environment,
            ),
            build=build_observation.as_dict(),
            query=query_stats,
            memory=memory.as_dict(),
            storage=storage,
            persistence=persistence,
            metrics=metrics,
            failure=None,
            limitations=limitations,
        )
    finally:
        for candidate in (reopened, adapter):
            close = getattr(candidate, "close", None)
            if callable(close):
                close()
        cleanup_path(run_dir)


def build_child_command(
    config: BenchmarkConfig,
    *,
    mode: str,
    backend: str,
    run_id: str,
    group_id: str,
    repetition: int,
    frozen_path: Path,
) -> list[str]:
    """Build the fresh-process invocation for one correctness or performance run."""
    return [
        sys.executable,
        "-m",
        "experiments.vector_db_evaluation.runner",
        "--child",
        "--mode",
        mode,
        "--backend",
        backend,
        "--config-json",
        canonical_json(config.as_dict()).strip(),
        "--run-id",
        run_id,
        "--run-group-id",
        group_id,
        "--repetition",
        str(repetition),
        "--frozen-path",
        str(frozen_path),
    ]


def _failure_context(frozen_path: Path) -> tuple[str, str, dict[str, Any]]:
    try:
        vectors = load_frozen_vector_set(frozen_path)
    except Exception:
        return "unknown", "unknown", {}
    return vectors.dataset_fingerprint, vectors.fingerprint, dict(vectors.encoder.as_dict())


def run_all(
    config: BenchmarkConfig,
    *,
    mode: str,
    process_runner: ProcessRunner | None = None,
    group_id: str | None = None,
    dependencies: RunDependencies | None = None,
    frozen_path: Path | None = None,
) -> tuple[list[Any], tuple[Any, ...]]:
    """Run every selected backend in fresh processes and persist all artifacts."""
    if mode not in (MODE_CORRECTNESS, MODE_PERFORMANCE):
        raise ValueError(f"unsupported mode: {mode}")
    config.validate()
    deps = dependencies or RunDependencies()
    group = group_id or _new_identifier("vdb-group")
    output_root = config.root
    runner = process_runner or default_process_runner
    if frozen_path is None:
        raise ValueError(
            "a frozen artifact is required; run --prepare-frozen first and "
            "then supply --frozen-path PATH"
        )
    if not isinstance(frozen_path, Path):
        raise TypeError("frozen_path must be a Path")
    if not frozen_path.exists():
        raise ValueError(
            f"frozen artifact does not exist: {frozen_path}; run --prepare-frozen "
            "first and then supply --frozen-path PATH"
        )
    artifact = frozen_path
    vectors = load_frozen_vector_set(artifact)
    dataset_fingerprint = vectors.dataset_fingerprint
    vector_fingerprint = vectors.fingerprint
    encoder = dict(vectors.encoder.as_dict())
    environment = capture_environment(threads=config.threads)
    env = _child_environment(config)

    records: list[Any] = []
    repetitions = 1 if mode == MODE_CORRECTNESS else config.repetitions
    for backend in config.backends:
        for repetition in range(1, repetitions + 1):
            prefix = "vdb-check" if mode == MODE_CORRECTNESS else "vdb-run"
            run_id = _new_identifier(prefix)
            command = build_child_command(
                config,
                mode=mode,
                backend=backend,
                run_id=run_id,
                group_id=group,
                repetition=repetition,
                frozen_path=artifact,
            )
            outcome = runner(command, cwd=PROJECT_ROOT, env=env, timeout=CHILD_TIMEOUT_SECONDS)
            try:
                payload = json.loads(outcome.stdout)
                if not isinstance(payload, dict):
                    raise ValueError("child output is not a JSON object")
                if mode == MODE_CORRECTNESS:
                    record = parity_record_from_dict(payload)
                    expected_fingerprint = record.dataset_fingerprint
                    expected_vector = record.vector_fingerprint
                else:
                    record = run_result_from_dict(payload)
                    expected_fingerprint = record.dataset_fingerprint
                    expected_vector = record.vector_fingerprint
                if record.status != STATUS_COMPLETED:
                    raise ValueError("child reported a failed run")
                if record.backend != backend:
                    raise ValueError("child backend identity mismatch")
                if (
                    expected_fingerprint != dataset_fingerprint
                    or expected_vector != vector_fingerprint
                ):
                    raise ValueError("child fingerprint mismatch")
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                fp_dataset, fp_vector, fp_encoder = _failure_context(artifact)
                if mode == MODE_CORRECTNESS:
                    record = make_failed_parity_record(
                        group_id=group,
                        run_id=run_id,
                        backend=backend,
                        config=config.as_dict(),
                        environment=environment,
                        dataset_fingerprint=fp_dataset,
                        vector_fingerprint=fp_vector,
                        encoder=fp_encoder,
                        reason=f"child run failed: {type(exc).__name__}: {str(exc)[:300]}",
                        detail=(
                            f"returncode={outcome.returncode}; "
                            f"stderr={outcome.stderr[:1000]}; stdout={outcome.stdout[:500]}"
                        ),
                    )
                else:
                    record = make_failed_run_result(
                        group_id=group,
                        run_id=run_id,
                        repetition=repetition,
                        backend=backend,
                        config=config.as_dict(),
                        environment=environment,
                        dataset_fingerprint=fp_dataset,
                        vector_fingerprint=fp_vector,
                        encoder=fp_encoder,
                        reason=f"child run failed: {type(exc).__name__}: {str(exc)[:300]}",
                        detail=(
                            f"returncode={outcome.returncode}; "
                            f"stderr={outcome.stderr[:1000]}; stdout={outcome.stdout[:500]}"
                        ),
                    )
            if mode == MODE_CORRECTNESS:
                save_parity_record(record, output_root)
            else:
                save_run_result(record, output_root)
            records.append(record)

    summaries: tuple[Any, ...] = ()
    if mode == MODE_CORRECTNESS:
        save_parity_index(records, output_root, config=config.as_dict())
    else:
        grouped: dict[str, list[Any]] = {}
        for item in records:
            grouped.setdefault(item.backend, []).append(item)
        summaries = tuple(
            aggregate_runs(
                items,
                group_id=group,
                config=config.as_dict(),
                dataset_fingerprint=dataset_fingerprint,
                vector_fingerprint=vector_fingerprint,
            )
            for items in grouped.values()
        )
        for summary in summaries:
            save_summary(summary, output_root)
    return records, summaries


def build_parser() -> argparse.ArgumentParser:
    """Return the Phase 4 benchmark CLI parser."""
    parser = argparse.ArgumentParser(
        prog="experiments.vector_db_evaluation.runner",
        description="Run the local vector database evaluation (no automatic downloads).",
    )
    parser.add_argument("--backend", action="append", default=[], help="candidate backend to run")
    parser.add_argument("--all", action="store_true", help="run all approved candidates")
    parser.add_argument("--mode", choices=(MODE_CORRECTNESS, MODE_PERFORMANCE), default=MODE_PERFORMANCE)
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--warmup-calls", type=int, default=DEFAULT_WARMUP_CALLS)
    parser.add_argument("--measured-repetitions", type=int, default=DEFAULT_MEASURED_REPETITIONS)
    parser.add_argument("--sampling-interval-ms", type=float, default=DEFAULT_SAVE_INTERVAL_MS)
    parser.add_argument("--filter", action="append", default=[], metavar="FIELD=VALUE")
    parser.add_argument("--roundtrip-tolerance", type=float, default=DEFAULT_ROUNDTRIP_TOLERANCE)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--frozen-path", type=Path, default=None)
    parser.add_argument("--prepare-frozen", action="store_true", help="generate the frozen artifact once")
    parser.add_argument("--list-backends", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config-json", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--run-id", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--run-group-id", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--repetition", type=int, default=1, help=argparse.SUPPRESS)
    return parser


def _parse_filters(entries: Sequence[str] | None) -> tuple[tuple[str, str], ...]:
    filters: list[tuple[str, str]] = []
    for entry in entries or ():
        if "=" not in entry:
            raise ValueError(f"filter must be FIELD=VALUE: {entry}")
        field, value = entry.split("=", 1)
        if not field.strip() or not value.strip():
            raise ValueError(f"filter must be FIELD=VALUE: {entry}")
        filters.append((field.strip(), value.strip()))
    return tuple(filters)


def _build_config(args: argparse.Namespace) -> BenchmarkConfig:
    return BenchmarkConfig(
        repetitions=args.repetitions,
        threads=args.threads,
        k=args.k,
        warmup_calls=args.warmup_calls,
        measured_repetitions=args.measured_repetitions,
        sampling_interval_ms=args.sampling_interval_ms,
        filters=_parse_filters(args.filter),
        backends=tuple(args.backend) if args.backend and not args.all else DEFAULT_BACKENDS,
        roundtrip_tolerance=args.roundtrip_tolerance,
        root=args.root,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    process_runner: ProcessRunner | None = None,
    group_id: str | None = None,
    dependencies: RunDependencies | None = None,
) -> int:
    """CLI entry point; benchmark execution requires explicit user invocation."""
    args = build_parser().parse_args(argv)
    deps = dependencies or RunDependencies()

    if args.list_backends:
        print(
            canonical_json(
                {
                    "candidates": [
                        {"backend": name, "constructed_via": "backends.build_adapter"}
                        for name in DEFAULT_BACKENDS
                    ],
                    "control": {
                        "backend": CONTROL_BACKEND,
                        "constructed_via": "baseline.NumpyExactBaseline",
                        "performance_candidate": False,
                    },
                }
            ).strip()
        )
        return 0

    if args.child:
        if not args.config_json or not args.run_id or not args.run_group_id or not args.frozen_path:
            print("child invocation requires config and run identifiers", file=sys.stderr)
            return 2
        try:
            child_backends = list(args.backend or [])
            if len(child_backends) != 1:
                print("child invocation requires exactly one --backend", file=sys.stderr)
                return 2
            backend = child_backends[0]
            config = config_from_dict(json.loads(args.config_json))
            config.validate()
            frozen = Path(args.frozen_path)
            if args.mode == MODE_CORRECTNESS:
                result = execute_correctness(
                    config,
                    backend=backend,
                    run_id=args.run_id,
                    group_id=args.run_group_id,
                    repetition=args.repetition,
                    frozen_path=frozen,
                    dependencies=deps,
                    verify_env=True,
                )
            else:
                result = execute_single_run(
                    config,
                    backend=backend,
                    run_id=args.run_id,
                    group_id=args.run_group_id,
                    repetition=args.repetition,
                    frozen_path=frozen,
                    dependencies=deps,
                    verify_env=True,
                )
        except Exception as exc:
            print(f"child run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(canonical_json(result.as_dict()).strip())
        return 0 if result.status == STATUS_COMPLETED else 1

    try:
        config = _build_config(args)
        config.validate()
    except (ValueError, TypeError) as exc:
        print(f"invalid benchmark configuration: {exc}", file=sys.stderr)
        return 2

    if args.validate_only:
        print(canonical_json(config.as_dict()).strip())
        return 0

    if args.prepare_frozen:
        artifact = _ensure_frozen(config, deps, config.root)
        print(
            canonical_json(
                {
                    "frozen_path": str(artifact),
                    "vector_fingerprint": load_frozen_vector_set(artifact).fingerprint,
                }
            ).strip()
        )
        return 0

    try:
        records, _summaries = run_all(
            config,
            mode=args.mode,
            process_runner=process_runner,
            group_id=group_id,
            dependencies=deps,
            frozen_path=args.frozen_path,
        )
    except (ValueError, TypeError) as exc:
        print(f"benchmark cannot start: {exc}", file=sys.stderr)
        return 2
    print(canonical_json({"status": "completed", "run_count": len(records)}).strip())
    return 1 if any(item.status == STATUS_FAILED for item in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
