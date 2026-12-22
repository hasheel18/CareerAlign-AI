"""Result schemas, fingerprints, persistence, and aggregation for Phase 4.

Only machine-readable artifacts are produced. Generated files belong under the
ignored ``runtime/`` tree. No backend is constructed here and no winner is
selected: aggregates are strictly per backend.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from experiments.embedding_evaluation.metrics import METRIC_KEYS

SCHEMA_VERSION = 1
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
_STATUSES = frozenset({STATUS_COMPLETED, STATUS_FAILED})
ROLE_CONTROL = "control"
ROLE_CANDIDATE = "candidate"
_ROLES = frozenset({ROLE_CONTROL, ROLE_CANDIDATE})
MODE_CORRECTNESS = "correctness"
MODE_PERFORMANCE = "performance"
_MODES = frozenset({MODE_CORRECTNESS, MODE_PERFORMANCE})
CONTROL_BACKEND = "numpy-exact"

THREAD_ENV_NAMES: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

# Stable, path-free identities. Native libraries are never imported to derive
# these; the descriptors describe the approved adapter configuration only.
BACKEND_DESCRIPTORS: dict[str, dict[str, str]] = {
    "qdrant_local": {
        "adapter": "QdrantLocalAdapter",
        "index": "local_exact_cosine",
        "storage": "embedded_persistent_path",
    },
    "chroma": {
        "adapter": "ChromaAdapter",
        "index": "hnsw_cosine_approximate",
        "storage": "PersistentClient",
    },
    "faiss_cpu": {
        "adapter": "FaissCpuAdapter",
        "index": "IndexFlatIP_float32",
        "storage": "index_faiss_plus_metadata_sidecar",
    },
    CONTROL_BACKEND: {
        "adapter": "NumpyExactBaseline",
        "index": "numpy_exact_cosine",
        "storage": "in_memory_control",
    },
}

__all__ = [
    "BACKEND_DESCRIPTORS",
    "CONTROL_BACKEND",
    "MODE_CORRECTNESS",
    "MODE_PERFORMANCE",
    "ROLE_CANDIDATE",
    "ROLE_CONTROL",
    "SCHEMA_VERSION",
    "STATUS_COMPLETED",
    "STATUS_FAILED",
    "THREAD_ENV_NAMES",
    "AggregatedResult",
    "BackendRunResult",
    "EnvironmentInfo",
    "ParityRecord",
    "aggregate_runs",
    "backend_fingerprint_value",
    "canonical_json",
    "capture_environment",
    "dependency_fingerprint_value",
    "environment_fingerprint_value",
    "load_parity_record",
    "load_run_result",
    "make_failed_parity_record",
    "make_failed_run_result",
    "parity_record_from_dict",
    "run_result_from_dict",
    "save_parity_index",
    "save_parity_record",
    "save_run_result",
    "save_summary",
]


@dataclass(frozen=True)
class EnvironmentInfo:
    """Runtime facts recorded verbatim; versions are never guessed."""

    python_version: str
    implementation: str
    platform: str
    processor: str
    cpu_count: int | None
    package_versions: dict[str, str]
    thread_settings: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "python_version": self.python_version,
            "implementation": self.implementation,
            "platform": self.platform,
            "processor": self.processor,
            "cpu_count": self.cpu_count,
            "package_versions": dict(self.package_versions),
            "thread_settings": dict(self.thread_settings),
        }


def canonical_json(payload: Mapping[str, Any]) -> str:
    """Return deterministic JSON text with exactly one trailing newline."""
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    return (
        json.dumps(
            dict(payload),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )


def _sha256(prefix: str, payload: Mapping[str, Any]) -> str:
    text = canonical_json(payload).strip()
    return f"{prefix}-{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def thread_env(threads: int) -> dict[str, str]:
    """Return the native thread-limit variables applied to each child."""
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    return {name: str(threads) for name in THREAD_ENV_NAMES}


def capture_environment(
    *,
    threads: int,
    child_thread_vars: Mapping[str, str] | None = None,
) -> EnvironmentInfo:
    """Record actual package versions, platform, and child thread settings."""
    tracked = (
        "numpy",
        "qdrant-client",
        "chromadb",
        "faiss-cpu",
        "sentence-transformers",
        "pytest",
    )
    versions: dict[str, str] = {}
    for name in tracked:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "unavailable"
    if child_thread_vars is None:
        settings: dict[str, Any] = {
            "configured_threads": threads,
            **{name: os.environ.get(name) for name in THREAD_ENV_NAMES},
        }
    else:
        values = dict(child_thread_vars)
        for name in THREAD_ENV_NAMES:
            if name not in values:
                raise ValueError(f"missing child thread variable: {name}")
            if values[name] != str(threads):
                raise ValueError(f"child thread variable {name} does not match threads")
        settings = {
            "configured_threads": threads,
            **values,
            "child_env_verified": True,
        }
    return EnvironmentInfo(
        python_version=platform.python_version(),
        implementation=platform.python_implementation(),
        platform=platform.platform(),
        processor=platform.processor() or "unavailable",
        cpu_count=os.cpu_count(),
        package_versions=versions,
        thread_settings=settings,
    )


def backend_fingerprint_value(name: str) -> str:
    """Return the stable descriptor fingerprint for an approved backend."""
    descriptor = BACKEND_DESCRIPTORS.get(name)
    if descriptor is None:
        raise ValueError(f"unknown backend descriptor: {name}")
    return _sha256("vdbbe", {"backend": name, **descriptor})


def dependency_fingerprint_value(environment: EnvironmentInfo) -> str:
    """Return a fingerprint of the tracked dependency versions."""
    if not isinstance(environment, EnvironmentInfo):
        raise TypeError("environment must be an EnvironmentInfo")
    return _sha256("vdbdep", dict(environment.package_versions))


def environment_fingerprint_value(environment: EnvironmentInfo) -> str:
    """Return a fingerprint of the recorded runtime environment."""
    if not isinstance(environment, EnvironmentInfo):
        raise TypeError("environment must be an EnvironmentInfo")
    return _sha256("vdbenv", environment.as_dict())


def _validate_common(
    *,
    schema_version: int,
    group_id: str,
    run_id: str,
    status: str,
    role: str,
    backend: str,
    constructed_via: str,
    dataset_fingerprint: str,
    vector_fingerprint: str,
) -> None:
    if schema_version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {schema_version}")
    for name, value in (
        ("group_id", group_id),
        ("run_id", run_id),
        ("backend", backend),
        ("constructed_via", constructed_via),
        ("dataset_fingerprint", dataset_fingerprint),
        ("vector_fingerprint", vector_fingerprint),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if status not in _STATUSES:
        raise ValueError(f"unsupported status: {status}")
    if role not in _ROLES:
        raise ValueError(f"unsupported role: {role}")


@dataclass(frozen=True)
class BackendRunResult:
    """One complete performance run of one candidate in one fresh process."""

    schema_version: int
    group_id: str
    run_id: str
    repetition: int
    mode: str
    status: str
    role: str
    backend: str
    constructed_via: str
    backend_fingerprint: str
    dataset_fingerprint: str
    vector_fingerprint: str
    encoder: dict[str, Any]
    dependency_fingerprint: str
    environment_fingerprint: str
    environment: EnvironmentInfo
    config: dict[str, Any]
    build: dict[str, Any] | None
    query: dict[str, Any] | None
    memory: dict[str, Any] | None
    storage: dict[str, Any] | None
    persistence: dict[str, Any] | None
    metrics: dict[str, Any] | None
    failure: dict[str, Any] | None
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        _validate_common(
            schema_version=self.schema_version,
            group_id=self.group_id,
            run_id=self.run_id,
            status=self.status,
            role=self.role,
            backend=self.backend,
            constructed_via=self.constructed_via,
            dataset_fingerprint=self.dataset_fingerprint,
            vector_fingerprint=self.vector_fingerprint,
        )
        if self.mode != MODE_PERFORMANCE:
            raise ValueError(f"unsupported mode: {self.mode}")
        if (
            isinstance(self.repetition, bool)
            or not isinstance(self.repetition, int)
            or self.repetition < 1
        ):
            raise ValueError("repetition must be a positive integer")
        if not isinstance(self.encoder, Mapping):
            raise ValueError("encoder must be a mapping")
        if self.status == STATUS_FAILED and self.failure is None:
            raise ValueError("a failed run must retain failure information")
        if not isinstance(self.environment, EnvironmentInfo):
            raise TypeError("environment must be an EnvironmentInfo")

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "schema_version": self.schema_version,
            "group_id": self.group_id,
            "run_id": self.run_id,
            "repetition": self.repetition,
            "mode": self.mode,
            "status": self.status,
            "role": self.role,
            "backend": self.backend,
            "constructed_via": self.constructed_via,
            "backend_fingerprint": self.backend_fingerprint,
            "dataset_fingerprint": self.dataset_fingerprint,
            "vector_fingerprint": self.vector_fingerprint,
            "encoder": dict(self.encoder),
            "dependency_fingerprint": self.dependency_fingerprint,
            "environment_fingerprint": self.environment_fingerprint,
            "environment": self.environment.as_dict(),
            "config": dict(self.config),
            "build": self.build,
            "query": self.query,
            "memory": self.memory,
            "storage": self.storage,
            "persistence": self.persistence,
            "metrics": self.metrics,
            "failure": self.failure,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class ParityRecord:
    """One correctness run comparing a factory candidate with the NumPy control."""

    schema_version: int
    group_id: str
    run_id: str
    status: str
    role: str
    backend: str
    constructed_via: str
    backend_fingerprint: str
    dataset_fingerprint: str
    vector_fingerprint: str
    encoder: dict[str, Any]
    dependency_fingerprint: str
    environment_fingerprint: str
    environment: EnvironmentInfo
    config: dict[str, Any]
    control: dict[str, Any] | None
    metrics: dict[str, Any] | None
    slices: tuple[dict[str, Any], ...]
    parity: dict[str, Any] | None
    failure: dict[str, Any] | None
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        _validate_common(
            schema_version=self.schema_version,
            group_id=self.group_id,
            run_id=self.run_id,
            status=self.status,
            role=self.role,
            backend=self.backend,
            constructed_via=self.constructed_via,
            dataset_fingerprint=self.dataset_fingerprint,
            vector_fingerprint=self.vector_fingerprint,
        )
        if self.role != ROLE_CANDIDATE:
            raise ValueError("a parity record role must be candidate")
        if self.status == STATUS_FAILED and self.failure is None:
            raise ValueError("a failed parity record must retain failure information")
        if not isinstance(self.environment, EnvironmentInfo):
            raise TypeError("environment must be an EnvironmentInfo")
        if not isinstance(self.slices, tuple):
            raise ValueError("slices must be a tuple")

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "schema_version": self.schema_version,
            "group_id": self.group_id,
            "run_id": self.run_id,
            "mode": MODE_CORRECTNESS,
            "status": self.status,
            "role": self.role,
            "backend": self.backend,
            "constructed_via": self.constructed_via,
            "backend_fingerprint": self.backend_fingerprint,
            "dataset_fingerprint": self.dataset_fingerprint,
            "vector_fingerprint": self.vector_fingerprint,
            "encoder": dict(self.encoder),
            "dependency_fingerprint": self.dependency_fingerprint,
            "environment_fingerprint": self.environment_fingerprint,
            "environment": self.environment.as_dict(),
            "config": dict(self.config),
            "control": self.control,
            "metrics": self.metrics,
            "slices": [dict(item) for item in self.slices],
            "parity": self.parity,
            "persistence": None,
            "failure": self.failure,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class AggregatedResult:
    """Aggregate over successful performance repetitions of one backend."""

    schema_version: int
    group_id: str
    backend: str
    constructed_via: str
    backend_fingerprint: str
    dataset_fingerprint: str
    vector_fingerprint: str
    dependency_fingerprint: str
    environment_fingerprint: str
    config: dict[str, Any]
    total_runs: int
    successful_runs: int
    failed_runs: tuple[dict[str, Any], ...]
    run_ids: tuple[str, ...]
    metric_means: dict[str, float | None]
    latency_means: dict[str, float | None]
    build_seconds_mean: float | None
    storage_bytes: tuple[int, ...]
    persistence_verified_runs: int
    limitations: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "schema_version": self.schema_version,
            "group_id": self.group_id,
            "backend": self.backend,
            "constructed_via": self.constructed_via,
            "backend_fingerprint": self.backend_fingerprint,
            "dataset_fingerprint": self.dataset_fingerprint,
            "vector_fingerprint": self.vector_fingerprint,
            "dependency_fingerprint": self.dependency_fingerprint,
            "environment_fingerprint": self.environment_fingerprint,
            "config": dict(self.config),
            "total_runs": self.total_runs,
            "successful_runs": self.successful_runs,
            "failed_runs": [dict(item) for item in self.failed_runs],
            "run_ids": list(self.run_ids),
            "metric_means": dict(self.metric_means),
            "latency_means": dict(self.latency_means),
            "build_seconds_mean": self.build_seconds_mean,
            "storage_bytes": list(self.storage_bytes),
            "persistence_verified_runs": self.persistence_verified_runs,
            "limitations": list(self.limitations),
        }


def _environment_from_dict(payload: Mapping[str, Any]) -> EnvironmentInfo:
    env = payload.get("environment")
    if not isinstance(env, Mapping):
        raise ValueError("result has no valid environment")
    return EnvironmentInfo(
        python_version=str(env["python_version"]),
        implementation=str(env["implementation"]),
        platform=str(env["platform"]),
        processor=str(env["processor"]),
        cpu_count=env.get("cpu_count"),
        package_versions=dict(env["package_versions"]),
        thread_settings=dict(env["thread_settings"]),
    )


def run_result_from_dict(payload: Mapping[str, Any]) -> BackendRunResult:
    """Rebuild a performance run result from persisted or child JSON."""
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    data = dict(payload)
    return BackendRunResult(
        schema_version=int(data["schema_version"]),
        group_id=str(data["group_id"]),
        run_id=str(data["run_id"]),
        repetition=int(data["repetition"]),
        mode=str(data.get("mode", MODE_PERFORMANCE)),
        status=str(data["status"]),
        role=str(data["role"]),
        backend=str(data["backend"]),
        constructed_via=str(data["constructed_via"]),
        backend_fingerprint=str(data["backend_fingerprint"]),
        dataset_fingerprint=str(data["dataset_fingerprint"]),
        vector_fingerprint=str(data["vector_fingerprint"]),
        encoder=dict(data["encoder"]),
        dependency_fingerprint=str(data["dependency_fingerprint"]),
        environment_fingerprint=str(data["environment_fingerprint"]),
        environment=_environment_from_dict(data),
        config=dict(data["config"]),
        build=data.get("build"),
        query=data.get("query"),
        memory=data.get("memory"),
        storage=data.get("storage"),
        persistence=data.get("persistence"),
        metrics=data.get("metrics"),
        failure=data.get("failure"),
        limitations=tuple(data.get("limitations", ())),
    )


def parity_record_from_dict(payload: Mapping[str, Any]) -> ParityRecord:
    """Rebuild a correctness parity record from persisted or child JSON."""
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    data = dict(payload)
    return ParityRecord(
        schema_version=int(data["schema_version"]),
        group_id=str(data["group_id"]),
        run_id=str(data["run_id"]),
        status=str(data["status"]),
        role=str(data["role"]),
        backend=str(data["backend"]),
        constructed_via=str(data["constructed_via"]),
        backend_fingerprint=str(data["backend_fingerprint"]),
        dataset_fingerprint=str(data["dataset_fingerprint"]),
        vector_fingerprint=str(data["vector_fingerprint"]),
        encoder=dict(data["encoder"]),
        dependency_fingerprint=str(data["dependency_fingerprint"]),
        environment_fingerprint=str(data["environment_fingerprint"]),
        environment=_environment_from_dict(data),
        config=dict(data["config"]),
        control=data.get("control"),
        metrics=data.get("metrics"),
        slices=tuple(data.get("slices", ())),
        parity=data.get("parity"),
        failure=data.get("failure"),
        limitations=tuple(data.get("limitations", ())),
    )


def make_failed_run_result(
    *,
    group_id: str,
    run_id: str,
    repetition: int,
    backend: str,
    config: Mapping[str, Any],
    environment: EnvironmentInfo,
    dataset_fingerprint: str,
    vector_fingerprint: str,
    encoder: Mapping[str, Any] | None = None,
    reason: str,
    detail: str = "",
) -> BackendRunResult:
    """Create an explicit failed performance record; failures are never dropped."""
    return BackendRunResult(
        schema_version=SCHEMA_VERSION,
        group_id=group_id,
        run_id=run_id,
        repetition=repetition,
        mode=MODE_PERFORMANCE,
        status=STATUS_FAILED,
        role=ROLE_CANDIDATE,
        backend=backend,
        constructed_via="backends.build_adapter",
        backend_fingerprint=backend_fingerprint_value(backend),
        dataset_fingerprint=dataset_fingerprint,
        vector_fingerprint=vector_fingerprint,
        encoder=dict(encoder or {}),
        dependency_fingerprint=dependency_fingerprint_value(environment),
        environment_fingerprint=environment_fingerprint_value(environment),
        environment=environment,
        config=dict(config),
        build=None,
        query=None,
        memory=None,
        storage=None,
        persistence=None,
        metrics=None,
        failure={"reason": reason[:1000], "detail": detail[:2000]},
        limitations=("Failed runs contribute to no aggregate measurement or metric.",),
    )


def make_failed_parity_record(
    *,
    group_id: str,
    run_id: str,
    backend: str,
    config: Mapping[str, Any],
    environment: EnvironmentInfo,
    dataset_fingerprint: str,
    vector_fingerprint: str,
    encoder: Mapping[str, Any] | None = None,
    reason: str,
    detail: str = "",
) -> ParityRecord:
    """Create an explicit failed correctness record."""
    return ParityRecord(
        schema_version=SCHEMA_VERSION,
        group_id=group_id,
        run_id=run_id,
        status=STATUS_FAILED,
        role=ROLE_CANDIDATE,
        backend=backend,
        constructed_via="backends.build_adapter",
        backend_fingerprint=backend_fingerprint_value(backend),
        dataset_fingerprint=dataset_fingerprint,
        vector_fingerprint=vector_fingerprint,
        encoder=dict(encoder or {}),
        dependency_fingerprint=dependency_fingerprint_value(environment),
        environment_fingerprint=environment_fingerprint_value(environment),
        environment=environment,
        config=dict(config),
        control=None,
        metrics=None,
        slices=(),
        parity=None,
        failure={"reason": reason[:1000], "detail": detail[:2000]},
        limitations=("Failed correctness runs contribute to no parity result.",),
    )


def _atomic_write(payload: Mapping[str, Any], path: Path) -> Path:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(canonical_json(payload), encoding="utf-8")
    temporary.replace(path)
    return path


def save_run_result(result: BackendRunResult, root: Path) -> Path:
    """Atomically persist one performance run under ``root/runs/``."""
    if not isinstance(root, Path):
        raise TypeError("root must be a Path")
    directory = root / "runs"
    directory.mkdir(parents=True, exist_ok=True)
    return _atomic_write(result.as_dict(), directory / f"{result.run_id}.json")


def load_run_result(path: Path) -> BackendRunResult:
    """Load and validate a persisted performance run result."""
    if not isinstance(path, Path):
        raise TypeError("path must be a Path")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return run_result_from_dict(payload)


def save_parity_record(record: ParityRecord, root: Path) -> Path:
    """Atomically persist one correctness record under ``root/parity/``."""
    if not isinstance(root, Path):
        raise TypeError("root must be a Path")
    directory = root / "parity"
    directory.mkdir(parents=True, exist_ok=True)
    return _atomic_write(record.as_dict(), directory / f"{record.run_id}.json")


def load_parity_record(path: Path) -> ParityRecord:
    """Load and validate a persisted correctness record."""
    if not isinstance(path, Path):
        raise TypeError("path must be a Path")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return parity_record_from_dict(payload)


def save_parity_index(
    records: Sequence[ParityRecord],
    root: Path,
    *,
    config: Mapping[str, Any],
) -> Path:
    """Persist a non-ranking index of correctness results."""
    if not isinstance(root, Path):
        raise TypeError("root must be a Path")
    directory = root / "parity"
    directory.mkdir(parents=True, exist_ok=True)
    return _atomic_write(
        {
            "schema_version": SCHEMA_VERSION,
            "config": dict(config),
            "records": [
                {
                    "run_id": item.run_id,
                    "backend": item.backend,
                    "status": item.status,
                    "backend_fingerprint": item.backend_fingerprint,
                    "dataset_fingerprint": item.dataset_fingerprint,
                    "vector_fingerprint": item.vector_fingerprint,
                    "deltas_per_metric": (item.parity or {}).get("deltas_per_metric"),
                }
                for item in records
            ],
            "limitations": [
                "Delta signs are measurements against the NumPy control, not a backend ranking.",
                "Failed correctness runs are listed with status failed and no deltas.",
            ],
        },
        directory / "index.json",
    )


def _mean(values: Sequence[float]) -> float | None:
    numeric = [float(value) for value in values]
    return sum(numeric) / len(numeric) if numeric else None


def aggregate_runs(
    results: Sequence[BackendRunResult],
    *,
    group_id: str,
    config: Mapping[str, Any],
    dataset_fingerprint: str,
    vector_fingerprint: str,
) -> AggregatedResult:
    """Aggregate successful performance runs of a single backend only."""
    if not results:
        raise ValueError("no run results to aggregate")
    first = results[0]
    for item in results:
        if item.backend != first.backend:
            raise ValueError("cannot aggregate results from different backends")
        if item.dataset_fingerprint != dataset_fingerprint:
            raise ValueError("dataset fingerprint differs across aggregated runs")
        if item.vector_fingerprint != vector_fingerprint:
            raise ValueError("vector fingerprint differs across aggregated runs")

    successful = [item for item in results if item.status == STATUS_COMPLETED]
    failures = tuple(
        {"run_id": item.run_id, "repetition": item.repetition, **dict(item.failure or {})}
        for item in results
        if item.status == STATUS_FAILED
    )

    metric_means: dict[str, float | None] = {}
    for key in METRIC_KEYS:
        values = []
        for item in successful:
            value = ((item.metrics or {}).get("macro") or {}).get("means", {}).get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.append(float(value))
        metric_means[key] = _mean(values)

    latency_means: dict[str, float | None] = {}
    for key in ("p50_seconds", "p95_seconds", "queries_per_second"):
        values = []
        for item in successful:
            value = (item.query or {}).get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.append(float(value))
        latency_means[key] = _mean(values)

    build_values = [
        float(item.build["elapsed_seconds"])
        for item in successful
        if item.build and isinstance(item.build.get("elapsed_seconds"), (int, float))
    ]
    storage_bytes = tuple(
        int(item.storage["bytes"])
        for item in successful
        if item.storage and isinstance(item.storage.get("bytes"), int)
    )
    verified = sum(
        1
        for item in successful
        if (item.persistence or {}).get("status") == "verified"
    )
    return AggregatedResult(
        schema_version=SCHEMA_VERSION,
        group_id=group_id,
        backend=first.backend,
        constructed_via=first.constructed_via,
        backend_fingerprint=first.backend_fingerprint,
        dataset_fingerprint=dataset_fingerprint,
        vector_fingerprint=vector_fingerprint,
        dependency_fingerprint=first.dependency_fingerprint,
        environment_fingerprint=first.environment_fingerprint,
        config=dict(config),
        total_runs=len(results),
        successful_runs=len(successful),
        failed_runs=failures,
        run_ids=tuple(item.run_id for item in results),
        metric_means=metric_means,
        latency_means=latency_means,
        build_seconds_mean=_mean(build_values),
        storage_bytes=storage_bytes,
        persistence_verified_runs=verified,
        limitations=(
            "Same-environment repeatability only; cross-environment comparisons "
            "require identical package versions, hardware, and thread settings.",
            "Failed runs are excluded from all means and listed explicitly.",
            "No backend winner or production selection is computed.",
        ),
    )


def save_summary(summary: AggregatedResult, root: Path) -> Path:
    """Persist one per-backend aggregate under ``root/summaries/``."""
    if not isinstance(root, Path):
        raise TypeError("root must be a Path")
    directory = root / "summaries"
    directory.mkdir(parents=True, exist_ok=True)
    name = summary.backend.replace("/", "_")
    return _atomic_write(summary.as_dict(), directory / f"{name}.json")
