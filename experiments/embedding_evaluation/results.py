"""Result structures, persistence, and aggregation for Phase 3B benchmarks.

Only machine-readable artifacts are produced; no model selection or winner
is decided here. Generated files belong under the ignored ``runtime/`` tree.
"""

from __future__ import annotations

import json
import os
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from .metrics import METRIC_KEYS

SCHEMA_VERSION = 1
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
_STATUSES = frozenset({STATUS_COMPLETED, STATUS_FAILED})

__all__ = [
    "SCHEMA_VERSION",
    "STATUS_COMPLETED",
    "STATUS_FAILED",
    "AggregatedResult",
    "BenchmarkRunResult",
    "EnvironmentInfo",
    "aggregate_runs",
    "canonical_json",
    "capture_environment",
    "load_run_result",
    "make_failed_run_result",
    "run_result_from_dict",
    "save_run_result",
    "save_summary",
]


@dataclass(frozen=True)
class EnvironmentInfo:
    """Runtime facts recorded verbatim; no guessed versions."""

    python_version: str
    implementation: str
    platform: str
    processor: str
    cpu_count: int | None
    package_versions: dict[str, str]
    thread_settings: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "python_version": self.python_version,
            "implementation": self.implementation,
            "platform": self.platform,
            "processor": self.processor,
            "cpu_count": self.cpu_count,
            "package_versions": dict(self.package_versions),
            "thread_settings": dict(self.thread_settings),
        }


@dataclass(frozen=True)
class BenchmarkRunResult:
    """One complete model run in one fresh OS process."""

    schema_version: int
    group_id: str
    run_id: str
    repetition: int
    model_id: str
    revision: str
    dataset_id: str
    dataset_version: int
    dataset_fingerprint: str
    config: dict[str, Any]
    environment: EnvironmentInfo
    status: str
    load_observation: dict[str, Any] | None
    timing: dict[str, Any] | None
    memory: dict[str, Any] | None
    interpretation: dict[str, Any] | None
    sampling: dict[str, Any] | None
    tokenization_audit: dict[str, Any] | None
    metrics: dict[str, Any] | None
    retrieval_metadata: dict[str, Any] | None
    failure: dict[str, Any] | None
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {self.schema_version}")
        for name, value in (("group_id", self.group_id), ("run_id", self.run_id)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(self.repetition, bool) or not isinstance(self.repetition, int) or self.repetition < 1:
            raise ValueError("repetition must be a positive integer")
        for name, value in (("model_id", self.model_id), ("revision", self.revision)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.status not in _STATUSES:
            raise ValueError(f"unsupported status: {self.status}")
        if self.status == STATUS_FAILED and self.failure is None:
            raise ValueError("a failed run must retain failure information")

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "group_id": self.group_id,
            "run_id": self.run_id,
            "repetition": self.repetition,
            "model_id": self.model_id,
            "revision": self.revision,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "dataset_fingerprint": self.dataset_fingerprint,
            "config": dict(self.config),
            "environment": self.environment.as_dict(),
            "status": self.status,
            "load_observation": self.load_observation,
            "timing": self.timing,
            "memory": self.memory,
            "interpretation": self.interpretation,
            "sampling": self.sampling,
            "tokenization_audit": self.tokenization_audit,
            "metrics": self.metrics,
            "retrieval_metadata": self.retrieval_metadata,
            "failure": self.failure,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class AggregatedResult:
    """Aggregate over successful repetitions; failures remain listed."""

    schema_version: int
    group_id: str
    model_id: str
    revision: str
    dataset_fingerprint: str
    config: dict[str, Any]
    total_runs: int
    successful_runs: int
    failed_runs: tuple[dict[str, Any], ...]
    run_ids: tuple[str, ...]
    metric_means: dict[str, float | None]
    metric_denominators: dict[str, int]
    latency_means: dict[str, float | None]
    memory_summary: dict[str, Any]
    limitations: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "group_id": self.group_id,
            "model_id": self.model_id,
            "revision": self.revision,
            "dataset_fingerprint": self.dataset_fingerprint,
            "config": dict(self.config),
            "total_runs": self.total_runs,
            "successful_runs": self.successful_runs,
            "failed_runs": [dict(item) for item in self.failed_runs],
            "run_ids": list(self.run_ids),
            "metric_means": dict(self.metric_means),
            "metric_denominators": dict(self.metric_denominators),
            "latency_means": dict(self.latency_means),
            "memory_summary": dict(self.memory_summary),
            "limitations": list(self.limitations),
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


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def capture_environment(*, threads: int) -> EnvironmentInfo:
    """Record actual runtime versions and thread settings without guessing."""
    tracked = ("numpy", "sentence-transformers", "transformers", "torch")
    versions: dict[str, str] = {}
    for name in tracked:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "unavailable"
    blas_names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    return EnvironmentInfo(
        python_version=platform.python_version(),
        implementation=platform.python_implementation(),
        platform=platform.platform(),
        processor=platform.processor() or "unavailable",
        cpu_count=os.cpu_count(),
        package_versions=versions,
        thread_settings={
            "configured_threads": threads,
            **{name: os.environ.get(name) for name in blas_names},
        },
    )


def run_result_from_dict(payload: Mapping[str, Any]) -> BenchmarkRunResult:
    """Rebuild a run result from persisted or child-process JSON."""
    data = dict(payload)
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {data.get('schema_version')}")
    env = data.get("environment")
    if not isinstance(env, Mapping):
        raise ValueError("run result has no valid environment")
    return BenchmarkRunResult(
        schema_version=SCHEMA_VERSION,
        group_id=str(data["group_id"]),
        run_id=str(data["run_id"]),
        repetition=int(data["repetition"]),
        model_id=str(data["model_id"]),
        revision=str(data["revision"]),
        dataset_id=str(data["dataset_id"]),
        dataset_version=int(data["dataset_version"]),
        dataset_fingerprint=str(data["dataset_fingerprint"]),
        config=dict(data["config"]),
        environment=EnvironmentInfo(
            python_version=str(env["python_version"]),
            implementation=str(env["implementation"]),
            platform=str(env["platform"]),
            processor=str(env["processor"]),
            cpu_count=env.get("cpu_count"),
            package_versions=dict(env["package_versions"]),
            thread_settings=dict(env["thread_settings"]),
        ),
        status=str(data["status"]),
        load_observation=data.get("load_observation"),
        timing=data.get("timing"),
        memory=data.get("memory"),
        interpretation=data.get("interpretation"),
        sampling=data.get("sampling"),
        tokenization_audit=data.get("tokenization_audit"),
        metrics=data.get("metrics"),
        retrieval_metadata=data.get("retrieval_metadata"),
        failure=data.get("failure"),
        limitations=tuple(data.get("limitations", ())),
    )


def make_failed_run_result(
    *,
    group_id: str,
    run_id: str,
    repetition: int,
    candidate: Any,
    config: Mapping[str, Any],
    dataset_fingerprint: str,
    reason: str,
    detail: str = "",
    environment: EnvironmentInfo | None = None,
) -> BenchmarkRunResult:
    """Create an explicit failed-run record; failures are never dropped."""
    env = environment or EnvironmentInfo(
        python_version="unavailable",
        implementation="unavailable",
        platform="unavailable",
        processor="unavailable",
        cpu_count=None,
        package_versions={},
        thread_settings={},
    )
    return BenchmarkRunResult(
        schema_version=SCHEMA_VERSION,
        group_id=group_id,
        run_id=run_id,
        repetition=repetition,
        model_id=candidate.model_id,
        revision=getattr(candidate, "revision", "") or "unresolved",
        dataset_id="unknown",
        dataset_version=0,
        dataset_fingerprint=dataset_fingerprint,
        config=dict(config),
        environment=env,
        status=STATUS_FAILED,
        load_observation=None,
        timing=None,
        memory=None,
        interpretation=None,
        sampling=None,
        tokenization_audit=None,
        metrics=None,
        retrieval_metadata=None,
        failure={"reason": reason[:1000], "detail": detail[:2000]},
        limitations=("Failed runs contribute to no aggregate metric or timing value.",),
    )


def save_run_result(result: BenchmarkRunResult, root: Path) -> Path:
    """Atomically persist one run result under ``root/runs/``."""
    if not isinstance(root, Path):
        raise TypeError("root must be a Path")
    directory = root / "runs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{result.run_id}.json"
    temporary = directory / f"{result.run_id}.json.tmp"
    temporary.write_text(canonical_json(result.as_dict()), encoding="utf-8")
    temporary.replace(path)
    return path


def load_run_result(path: Path) -> BenchmarkRunResult:
    """Load and validate a persisted run result."""
    if not isinstance(path, Path):
        raise TypeError("path must be a Path")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("run result must be a JSON object")
    return run_result_from_dict(payload)


def aggregate_runs(
    results: Sequence[BenchmarkRunResult],
    *,
    group_id: str,
    dataset_fingerprint: str,
    config: Mapping[str, Any],
) -> AggregatedResult:
    """Aggregate successful runs only, retaining failure details separately."""
    if not results:
        raise ValueError("no run results to aggregate")
    first = results[0]
    for result in results:
        if (result.model_id, result.revision) != (first.model_id, first.revision):
            raise ValueError("cannot aggregate results from different models or revisions")
        if result.dataset_fingerprint != dataset_fingerprint:
            raise ValueError("dataset fingerprint differs across aggregated runs")

    successful = [item for item in results if item.status == STATUS_COMPLETED]
    failures = tuple(
        {"run_id": item.run_id, "repetition": item.repetition, **dict(item.failure or {})}
        for item in results
        if item.status == STATUS_FAILED
    )

    metric_means: dict[str, float | None] = {}
    metric_denominators: dict[str, int] = {}
    for key in METRIC_KEYS:
        values: list[float] = []
        denominators = 0
        for item in successful:
            macro = (item.metrics or {}).get("macro") or {}
            value = (macro.get("means") or {}).get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.append(float(value))
                count = (macro.get("eligible_queries") or {}).get(key, 0)
                if isinstance(count, int) and not isinstance(count, bool):
                    denominators += count
        metric_means[key] = _mean(values)
        metric_denominators[key] = denominators

    latency_means: dict[str, float | None] = {}
    for key in ("p50_seconds", "p95_seconds", "throughput_calls_per_second"):
        values = [
            float(item.timing[key])
            for item in successful
            if item.timing and isinstance(item.timing.get(key), (int, float))
        ]
        latency_means[key] = _mean(values)

    observed = [
        (item.interpretation or {}).get("observed_absolute_high_water_bytes")
        for item in successful
    ]
    bounds = [
        (item.interpretation or {}).get("inference_rss_upper_bound_bytes")
        for item in successful
    ]
    samples = [
        (item.sampling or {}).get("max_rss_bytes") for item in successful
    ]
    memory_summary = {
        "observed_absolute_high_water_bytes": [
            value for value in observed if isinstance(value, int)
        ],
        "inference_rss_upper_bound_bytes": [value for value in bounds if isinstance(value, int)],
        "P_sample_bytes": [value for value in samples if isinstance(value, int)],
        "note": "High-water and P_sample are process-level estimates; they are never added together.",
    }

    limitations = (
        "Same-environment repeatability only; cross-environment comparability "
        "requires identical versions, hardware, and settings.",
        "Failed runs are excluded from all averages and listed explicitly.",
        "No model winner is selected; measured results only.",
    )
    return AggregatedResult(
        schema_version=SCHEMA_VERSION,
        group_id=group_id,
        model_id=first.model_id,
        revision=first.revision,
        dataset_fingerprint=dataset_fingerprint,
        config=dict(config),
        total_runs=len(results),
        successful_runs=len(successful),
        failed_runs=failures,
        run_ids=tuple(item.run_id for item in results),
        metric_means=metric_means,
        metric_denominators=metric_denominators,
        latency_means=latency_means,
        memory_summary=memory_summary,
        limitations=limitations,
    )


def save_summary(summary: AggregatedResult, root: Path) -> Path:
    """Persist one aggregate summary under a model-specific directory."""
    if not isinstance(root, Path):
        raise TypeError("root must be a Path")
    directory = root / "summaries"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{summary.group_id}-{summary.model_id.replace('/', '_')}.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(canonical_json(summary.as_dict()), encoding="utf-8")
    temporary.replace(path)
    return path
