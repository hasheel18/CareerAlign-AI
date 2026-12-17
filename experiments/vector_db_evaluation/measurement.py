"""Phase 4 timing, memory, and storage measurement utilities.

This module is a thin Phase 4 facade over the Phase 3B measurement primitives.
It reuses the validated timing, high-water memory, and RSS sampling logic
instead of redefining it, and adds only the storage-footprint, cleanup, and
query-throughput helpers that vector backends require.

No backend is built, queried, or persisted here. Native process memory values
are read through the injected platform provider and are never fabricated.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiments.embedding_evaluation.measurement import (
    DEFAULT_SAMPLING_INTERVAL_MS,
    LatencyStats,
    MeasurementUnsupportedError,
    MemoryProvider,
    MemorySnapshot,
    RssSampler,
    SamplingStats,
    TimedObservation,
    TimingConfig,
    WindowsMemoryProvider,
    build_checkpoints,
    default_memory_provider,
    interpret_memory,
    measure_inference,
    timed_call,
)

__all__ = [
    "DEFAULT_SAMPLING_INTERVAL_MS",
    "BackendMemory",
    "DirectoryFootprint",
    "LatencyStats",
    "MeasurementUnsupportedError",
    "MemoryProvider",
    "MemorySnapshot",
    "RssSampler",
    "SamplingStats",
    "TimedObservation",
    "TimingConfig",
    "WindowsMemoryProvider",
    "build_backend_memory",
    "cleanup_path",
    "default_memory_provider",
    "directory_footprint",
    "interpret_memory",
    "measure_inference",
    "queries_per_second",
    "timed_call",
]

_MEMORY_LIMITATIONS = (
    "High-water memory is monotonic and process-level; it cannot be reset "
    "between the build and query phases within one process.",
    "High-water minus a phase-baseline RSS is a lifetime difference, not an "
    "exact build- or query-attributable incremental peak.",
    "Current RSS and high-water figures include interpreter, native backend "
    "libraries, and all frozen vector matrices, not only the index.",
    "Persistence, close, and reopen measurements occur after the final "
    "high-water snapshot and are not attributed in the memory figures.",
)


@dataclass(frozen=True)
class DirectoryFootprint:
    """Logical on-disk footprint of one backend storage directory."""

    path: str
    bytes: int
    file_count: int
    directory_count: int
    units: str = "bytes"

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise ValueError("path must be a non-empty string")
        for name in ("bytes", "file_count", "directory_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.units != "bytes":
            raise ValueError("units must be 'bytes'")

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "path": self.path,
            "bytes": self.bytes,
            "file_count": self.file_count,
            "directory_count": self.directory_count,
            "units": self.units,
        }


def directory_footprint(path: Path) -> DirectoryFootprint:
    """Sum logical file sizes under ``path``; no allocated-block guessing."""
    if not isinstance(path, Path):
        raise TypeError("path must be a Path")
    if not path.exists():
        raise ValueError(f"storage path does not exist: {path}")
    total = 0
    file_count = 0
    directory_count = 0
    try:
        entries = tuple(path.rglob("*"))
    except OSError as exc:
        raise ValueError(f"cannot list storage path: {path}") from exc
    for entry in entries:
        try:
            if entry.is_file():
                total += entry.stat().st_size
                file_count += 1
            elif entry.is_dir():
                directory_count += 1
        except OSError as exc:
            raise ValueError(f"cannot stat storage entry: {entry}") from exc
    return DirectoryFootprint(
        path=str(path),
        bytes=total,
        file_count=file_count,
        directory_count=directory_count,
    )


def cleanup_path(path: Path) -> str:
    """Remove a temporary storage path and report an explicit status."""
    if not isinstance(path, Path):
        raise TypeError("path must be a Path")
    if not path.exists():
        return "missing"
    try:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    except OSError:
        return "failed"
    return "removed"


def queries_per_second(latency: LatencyStats, query_count: int) -> float:
    """Convert sweep throughput to measured queries per second."""
    if not isinstance(latency, LatencyStats):
        raise TypeError("latency must be a LatencyStats")
    if isinstance(query_count, bool) or not isinstance(query_count, int) or query_count < 1:
        raise ValueError("query_count must be a positive integer")
    return float(latency.throughput_calls_per_second * query_count)


@dataclass(frozen=True)
class BackendMemory:
    """Phase 4 memory checkpoints and interpretation in bytes."""

    checkpoints: dict[str, Any]
    interpretation: dict[str, Any]
    sampling: dict[str, Any]
    limitations: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "checkpoints": dict(self.checkpoints),
            "interpretation": dict(self.interpretation),
            "sampling": dict(self.sampling),
            "limitations": list(self.limitations),
        }


def build_backend_memory(
    *,
    prebuild: MemorySnapshot,
    prequery: MemorySnapshot,
    full: MemorySnapshot,
    sampled_rss_bytes: int | None = None,
    sampling_interval_ms: float | None = None,
    sampling: SamplingStats | None = None,
) -> BackendMemory:
    """Apply the Phase 3A interpretation rules to Phase 4 phase boundaries."""
    checkpoints = build_checkpoints(preload=prebuild, preinf=prequery, full=full)
    interpretation = interpret_memory(
        checkpoints,
        sampled_rss_bytes=sampled_rss_bytes,
        sampling_interval_ms=sampling_interval_ms,
    ).as_dict()
    raw = checkpoints.as_dict()
    renamed = {
        "b_prebuild": raw["B_preload"],
        "h_prebuild": raw["H_preload"],
        "b_prequery": raw["B_preinf"],
        "h_prequery": raw["H_preinf"],
        "h_full": raw["H_full"],
        "units": raw["units"],
    }
    sample_limitations: tuple[str, ...] = ()
    if sampling is not None:
        if not isinstance(sampling, SamplingStats):
            raise TypeError("sampling must be a SamplingStats or None")
        sample_limitations = tuple(sampling.limitations)
    limitations = _MEMORY_LIMITATIONS + sample_limitations
    interpretation["limitations"] = list(limitations)
    return BackendMemory(
        checkpoints=renamed,
        interpretation=interpretation,
        sampling=sampling.as_dict() if sampling is not None else {},
        limitations=limitations,
    )
