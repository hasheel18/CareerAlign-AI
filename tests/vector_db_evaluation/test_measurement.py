"""Offline tests for Phase 4 timing, memory, and storage helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.embedding_evaluation.measurement import (
    LatencyStats,
    MemorySnapshot,
    TimingConfig,
)
from experiments.vector_db_evaluation.measurement import (
    MeasurementUnsupportedError,
    build_backend_memory,
    cleanup_path,
    directory_footprint,
    measure_inference,
    queries_per_second,
)


def test_directory_footprint_counts_all_files_and_directories(tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"x" * 100)
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "b.bin").write_bytes(b"y" * 50)

    footprint = directory_footprint(tmp_path)

    assert footprint.bytes == 150
    assert footprint.file_count == 2
    assert footprint.directory_count == 1
    assert footprint.units == "bytes"
    assert footprint.as_dict()["bytes"] == 150


def test_directory_footprint_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        directory_footprint(tmp_path / "missing")


def test_cleanup_path_reports_removed_missing_and_failed(tmp_path: Path) -> None:
    directory = tmp_path / "target"
    directory.mkdir()
    (directory / "file.bin").write_bytes(b"z")

    assert cleanup_path(directory) == "removed"
    assert not directory.exists()
    assert cleanup_path(directory) == "missing"


def test_queries_per_second_scales_sweep_throughput() -> None:
    clock_values = iter(range(0, 40, 2))

    def clock() -> float:
        return float(next(clock_values))

    stats = measure_inference(
        clock,
        TimingConfig(warmup_calls=2, repetitions=3),
        lambda: None,
        operation="query_sweep",
    )
    assert isinstance(stats, LatencyStats)
    assert stats.measured_calls == 3
    assert stats.p50_seconds == pytest.approx(2.0)
    assert stats.p95_seconds == pytest.approx(2.0)
    assert stats.throughput_calls_per_second == pytest.approx(0.5)
    assert queries_per_second(stats, 4) == pytest.approx(2.0)


def test_build_backend_memory_remaps_phase_boundaries() -> None:
    prebuild = MemorySnapshot(1000, 1000, "ok")
    prequery = MemorySnapshot(2000, 3000, "ok")
    full = MemorySnapshot(2500, 4000, "ok")

    memory = build_backend_memory(
        prebuild=prebuild,
        prequery=prequery,
        full=full,
        sampled_rss_bytes=2400,
        sampling_interval_ms=25.0,
    )

    checkpoints = memory.checkpoints
    assert checkpoints["b_prebuild"] == 1000
    assert checkpoints["h_prebuild"] == 1000
    assert checkpoints["b_prequery"] == 2000
    assert checkpoints["h_prequery"] == 3000
    assert checkpoints["h_full"] == 4000
    assert memory.interpretation["observed_absolute_high_water_bytes"] == 4000
    assert memory.interpretation["P_sample_bytes"] == 2400
    assert any("process-level" in item for item in memory.limitations)


def test_build_backend_memory_rejects_unsupported_snapshot() -> None:
    unsupported = MemorySnapshot(None, None, "unsupported", detail="no API")
    ok = MemorySnapshot(1000, 1000, "ok")

    with pytest.raises(MeasurementUnsupportedError):
        build_backend_memory(prebuild=unsupported, prequery=ok, full=ok)


def test_persistence_timing_uses_injected_clock() -> None:
    from experiments.vector_db_evaluation.measurement import timed_call

    clock_values = iter([0.0, 0.25, 10.0, 11.0])

    def clock() -> float:
        return float(next(clock_values))

    observation, value = timed_call(clock, "persistence_save", lambda: "saved")
    assert observation.elapsed_seconds == pytest.approx(0.25)
    assert observation.call_count == 1
    assert value == "saved"
