"""Offline tests for Phase 3B timing and process-memory measurement.

Clocks, sleeps, memory providers, and the Windows API are faked. No model,
tokenizer, GPU, or long-running measurement process is used.
"""

from __future__ import annotations

import ctypes
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.embedding_evaluation import measurement  # noqa: E402
from experiments.embedding_evaluation.measurement import (  # noqa: E402
    DEFAULT_SAMPLING_INTERVAL_MS,
    MeasurementResult,
    MeasurementUnsupportedError,
    MemoryCheckpoints,
    MemorySnapshot,
    RssSampler,
    TimingConfig,
    UnsupportedMemoryProvider,
    WindowsMemoryProvider,
    build_checkpoints,
    default_memory_provider,
    interpret_memory,
    measure_inference,
    timed_call,
)


class _FakeClock:
    def __init__(self, values: list[float]) -> None:
        self.values = values
        self.index = 0

    def __call__(self) -> float:
        if self.index >= len(self.values):
            raise AssertionError("fake clock exhausted")
        value = self.values[self.index]
        self.index += 1
        return value


class _FakeProvider:
    def __init__(self, readings: list[int], status: str = "ok") -> None:
        self.readings = readings
        self.status = status
        self.calls = 0
        self.stop_callback: Any = None

    def read(self) -> MemorySnapshot:
        value = self.readings[min(self.calls, len(self.readings) - 1)]
        self.calls += 1
        if self.stop_callback is not None:
            self.stop_callback()
        if self.status != "ok":
            return MemorySnapshot(None, None, self.status, detail="fake unsupported")
        return MemorySnapshot(value, value + 100, "ok")


class _FakeWindowsApi:
    def __init__(
        self,
        *,
        ok: bool = True,
        current: int = 1000,
        peak: int = 2000,
        raises: bool = False,
    ) -> None:
        self.ok = ok
        self.current = current
        self.peak = peak
        self.raises = raises
        self.calls = 0

    def GetCurrentProcess(self) -> int:
        return 42

    def GetProcessMemoryInfo(self, handle: Any, pointer: Any, size: Any) -> bool:
        self.calls += 1
        if self.raises:
            raise OSError("fake API failure")
        counters = ctypes.cast(pointer, ctypes.POINTER(measurement._ProcessMemoryCounters)).contents
        counters.WorkingSetSize = self.current
        counters.PeakWorkingSetSize = self.peak
        return self.ok


def _snapshot(current: int, high: int) -> MemorySnapshot:
    return MemorySnapshot(current, high, "ok")


def _checkpoints(h_full: int = 3000) -> MemoryCheckpoints:
    return build_checkpoints(
        preload=_snapshot(1000, 1000),
        preinf=_snapshot(2000, 2500),
        full=_snapshot(1800, h_full),
    )


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def test_timed_call_measures_load_time_separately_and_returns_value() -> None:
    loaded = object()
    observation, value = timed_call(
        _FakeClock([0.0, 1.5]).__call__,
        "model_load",
        lambda: loaded,
    )
    assert value is loaded
    assert observation.operation == "model_load"
    assert observation.elapsed_seconds == pytest.approx(1.5)
    assert observation.call_count == 1


def test_warmup_is_excluded_and_latency_is_measured() -> None:
    calls: list[str] = []
    stats = measure_inference(
        _FakeClock([0.0, 0.1, 10.0, 10.2, 20.0, 20.3]).__call__,
        TimingConfig(warmup_calls=2, repetitions=3),
        lambda: calls.append("call"),
    )
    assert len(calls) == 5
    assert stats.config.warmup_calls == 2
    assert stats.measured_calls == 3
    assert stats.per_call_seconds == pytest.approx([0.1, 0.2, 0.3])
    assert stats.elapsed_seconds == pytest.approx(0.6)


def test_p50_p95_and_throughput_are_manually_correct() -> None:
    stats = measure_inference(
        _FakeClock([0.0, 0.1, 10.0, 10.2, 20.0, 20.3]).__call__,
        TimingConfig(repetitions=3),
        lambda: None,
    )
    assert stats.p50_seconds == pytest.approx(0.2)
    assert stats.p95_seconds == pytest.approx(0.29)
    assert stats.throughput_calls_per_second == pytest.approx(3 / 0.6)


def test_single_repetition_has_equal_percentiles() -> None:
    stats = measure_inference(
        _FakeClock([0.0, 0.25]).__call__,
        TimingConfig(repetitions=1),
        lambda: None,
    )
    assert stats.p50_seconds == pytest.approx(0.25)
    assert stats.p95_seconds == pytest.approx(0.25)
    assert stats.throughput_calls_per_second == pytest.approx(4.0)


@pytest.mark.parametrize(
    "warmup,repetitions",
    [(-1, 1), (True, 1), (1.5, 1), ("1", 1), (1, 0), (1, -1), (1, True)],
)
def test_invalid_timing_configurations_are_rejected(warmup: Any, repetitions: Any) -> None:
    with pytest.raises(ValueError):
        TimingConfig(warmup_calls=warmup, repetitions=repetitions)


def test_invalid_clock_and_decreasing_time_are_rejected() -> None:
    with pytest.raises(TypeError, match="clock must be callable"):
        measure_inference("not a clock", TimingConfig(), lambda: None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="decreasing"):
        measure_inference(_FakeClock([1.0, 0.5]).__call__, TimingConfig(), lambda: None)


def test_timing_rejects_invalid_callable_and_operation() -> None:
    with pytest.raises(TypeError, match="fn must be callable"):
        timed_call(_FakeClock([0.0, 1.0]).__call__, "load", "not callable")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="operation"):
        timed_call(_FakeClock([0.0, 1.0]).__call__, "", lambda: None)


# ---------------------------------------------------------------------------
# Memory checkpoints and interpretation
# ---------------------------------------------------------------------------


def test_memory_snapshot_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="status"):
        MemorySnapshot(1, 1, "unknown")
    with pytest.raises(ValueError, match="current_rss_bytes"):
        MemorySnapshot(-1, 1, "ok")
    with pytest.raises(ValueError, match="ok snapshot"):
        MemorySnapshot(None, 1, "ok")


def test_checkpoints_are_monotonic_and_json_friendly() -> None:
    checkpoints = _checkpoints()
    assert checkpoints.h_full >= checkpoints.h_preinf
    assert checkpoints.as_dict()["H_full"] == 3000
    with pytest.raises(ValueError, match="monotonic"):
        _checkpoints(h_full=2000)


def test_preload_high_water_may_be_omitted() -> None:
    checkpoints = build_checkpoints(
        preload=MemorySnapshot(1000, None, "ok"),
        preinf=_snapshot(2000, 2500),
        full=_snapshot(1800, 3000),
    )
    assert checkpoints.h_preload is None
    assert checkpoints.as_dict()["H_preload"] is None


def test_higher_high_water_reports_observed_absolute_value() -> None:
    result = interpret_memory(_checkpoints(), sampled_rss_bytes=2800, sampling_interval_ms=25.0)
    assert result.outcome == "observed_absolute_high_water_after_inference"
    assert result.observed_absolute_high_water_bytes == 3000
    assert result.inference_rss_upper_bound_bytes is None
    assert result.lifetime_high_water_minus_baseline_bytes == 1000
    assert result.sampled_rss_bytes == 2800
    assert result.sampling_interval_ms == 25.0


def test_equal_high_water_reports_bound_and_sample_separately() -> None:
    result = interpret_memory(
        _checkpoints(h_full=2500), sampled_rss_bytes=2400, sampling_interval_ms=25.0
    )
    assert result.outcome == "high_water_bound"
    assert result.observed_absolute_high_water_bytes is None
    assert result.inference_rss_upper_bound_bytes == 2500
    assert result.sampled_rss_bytes == 2400
    payload = result.as_dict()
    assert payload["inference_rss_upper_bound_bytes"] + 0 == 2500
    assert payload["P_sample_bytes"] == 2400
    assert "not an exact" in payload["note"]


def test_sampled_rss_is_not_added_to_the_bound() -> None:
    result = interpret_memory(_checkpoints(h_full=2500), sampled_rss_bytes=2400)
    payload = result.as_dict()
    assert payload["inference_rss_upper_bound_bytes"] == 2500
    assert payload["P_sample_bytes"] == 2400
    assert set(payload) >= {"P_sample_is_estimate", "limitations"}


def test_interpretation_rejects_invalid_inputs() -> None:
    with pytest.raises(TypeError, match="checkpoints"):
        interpret_memory("not checkpoints")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sampled_rss_bytes"):
        interpret_memory(_checkpoints(), sampled_rss_bytes=-1)
    with pytest.raises(ValueError, match="sampling_interval_ms"):
        interpret_memory(_checkpoints(), sampling_interval_ms=0)


def test_build_checkpoints_rejects_unsupported_and_mixed_units() -> None:
    unsupported = MemorySnapshot(None, None, "unsupported", detail="no API")
    with pytest.raises(MeasurementUnsupportedError):
        build_checkpoints(preload=unsupported, preinf=_snapshot(1, 1), full=_snapshot(1, 1))
    with pytest.raises(ValueError, match="units"):
        build_checkpoints(
            preload=MemorySnapshot(1, 1, "ok", units="KiB"),
            preinf=_snapshot(1, 1),
            full=_snapshot(1, 1),
        )


# ---------------------------------------------------------------------------
# Windows API and unsupported platforms
# ---------------------------------------------------------------------------


def test_windows_api_success_reads_current_and_peak_working_set() -> None:
    provider = WindowsMemoryProvider(api=_FakeWindowsApi(current=1234, peak=5678))
    snapshot = provider.read()
    assert snapshot.status == "ok"
    assert snapshot.current_rss_bytes == 1234
    assert snapshot.high_water_bytes == 5678
    assert snapshot.units == "bytes"


def test_windows_api_failure_is_explicit_not_zero() -> None:
    for api in (_FakeWindowsApi(ok=False), _FakeWindowsApi(raises=True)):
        snapshot = WindowsMemoryProvider(api=api).read()
        assert snapshot.status == "error"
        assert snapshot.current_rss_bytes is None
        assert snapshot.high_water_bytes is None
        assert snapshot.detail


@pytest.mark.skipif(sys.platform != "win32", reason="requires the real Windows API")
def test_real_windows_provider_reads_process_memory() -> None:
    provider = WindowsMemoryProvider()
    assert getattr(provider._api, "_name", None) == "psapi"

    function = provider._api.GetProcessMemoryInfo
    assert function.argtypes == [
        ctypes.c_void_p,
        ctypes.POINTER(measurement._ProcessMemoryCounters),
        ctypes.c_ulong,
    ]
    assert function.restype in (ctypes.c_int, ctypes.c_long)

    snapshot = provider.read()
    assert snapshot.status == "ok"
    assert snapshot.units == "bytes"
    assert isinstance(snapshot.current_rss_bytes, int)
    assert snapshot.current_rss_bytes > 0
    assert snapshot.high_water_bytes >= snapshot.current_rss_bytes


def test_windows_provider_rejects_missing_api_export() -> None:
    class NoExport:
        def GetCurrentProcess(self) -> int:
            return 1

    with pytest.raises(MeasurementUnsupportedError, match="GetProcessMemoryInfo is unavailable"):
        WindowsMemoryProvider(api=NoExport())


def test_windows_api_failure_reports_last_error() -> None:
    snapshot = WindowsMemoryProvider(api=_FakeWindowsApi(ok=False)).read()
    assert snapshot.status == "error"
    assert snapshot.detail is not None
    assert "LastError=" in snapshot.detail


def test_windows_provider_requires_windows_without_injected_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(measurement.sys, "platform", "linux")
    with pytest.raises(MeasurementUnsupportedError):
        WindowsMemoryProvider()


def test_unsupported_platform_provider_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(measurement.sys, "platform", "darwin")
    provider = default_memory_provider()
    assert isinstance(provider, UnsupportedMemoryProvider)
    snapshot = provider.read()
    assert snapshot.status == "unsupported"
    assert snapshot.current_rss_bytes is None


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------


def test_sampler_records_max_and_actual_interval_then_cleans_up() -> None:
    provider = _FakeProvider([100, 200, 150])
    sampler = RssSampler(
        provider,
        interval_ms=25.0,
        clock=_FakeClock([0.0, 0.025, 0.05]).__call__,
        sleep=lambda _: None,
    )
    done = threading.Event()

    def stop_after_three() -> None:
        if provider.calls >= 3:
            sampler.stop()
            done.set()

    provider.stop_callback = stop_after_three

    with sampler:
        assert done.wait(timeout=5.0)

    stats = sampler.stats()
    assert stats.sample_count == 3
    assert stats.max_rss_bytes == 200
    assert stats.observed_interval_ms == pytest.approx(25.0)
    assert stats.configured_interval_ms == pytest.approx(25.0)
    assert stats.status == "ok"
    assert "missed" in " ".join(stats.limitations)
    sampler.stop()  # idempotent cleanup


def test_sampler_default_interval_is_25_ms() -> None:
    assert DEFAULT_SAMPLING_INTERVAL_MS == 25.0
    sampler = RssSampler(_FakeProvider([1]), sleep=lambda _: None)
    assert sampler.configured_interval_ms == pytest.approx(25.0)


def test_sampler_reports_unsupported_and_error_states() -> None:
    unsupported = RssSampler(
        _FakeProvider([1], status="unsupported"), sleep=lambda _: None
    )
    with unsupported:
        pass
    stats = unsupported.stats()
    assert stats.status == "unsupported"
    assert stats.max_rss_bytes is None
    assert stats.sample_count == 0

    class RaisingProvider:
        def read(self) -> MemorySnapshot:
            raise OSError("boom")

    error_sampler = RssSampler(RaisingProvider(), sleep=lambda _: None)
    with error_sampler:
        pass
    assert error_sampler.stats().status == "error"


def test_sampler_rejects_invalid_configuration_and_double_start() -> None:
    with pytest.raises(ValueError):
        RssSampler(_FakeProvider([1]), interval_ms=0)
    with pytest.raises(ValueError):
        RssSampler(_FakeProvider([1]), interval_ms=float("nan"))
    with pytest.raises(TypeError, match="provider"):
        RssSampler("not a provider")  # type: ignore[arg-type]

    provider = _FakeProvider([1, 1])
    sampler = RssSampler(provider, interval_ms=5.0, sleep=lambda _: None)
    sampler.start()
    with pytest.raises(RuntimeError, match="already running"):
        sampler.start()
    sampler.stop()


# ---------------------------------------------------------------------------
# Combined result
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "win32", reason="requires the real Windows provider")
def test_real_rss_sampler_observes_configured_interval() -> None:
    sampler = RssSampler(default_memory_provider(), interval_ms=25.0)
    sampler.start()
    try:
        time.sleep(0.2)
    finally:
        sampler.stop()

    stats = sampler.stats()
    assert stats.status == "ok"
    assert stats.sample_count >= 2
    assert isinstance(stats.max_rss_bytes, int)
    assert stats.max_rss_bytes > 0
    assert stats.observed_interval_ms is not None
    # Tolerant lower/upper bounds: detect a no-op spin (~0.003 ms) or a
    # stalled sampler without depending on exact OS scheduling.
    assert 5.0 <= stats.observed_interval_ms <= 150.0


def test_measurement_result_is_immutable_and_json_friendly() -> None:
    timing = measure_inference(
        _FakeClock([0.0, 0.1]).__call__, TimingConfig(), lambda: None
    )
    load, _ = timed_call(_FakeClock([0.0, 0.5]).__call__, "model_load", lambda: None)
    result = MeasurementResult(
        timing=timing,
        load_observation=load,
        memory=_checkpoints(),
        interpretation=interpret_memory(_checkpoints(), sampled_rss_bytes=100),
        sampling=None,
        platform=sys.platform,
        limitations=("process-level figures only",),
    )
    payload = json.loads(json.dumps(result.as_dict()))
    assert payload["timing"]["measured_calls"] == 1
    assert payload["load_observation"]["operation"] == "model_load"
    assert payload["interpretation"]["P_sample_bytes"] == 100
    with pytest.raises(Exception):
        result.platform = "changed"  # type: ignore[misc]
