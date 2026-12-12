"""Timing and process-memory measurement utilities for Phase 3B.

This module implements the Phase 3A memory design contract. High-water marks
are monotonic and process-level; sampled RSS is a separate estimate. It never
claims that a high-water-minus-baseline difference is an exact inference-only
peak, and it performs no model loading, inference, or benchmark orchestration.
"""

from __future__ import annotations

import ctypes
import math
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

Clock = Callable[[], float]
Sleep = Callable[[float], None]

DEFAULT_SAMPLING_INTERVAL_MS = 25.0

__all__ = [
    "DEFAULT_SAMPLING_INTERVAL_MS",
    "LatencyStats",
    "MeasurementResult",
    "MeasurementUnsupportedError",
    "MemoryCheckpoints",
    "MemoryInterpretation",
    "MemoryProvider",
    "MemorySnapshot",
    "RssSampler",
    "SamplingStats",
    "TimedObservation",
    "TimingConfig",
    "WindowsMemoryProvider",
    "build_checkpoints",
    "default_memory_provider",
    "interpret_memory",
    "measure_inference",
    "timed_call",
]


class MeasurementUnsupportedError(RuntimeError):
    """Raised when a reliable process measurement cannot be obtained."""


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimingConfig:
    """Explicit warm-up and measurement repetition policy."""

    warmup_calls: int = 0
    repetitions: int = 1

    def __post_init__(self) -> None:
        for name, value in (("warmup_calls", self.warmup_calls), ("repetitions", self.repetitions)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.repetitions < 1:
            raise ValueError("repetitions must be at least 1")


@dataclass(frozen=True)
class TimedObservation:
    """Elapsed time for one operation, with no value or model assumptions."""

    operation: str
    elapsed_seconds: float
    call_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "elapsed_seconds": self.elapsed_seconds,
            "call_count": self.call_count,
        }


@dataclass(frozen=True)
class LatencyStats:
    """Latency distribution for measured calls only; warm-up is excluded."""

    operation: str
    config: TimingConfig
    measured_calls: int
    elapsed_seconds: float
    per_call_seconds: tuple[float, ...]
    p50_seconds: float
    p95_seconds: float
    throughput_calls_per_second: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "config": {
                "warmup_calls": self.config.warmup_calls,
                "repetitions": self.config.repetitions,
            },
            "measured_calls": self.measured_calls,
            "elapsed_seconds": self.elapsed_seconds,
            "per_call_seconds": list(self.per_call_seconds),
            "p50_seconds": self.p50_seconds,
            "p95_seconds": self.p95_seconds,
            "throughput_calls_per_second": self.throughput_calls_per_second,
        }


def _validated_clock(clock: Clock) -> Clock:
    if not callable(clock):
        raise TypeError("clock must be callable")
    return clock


def _elapsed(clock: Clock, start: float, end: float) -> float:
    elapsed = end - start
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("clock produced a non-finite or decreasing elapsed time")
    return elapsed


def timed_call(clock: Clock, operation: str, fn: Callable[[], Any]) -> tuple[TimedObservation, Any]:
    """Time one call with an injected monotonic clock and return its value."""
    source = _validated_clock(clock)
    if not isinstance(operation, str) or not operation.strip():
        raise ValueError("operation must be a non-empty string")
    if not callable(fn):
        raise TypeError("fn must be callable")
    start = source()
    value = fn()
    observation = TimedObservation(operation, _elapsed(source, start, source()), 1)
    return observation, value


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot compute a percentile of no values")
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def measure_inference(
    clock: Clock,
    config: TimingConfig,
    fn: Callable[[], Any],
    *,
    operation: str = "inference",
) -> LatencyStats:
    """Warm up, then measure exactly ``config.repetitions`` calls.

    Warm-up calls are executed but never recorded in the latency statistics.
    Throughput is measured in calls per second; callers encode the batch size.
    """
    source = _validated_clock(clock)
    if not isinstance(config, TimingConfig):
        raise TypeError("config must be a TimingConfig")
    if not callable(fn):
        raise TypeError("fn must be callable")

    for _ in range(config.warmup_calls):
        fn()

    durations: list[float] = []
    for _ in range(config.repetitions):
        start = source()
        fn()
        durations.append(_elapsed(source, start, source()))

    total = sum(durations)
    return LatencyStats(
        operation=operation,
        config=config,
        measured_calls=len(durations),
        elapsed_seconds=total,
        per_call_seconds=tuple(durations),
        p50_seconds=_percentile(durations, 0.50),
        p95_seconds=_percentile(durations, 0.95),
        throughput_calls_per_second=len(durations) / total if total > 0 else 0.0,
    )


# ---------------------------------------------------------------------------
# Process memory providers
# ---------------------------------------------------------------------------

_MEMORY_LIMITATIONS = (
    "High-water memory is monotonic and non-resettable within a process.",
    "High-water minus a current-RSS baseline is a lifetime difference, not an "
    "exact inference-attributable incremental peak.",
    "RSS and peak working set are process-level figures, not model-only memory.",
    "A separate load-only process must not be compared with the full process "
    "to claim an exact inference peak.",
)

_SAMPLE_LIMITATIONS = (
    "P_sample is an estimate; short-lived peaks between samples can be missed.",
    "Sampling adds small overhead and its thread may be delayed by native code "
    "holding the GIL.",
)


@dataclass(frozen=True)
class MemorySnapshot:
    """One process-memory reading with explicit status and units."""

    current_rss_bytes: int | None
    high_water_bytes: int | None
    status: str
    units: str = "bytes"
    detail: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"ok", "unsupported", "error"}:
            raise ValueError("status must be ok, unsupported, or error")
        for name, value in (
            ("current_rss_bytes", self.current_rss_bytes),
            ("high_water_bytes", self.high_water_bytes),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be None or a non-negative integer")
        if self.status == "ok" and self.current_rss_bytes is None:
            raise ValueError("an ok snapshot must include current RSS")


@runtime_checkable
class MemoryProvider(Protocol):
    """Platform-isolated source of current RSS and process high-water."""

    def read(self) -> MemorySnapshot:
        """Return a process memory snapshot without ever fabricating values."""
        ...


class UnsupportedMemoryProvider:
    """Explicit unsupported state for platforms without validated support."""

    def __init__(self, detail: str = "no validated process-memory API on this platform") -> None:
        self._detail = detail

    def read(self) -> MemorySnapshot:
        return MemorySnapshot(None, None, "unsupported", detail=self._detail)


class _ProcessMemoryCounters(ctypes.Structure):
    """Windows PROCESS_MEMORY_COUNTERS; DWORD fields then SIZE_T fields."""

    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class WindowsMemoryProvider:
    """Windows implementation using psapi.GetProcessMemoryInfo (peak working set).

    ``GetProcessMemoryInfo`` is exported by ``psapi.dll``; the process pseudo
    handle comes from ``kernel32.dll``. ``api`` and ``process_handle`` are
    injectable so tests can exercise success and failure paths without
    touching the live process. All reported values are bytes.
    """

    def __init__(self, api: Any = None, process_handle: Any = None) -> None:
        if api is None:
            if sys.platform != "win32":
                raise MeasurementUnsupportedError(
                    "WindowsMemoryProvider requires a Windows platform"
                )
            try:
                # GetProcessMemoryInfo is documented in Psapi.dll, not Kernel32.dll.
                psapi = ctypes.WinDLL("psapi", use_last_error=True)
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            except OSError as exc:
                raise MeasurementUnsupportedError(
                    "could not load psapi/kernel32 for process memory measurement"
                ) from exc
            try:
                function = psapi.GetProcessMemoryInfo
            except AttributeError as exc:
                raise MeasurementUnsupportedError(
                    "psapi does not export GetProcessMemoryInfo"
                ) from exc
            if not callable(function):
                raise MeasurementUnsupportedError(
                    "psapi does not export GetProcessMemoryInfo"
                )
            self._configure_signature(function)
            get_handle = kernel32.GetCurrentProcess
            get_handle.argtypes = []
            get_handle.restype = ctypes.c_void_p
            self._api = psapi
            self._handle = (
                process_handle if process_handle is not None else get_handle()
            )
        else:
            self._api = api
            self._handle = (
                process_handle if process_handle is not None else api.GetCurrentProcess()
            )
        if not callable(getattr(self._api, "GetProcessMemoryInfo", None)):
            raise MeasurementUnsupportedError("GetProcessMemoryInfo is unavailable")

    @staticmethod
    def _configure_signature(function: Any) -> None:
        """Declare the documented psapi argument and return types."""
        function.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        function.restype = ctypes.c_int

    def read(self) -> MemorySnapshot:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        try:
            succeeded = self._api.GetProcessMemoryInfo(
                self._handle, ctypes.byref(counters), counters.cb
            )
        except (AttributeError, OSError, ValueError) as exc:
            return MemorySnapshot(
                None,
                None,
                "error",
                detail=f"GetProcessMemoryInfo call failed: {type(exc).__name__}",
            )
        if not succeeded:
            error_code = ctypes.get_last_error()
            return MemorySnapshot(
                None,
                None,
                "error",
                detail=f"GetProcessMemoryInfo failed (LastError={error_code})",
            )
        current = int(counters.WorkingSetSize)
        high_water = int(counters.PeakWorkingSetSize)
        if current < 0 or high_water < 0:
            return MemorySnapshot(None, None, "error", detail="invalid memory counters")
        return MemorySnapshot(current, high_water, "ok")


def default_memory_provider() -> MemoryProvider:
    """Return a validated provider, or an explicit unsupported provider."""
    if sys.platform == "win32":
        try:
            return WindowsMemoryProvider()
        except MeasurementUnsupportedError as exc:
            return UnsupportedMemoryProvider(detail=str(exc))
    return UnsupportedMemoryProvider(
        detail=f"process high-water API not validated for platform {sys.platform}"
    )


# ---------------------------------------------------------------------------
# Checkpoints and interpretation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryCheckpoints:
    """Phase 3A checkpoints from one full process, in bytes."""

    b_preload: int
    h_preload: int | None
    b_preinf: int
    h_preinf: int
    h_full: int
    units: str = "bytes"

    def __post_init__(self) -> None:
        for name, value in (
            ("b_preload", self.b_preload),
            ("b_preinf", self.b_preinf),
            ("h_preinf", self.h_preinf),
            ("h_full", self.h_full),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.h_preload is not None and (
            isinstance(self.h_preload, bool)
            or not isinstance(self.h_preload, int)
            or self.h_preload < 0
        ):
            raise ValueError("h_preload must be None or a non-negative integer")
        if self.h_full < self.h_preinf:
            raise ValueError("high-water is monotonic: h_full cannot be below h_preinf")
        if self.h_preload is not None and self.h_preload > self.h_preinf:
            raise ValueError("high-water is monotonic: h_preload cannot exceed h_preinf")

    def as_dict(self) -> dict[str, Any]:
        return {
            "B_preload": self.b_preload,
            "H_preload": self.h_preload,
            "B_preinf": self.b_preinf,
            "H_preinf": self.h_preinf,
            "H_full": self.h_full,
            "units": self.units,
        }


def build_checkpoints(
    *,
    preload: MemorySnapshot,
    preinf: MemorySnapshot,
    full: MemorySnapshot,
) -> MemoryCheckpoints:
    """Build checkpoints from three snapshots, refusing unsupported readings."""
    snapshots = {"preload": preload, "preinf": preinf, "full": full}
    for name, snapshot in snapshots.items():
        if not isinstance(snapshot, MemorySnapshot):
            raise TypeError(f"{name} must be a MemorySnapshot")
        if snapshot.status != "ok" or snapshot.current_rss_bytes is None:
            raise MeasurementUnsupportedError(
                f"{name} memory measurement {snapshot.status}: {snapshot.detail or 'no current RSS'}"
            )
        if snapshot.units != "bytes":
            raise ValueError(f"{name} snapshot units must be bytes")
    for name, snapshot in (("preinf", preinf), ("full", full)):
        if snapshot.high_water_bytes is None:
            raise MeasurementUnsupportedError(f"{name} snapshot has no high-water value")
    return MemoryCheckpoints(
        b_preload=preload.current_rss_bytes,
        # H_preload is informational and is omitted when unsupported.
        h_preload=preload.high_water_bytes,
        b_preinf=preinf.current_rss_bytes,
        h_preinf=preinf.high_water_bytes,  # type: ignore[arg-type]
        h_full=full.high_water_bytes,  # type: ignore[arg-type]
    )


@dataclass(frozen=True)
class MemoryInterpretation:
    """Interpretation of checkpoints under the Phase 3A rules."""

    outcome: str
    observed_absolute_high_water_bytes: int | None
    inference_rss_upper_bound_bytes: int | None
    lifetime_high_water_minus_baseline_bytes: int
    sampled_rss_bytes: int | None
    sampling_interval_ms: float | None
    p_sample_is_estimate: bool
    limitations: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "observed_absolute_high_water_bytes": self.observed_absolute_high_water_bytes,
            "inference_rss_upper_bound_bytes": self.inference_rss_upper_bound_bytes,
            "lifetime_high_water_minus_baseline_bytes": self.lifetime_high_water_minus_baseline_bytes,
            "note": (
                "lifetime_high_water_minus_baseline_bytes is not an exact "
                "inference-attributable incremental peak"
            ),
            "P_sample_bytes": self.sampled_rss_bytes,
            "sampling_interval_ms": self.sampling_interval_ms,
            "P_sample_is_estimate": self.p_sample_is_estimate,
            "limitations": list(self.limitations),
        }


def interpret_memory(
    checkpoints: MemoryCheckpoints,
    *,
    sampled_rss_bytes: int | None = None,
    sampling_interval_ms: float | None = None,
) -> MemoryInterpretation:
    """Apply the Phase 3A interpretation rules without combining RSS figures."""
    if not isinstance(checkpoints, MemoryCheckpoints):
        raise TypeError("checkpoints must be MemoryCheckpoints")
    if sampled_rss_bytes is not None and (
        isinstance(sampled_rss_bytes, bool)
        or not isinstance(sampled_rss_bytes, int)
        or sampled_rss_bytes < 0
    ):
        raise ValueError("sampled_rss_bytes must be None or a non-negative integer")
    if sampling_interval_ms is not None and (
        isinstance(sampling_interval_ms, bool)
        or not isinstance(sampling_interval_ms, (int, float))
        or not math.isfinite(sampling_interval_ms)
        or sampling_interval_ms <= 0
    ):
        raise ValueError("sampling_interval_ms must be None or a positive finite number")

    base_difference = checkpoints.h_full - checkpoints.b_preinf
    limitations = _MEMORY_LIMITATIONS + (
        ("P_sample is reported separately and is never added to a high-water bound.",)
        + (_SAMPLE_LIMITATIONS if sampled_rss_bytes is not None else ())
    )
    if checkpoints.h_full > checkpoints.h_preinf:
        return MemoryInterpretation(
            outcome="observed_absolute_high_water_after_inference",
            observed_absolute_high_water_bytes=checkpoints.h_full,
            inference_rss_upper_bound_bytes=None,
            lifetime_high_water_minus_baseline_bytes=base_difference,
            sampled_rss_bytes=sampled_rss_bytes,
            sampling_interval_ms=sampling_interval_ms,
            p_sample_is_estimate=True,
            limitations=limitations,
        )
    return MemoryInterpretation(
        outcome="high_water_bound",
        observed_absolute_high_water_bytes=None,
        inference_rss_upper_bound_bytes=checkpoints.h_preinf,
        lifetime_high_water_minus_baseline_bytes=base_difference,
        sampled_rss_bytes=sampled_rss_bytes,
        sampling_interval_ms=sampling_interval_ms,
        p_sample_is_estimate=True,
        limitations=limitations,
    )


# ---------------------------------------------------------------------------
# Sampler and result structure
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SamplingStats:
    """Observed sampling behavior, including the actual interval."""

    configured_interval_ms: float
    observed_interval_ms: float | None
    sample_count: int
    max_rss_bytes: int | None
    status: str
    limitations: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "configured_interval_ms": self.configured_interval_ms,
            "observed_interval_ms": self.observed_interval_ms,
            "sample_count": self.sample_count,
            "max_rss_bytes": self.max_rss_bytes,
            "status": self.status,
            "limitations": list(self.limitations),
        }


class RssSampler:
    """Background sampler of current RSS with deterministic lifecycle."""

    def __init__(
        self,
        provider: MemoryProvider,
        *,
        interval_ms: float = DEFAULT_SAMPLING_INTERVAL_MS,
        clock: Clock | None = None,
        sleep: Sleep | None = None,
    ) -> None:
        if not isinstance(provider, MemoryProvider):
            raise TypeError("provider must be a MemoryProvider")
        if isinstance(interval_ms, bool) or not isinstance(interval_ms, (int, float)):
            raise ValueError("interval_ms must be a positive finite number")
        interval = float(interval_ms)
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("interval_ms must be a positive finite number")
        self._provider = provider
        self._interval_ms = interval
        self._clock = _validated_clock(clock if clock is not None else time.perf_counter)
        self._sleep: Sleep = sleep if sleep is not None else time.sleep
        if not callable(self._sleep):
            raise TypeError("sleep must be callable")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._max_rss: int | None = None
        self._sample_count = 0
        self._timestamps: list[float] = []
        self._status = "ok"

    @property
    def configured_interval_ms(self) -> float:
        return self._interval_ms

    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("sampler is already running")
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        with self._lock:
            self._thread = None

    def __enter__(self) -> RssSampler:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.stop()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                snapshot = self._provider.read()
            except Exception as exc:  # keep the sampler alive; record the failure
                with self._lock:
                    self._status = "error"
                self._stop.set()
                return
            if snapshot.status != "ok" or snapshot.current_rss_bytes is None:
                with self._lock:
                    self._status = snapshot.status
                self._stop.set()
                return
            with self._lock:
                self._sample_count += 1
                self._timestamps.append(self._clock())
                if self._max_rss is None or snapshot.current_rss_bytes > self._max_rss:
                    self._max_rss = snapshot.current_rss_bytes
            self._sleep(self._interval_ms / 1000.0)

    def stats(self) -> SamplingStats:
        with self._lock:
            timestamps = tuple(self._timestamps)
            count = self._sample_count
            maximum = self._max_rss
            status = self._status
        intervals = [
            later - earlier for earlier, later in zip(timestamps, timestamps[1:])
        ]
        observed_ms = (
            (sum(intervals) / len(intervals)) * 1000.0 if intervals else None
        )
        return SamplingStats(
            configured_interval_ms=self._interval_ms,
            observed_interval_ms=observed_ms,
            sample_count=count,
            max_rss_bytes=maximum,
            status=status,
            limitations=_SAMPLE_LIMITATIONS,
        )


@dataclass(frozen=True)
class MeasurementResult:
    """Combined immutable measurement output; no model or ranking decisions."""

    timing: LatencyStats
    load_observation: TimedObservation | None
    memory: MemoryCheckpoints | None
    interpretation: MemoryInterpretation | None
    sampling: SamplingStats | None
    platform: str
    limitations: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "timing": self.timing.as_dict(),
            "load_observation": (
                self.load_observation.as_dict() if self.load_observation is not None else None
            ),
            "memory": self.memory.as_dict() if self.memory is not None else None,
            "interpretation": (
                self.interpretation.as_dict() if self.interpretation is not None else None
            ),
            "sampling": self.sampling.as_dict() if self.sampling is not None else None,
            "platform": self.platform,
            "limitations": list(self.limitations),
        }
