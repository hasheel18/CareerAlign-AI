"""Offline tests for benchmark result structures, persistence, and aggregation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.embedding_evaluation.metrics import METRIC_KEYS  # noqa: E402
from experiments.embedding_evaluation.results import (  # noqa: E402
    STATUS_COMPLETED,
    STATUS_FAILED,
    AggregatedResult,
    BenchmarkRunResult,
    EnvironmentInfo,
    aggregate_runs,
    canonical_json,
    capture_environment,
    load_run_result,
    make_failed_run_result,
    run_result_from_dict,
    save_run_result,
    save_summary,
)

FINGERPRINT = "emb-test-fingerprint"


def _environment() -> EnvironmentInfo:
    return EnvironmentInfo(
        python_version="3.13.5",
        implementation="CPython",
        platform="Windows",
        processor="Intel64",
        cpu_count=8,
        package_versions={"numpy": "2.5.5"},
        thread_settings={"configured_threads": 1},
    )


def _completed(run_id: str = "emb-run-1", repetition: int = 1) -> BenchmarkRunResult:
    means = {key: (0.5 if key == "ndcg_at_10" else None) for key in METRIC_KEYS}
    eligible = {key: (4 if key == "ndcg_at_10" else 0) for key in METRIC_KEYS}
    return BenchmarkRunResult(
        schema_version=1,
        group_id="emb-group-1",
        run_id=run_id,
        repetition=repetition,
        model_id="test/model",
        revision="synthetic-revision",
        dataset_id="embedding-retrieval-v1",
        dataset_version=1,
        dataset_fingerprint=FINGERPRINT,
        config={"threads": 1},
        environment=_environment(),
        status=STATUS_COMPLETED,
        load_observation={"elapsed_seconds": 0.2},
        timing={"p50_seconds": 0.1, "p95_seconds": 0.2, "throughput_calls_per_second": 10.0},
        memory={"H_full": 3000, "H_preinf": 2500},
        interpretation={
            "outcome": "observed_absolute_high_water_after_inference",
            "observed_absolute_high_water_bytes": 3000,
            "inference_rss_upper_bound_bytes": None,
        },
        sampling={"max_rss_bytes": 2800, "observed_interval_ms": 25.0},
        tokenization_audit={"is_clean": True},
        metrics={"macro": {"means": means, "eligible_queries": eligible}},
        retrieval_metadata={"ranking_count": 2},
        failure=None,
        limitations=("test limitation",),
    )


def test_canonical_json_is_deterministic_and_rejects_invalid_payloads() -> None:
    payload = {"b": 1, "a": 2}
    assert canonical_json(payload) == canonical_json({"a": 2, "b": 1})
    assert canonical_json(payload).endswith("\n")
    with pytest.raises(TypeError, match="mapping"):
        canonical_json("not a mapping")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        canonical_json({"bad": float("nan")})


def test_capture_environment_records_actual_values_without_guessing() -> None:
    info = capture_environment(threads=1)
    assert info.python_version
    assert info.thread_settings["configured_threads"] == 1
    assert set(info.package_versions) == {"numpy", "sentence-transformers", "transformers", "torch"}


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("schema_version", 99, "schema_version"),
        ("group_id", "", "group_id"),
        ("run_id", "  ", "run_id"),
        ("repetition", 0, "repetition"),
        ("status", "unknown", "status"),
    ],
)
def test_run_result_rejects_invalid_fields(field: str, value: Any, message: str) -> None:
    data = _completed().as_dict()
    data[field] = value
    with pytest.raises(ValueError, match=message):
        run_result_from_dict(data)


def test_failed_result_requires_and_retains_failure_information() -> None:
    result = make_failed_run_result(
        group_id="emb-group-1",
        run_id="emb-run-failed",
        repetition=1,
        candidate=type("Candidate", (), {"model_id": "test/model", "revision": "rev"})(),
        config={"threads": 1},
        dataset_fingerprint=FINGERPRINT,
        reason="child crashed",
        detail="traceback detail",
        environment=_environment(),
    )
    assert result.status == STATUS_FAILED
    assert result.failure is not None
    assert result.failure["reason"] == "child crashed"
    with pytest.raises(ValueError, match="failure information"):
        BenchmarkRunResult(**{**_completed().as_dict(), "status": STATUS_FAILED, "failure": None})


def test_run_result_roundtrip_persistence(tmp_path: Path) -> None:
    result = _completed()
    path = save_run_result(result, tmp_path)
    assert path == tmp_path / "runs" / "emb-run-1.json"
    assert json.loads(path.read_text(encoding="utf-8")) == result.as_dict()
    assert load_run_result(path).as_dict() == result.as_dict()


def test_run_result_from_dict_rejects_invalid_environment() -> None:
    data = _completed().as_dict()
    data["environment"] = "not an object"
    with pytest.raises(ValueError, match="environment"):
        run_result_from_dict(data)


def test_aggregate_runs_uses_only_successful_runs() -> None:
    failure = make_failed_run_result(
        group_id="emb-group-1",
        run_id="emb-run-failed",
        repetition=2,
        candidate=type("Candidate", (), {"model_id": "test/model", "revision": "synthetic-revision"})(),
        config={"threads": 1},
        dataset_fingerprint=FINGERPRINT,
        reason="failed",
        environment=_environment(),
    )
    aggregate = aggregate_runs(
        [_completed("emb-run-1", 1), _completed("emb-run-3", 3), failure],
        group_id="emb-group-1",
        dataset_fingerprint=FINGERPRINT,
        config={"threads": 1},
    )
    assert aggregate.total_runs == 3
    assert aggregate.successful_runs == 2
    assert len(aggregate.failed_runs) == 1
    assert aggregate.metric_means["ndcg_at_10"] == pytest.approx(0.5)
    assert aggregate.metric_denominators["ndcg_at_10"] == 8
    assert aggregate.latency_means["p50_seconds"] == pytest.approx(0.1)
    assert aggregate.memory_summary["observed_absolute_high_water_bytes"] == [3000, 3000]
    assert "No model winner" in " ".join(aggregate.limitations)


def test_aggregate_runs_still_rejects_mixed_models() -> None:
    other_model = BenchmarkRunResult(**{**_completed().as_dict(), "model_id": "other/model"})
    with pytest.raises(ValueError, match="different models or revisions"):
        aggregate_runs(
            [_completed(), other_model],
            group_id="g",
            dataset_fingerprint=FINGERPRINT,
            config={},
        )


def test_aggregate_runs_rejects_empty_or_inconsistent_inputs() -> None:
    with pytest.raises(ValueError, match="no run results"):
        aggregate_runs([], group_id="g", dataset_fingerprint=FINGERPRINT, config={})
    mismatch = _completed("emb-run-2")
    mismatch = BenchmarkRunResult(**{**mismatch.as_dict(), "revision": "other-revision"})
    with pytest.raises(ValueError, match="different models or revisions"):
        aggregate_runs(
            [_completed(), mismatch],
            group_id="g",
            dataset_fingerprint=FINGERPRINT,
            config={},
        )
    bad_fingerprint = BenchmarkRunResult(
        **{**_completed().as_dict(), "dataset_fingerprint": "emb-other"}
    )
    with pytest.raises(ValueError, match="fingerprint"):
        aggregate_runs(
            [_completed(), bad_fingerprint],
            group_id="g",
            dataset_fingerprint=FINGERPRINT,
            config={},
        )


def test_summary_persistence_and_json_output(tmp_path: Path) -> None:
    aggregate = aggregate_runs(
        [_completed()], group_id="emb-group-1", dataset_fingerprint=FINGERPRINT, config={}
    )
    assert isinstance(aggregate, AggregatedResult)
    path = save_summary(aggregate, tmp_path)
    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8")) == aggregate.as_dict()
