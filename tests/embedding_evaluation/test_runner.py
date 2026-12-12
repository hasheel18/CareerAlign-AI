"""Offline tests for the Phase 3B benchmark runner and CLI.

Child processes, models, tokenizers, memory providers, and clocks are faked.
No weights are downloaded and no real inference is performed.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.embedding_evaluation import runner  # noqa: E402
from experiments.embedding_evaluation.dataset import (  # noqa: E402
    fingerprint_dataset,
    load_dataset,
)
from experiments.embedding_evaluation.measurement import (  # noqa: E402
    MemorySnapshot,
    SamplingStats,
)
from experiments.embedding_evaluation.models import (  # noqa: E402
    CANDIDATE_MODELS,
    CpuExecutionConfig,
    ModelCandidate,
)
from experiments.embedding_evaluation.results import (  # noqa: E402
    STATUS_COMPLETED,
    STATUS_FAILED,
    canonical_json,
)
from experiments.embedding_evaluation.runner import (  # noqa: E402
    BenchmarkConfig,
    ProcessOutcome,
    RunDependencies,
    build_child_command,
    build_parser,
    config_from_dict,
    execute_single_run,
    main,
    run_all,
)

REVISION = "synthetic-revision"


def _config(root: Path, **overrides: Any) -> BenchmarkConfig:
    values: dict[str, Any] = {
        "repetitions": 1,
        "threads": 1,
        "revisions": {item.model_id: REVISION for item in CANDIDATE_MODELS},
        "root": root,
    }
    values.update(overrides)
    return BenchmarkConfig(**values)


class _FakeModel:
    def __init__(self, candidate: ModelCandidate, formatter: Any) -> None:
        self.candidate = candidate
        self.execution = CpuExecutionConfig(threads=1)
        self.formatter = formatter
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def encode(self, texts: Any, *, role: str) -> np.ndarray:
        prepared = tuple(self.formatter(text, role) for text in texts)
        self.calls.append((role, prepared))
        if role == "passage":
            return np.ones((len(prepared), 2))
        return np.tile(np.array([[1.0, 0.0]]), (len(prepared), 1))


def _fake_loader(
    *, candidate: ModelCandidate, execution: CpuExecutionConfig, formatter: Any
):
    return _FakeModel(candidate, formatter)


class _WordCounter:
    def count_tokens(self, text: str) -> int:
        return len(text.split())


def _fake_token_factory(candidate: ModelCandidate, revision: str) -> _WordCounter:
    return _WordCounter()


def _clock():
    counter = itertools.count(1)

    def clock() -> float:
        return float(next(counter)) * 0.01

    return clock


class _SequenceProvider:
    def __init__(self) -> None:
        self.readings = [
            MemorySnapshot(1000, 1000, "ok"),
            MemorySnapshot(2000, 2500, "ok"),
            MemorySnapshot(2200, 2600, "ok"),
            MemorySnapshot(2300, 2700, "ok"),
            MemorySnapshot(1800, 3000, "ok"),
        ]
        self.calls = 0

    def read(self) -> MemorySnapshot:
        value = self.readings[min(self.calls, len(self.readings) - 1)]
        self.calls += 1
        return value


def _dependencies() -> RunDependencies:
    return RunDependencies(
        clock=_clock(),
        memory_provider=_SequenceProvider(),
        token_counter_factory=_fake_token_factory,
        model_loader=_fake_loader,
    )


def _completed_payload(
    run_id: str,
    repetition: int,
    model_id: str,
    revision: str,
    fingerprint: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "group_id": "emb-group-test",
        "run_id": run_id,
        "repetition": repetition,
        "model_id": model_id,
        "revision": revision,
        "dataset_id": "embedding-retrieval-v1",
        "dataset_version": 1,
        "dataset_fingerprint": fingerprint,
        "config": {"threads": 1},
        "environment": {
            "python_version": "3.13.5",
            "implementation": "CPython",
            "platform": "test",
            "processor": "test",
            "cpu_count": 1,
            "package_versions": {},
            "thread_settings": {},
        },
        "status": STATUS_COMPLETED,
        "load_observation": None,
        "timing": None,
        "memory": None,
        "interpretation": None,
        "sampling": None,
        "tokenization_audit": None,
        "metrics": None,
        "retrieval_metadata": None,
        "failure": None,
        "limitations": [],
    }


def _fake_success_runner(fingerprint: str):
    def run(command: Any, *, cwd: Any, timeout: Any) -> ProcessOutcome:
        run_id = command[command.index("--run-id") + 1]
        repetition = int(command[command.index("--repetition") + 1])
        payload = _completed_payload(
            run_id, repetition, CANDIDATE_MODELS[0].model_id, REVISION, fingerprint
        )
        return ProcessOutcome(0, canonical_json(payload), "")

    return run


# ---------------------------------------------------------------------------
# Configuration and candidate selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"repetitions": 0},
        {"threads": 0},
        {"warmup_calls": -1},
        {"measured_repetitions": 0},
        {"sampling_interval_ms": 0},
        {"backend": "cuda"},
        {"device": "gpu"},
    ],
)
def test_invalid_configuration_values_are_rejected(tmp_path: Path, overrides: Any) -> None:
    with pytest.raises(ValueError):
        _config(tmp_path, **overrides)


def test_configuration_requires_explicit_revisions(tmp_path: Path) -> None:
    config = _config(tmp_path, revisions={})
    with pytest.raises(ValueError, match="no resolved revision"):
        config.validate((CANDIDATE_MODELS[0],))
    with pytest.raises(ValueError, match="unapproved model"):
        _config(tmp_path, revisions={"unknown/model": REVISION}).validate()
    with pytest.raises(ValueError, match="empty revision"):
        _config(tmp_path, revisions={CANDIDATE_MODELS[0].model_id: "  "}).validate()
    unapproved = ModelCandidate("unknown", "unknown/model")
    with pytest.raises(ValueError, match="unapproved candidate"):
        _config(tmp_path).validate((unapproved,))


def test_config_json_roundtrip() -> None:
    project_root = runner.PROJECT_ROOT / "runtime" / "embedding_evaluation" / "roundtrip"
    config = _config(project_root, repetitions=2, threads=1)
    assert config_from_dict(config.as_dict()).as_dict() == config.as_dict()


def test_cli_list_candidates_and_validate_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--list-candidates"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert {item["candidate_id"] for item in listing["candidates"]} == {
        item.candidate_id for item in CANDIDATE_MODELS
    }
    assert all(item["revision_required"] for item in listing["candidates"])

    args = [
        "--validate-only",
        "--candidate-id",
        CANDIDATE_MODELS[0].candidate_id,
        "--revision",
        f"{CANDIDATE_MODELS[0].model_id}={REVISION}",
        "--root",
        str(tmp_path),
    ]
    assert main(args) == 0
    config = json.loads(capsys.readouterr().out)
    assert config["revisions"][CANDIDATE_MODELS[0].model_id] == REVISION

    assert main(["--validate-only"]) == 2
    assert "invalid benchmark configuration" in capsys.readouterr().err
    assert main(["--validate-only", "--candidate-id", "unknown", "--revision",
                 f"{CANDIDATE_MODELS[0].model_id}={REVISION}"]) == 2


def test_build_child_command_contains_isolation_and_identity(tmp_path: Path) -> None:
    config = _config(tmp_path)
    command = build_child_command(
        config,
        CANDIDATE_MODELS[0],
        run_id="emb-run-x",
        group_id="emb-group-x",
        repetition=2,
    )
    assert command[:2] == [sys.executable, "-m"]
    assert "experiments.embedding_evaluation.runner" in command
    assert "--child" in command
    assert command[command.index("--candidate-id") + 1] == CANDIDATE_MODELS[0].candidate_id
    assert command[command.index("--run-id") + 1] == "emb-run-x"
    assert command[command.index("--repetition") + 1] == "2"
    assert json.loads(command[command.index("--config-json") + 1])["revisions"][
        CANDIDATE_MODELS[0].model_id
    ] == REVISION


def test_build_parser_supports_approved_defaults() -> None:
    args = build_parser().parse_args([])
    assert args.repetitions == 3
    assert args.threads == 1
    assert args.sampling_interval_ms == 25.0


# ---------------------------------------------------------------------------
# Child execution
# ---------------------------------------------------------------------------


def test_execute_single_run_with_fakes(tmp_path: Path) -> None:
    config = _config(tmp_path, sampling_interval_ms=1.0)
    result = execute_single_run(
        config,
        CANDIDATE_MODELS[0],
        run_id="emb-run-child",
        group_id="emb-group-child",
        repetition=1,
        dependencies=_dependencies(),
    )
    fingerprint = fingerprint_dataset(load_dataset())
    assert result.status == STATUS_COMPLETED
    assert result.failure is None
    assert result.dataset_fingerprint == fingerprint
    assert result.model_id == CANDIDATE_MODELS[0].model_id
    assert result.revision == REVISION
    assert result.load_observation is not None
    assert result.timing["measured_calls"] == config.measured_repetitions
    assert result.memory["H_full"] >= result.memory["H_preinf"]
    assert result.sampling["sample_count"] >= 1
    assert result.tokenization_audit["queries"]["count"] == 40
    assert result.tokenization_audit["passages"]["count"] == 120
    assert result.metrics["macro"]["means"]
    assert result.retrieval_metadata["ranking_count"] == 40


def test_child_cli_with_missing_identifiers_fails(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--child"]) == 2
    assert "requires config/run identifiers" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Orchestration, failures, and persistence
# ---------------------------------------------------------------------------


def test_run_all_uses_fresh_process_per_repetition_and_persists(tmp_path: Path) -> None:
    fingerprint = fingerprint_dataset(load_dataset())
    calls: list[list[str]] = []

    def runner(command: Any, *, cwd: Any, timeout: Any) -> ProcessOutcome:
        calls.append(list(command))
        return _fake_success_runner(fingerprint)(command, cwd=cwd, timeout=timeout)

    config = _config(tmp_path, repetitions=2)
    results, summaries = run_all(
        config,
        (CANDIDATE_MODELS[0],),
        group_id="emb-group-test",
        process_runner=runner,
    )
    assert len(calls) == 2
    assert len({call[call.index("--run-id") + 1] for call in calls}) == 2
    assert all("--child" in call for call in calls)
    assert len(summaries) == 1
    assert summaries[0].successful_runs == 2
    assert summaries[0].failed_runs == ()
    assert all(item.status == STATUS_COMPLETED for item in results)
    assert len(list((tmp_path / "runs").glob("*.json"))) == 2
    assert len(list((tmp_path / "summaries").glob("*.json"))) == 1


def test_failed_child_runs_are_retained_not_silently_dropped(tmp_path: Path) -> None:
    fingerprint = fingerprint_dataset(load_dataset())

    def failed_runner(command: Any, *, cwd: Any, timeout: Any) -> ProcessOutcome:
        return ProcessOutcome(1, "", "child exploded")

    results, summaries = run_all(
        _config(tmp_path),
        (CANDIDATE_MODELS[0],),
        group_id="emb-group-test",
        process_runner=failed_runner,
    )
    assert results[0].status == STATUS_FAILED
    assert results[0].failure is not None
    assert "child exploded" in results[0].failure["detail"]
    assert len(summaries) == 1
    assert summaries[0].failed_runs
    assert summaries[0].successful_runs == 0
    assert summaries[0].metric_means["ndcg_at_10"] is None


@pytest.mark.parametrize(
    "stdout",
    ["not json", "{bad json"],
)
def test_invalid_child_results_become_failed_runs(tmp_path: Path, stdout: str) -> None:
    results, _ = run_all(
        _config(tmp_path),
        (CANDIDATE_MODELS[0],),
        group_id="emb-group-test",
        process_runner=lambda command, **kwargs: ProcessOutcome(0, stdout, ""),
    )
    assert results[0].status == STATUS_FAILED
    assert results[0].failure is not None


def test_wrong_fingerprint_child_result_is_rejected(tmp_path: Path) -> None:
    def wrong_fingerprint(command: Any, *, cwd: Any, timeout: Any) -> ProcessOutcome:
        payload = _completed_payload(
            "emb-run-x", 1, CANDIDATE_MODELS[0].model_id, REVISION, "emb-wrong"
        )
        return ProcessOutcome(0, canonical_json(payload), "")

    results, _ = run_all(
        _config(tmp_path),
        (CANDIDATE_MODELS[0],),
        group_id="emb-group-test",
        process_runner=wrong_fingerprint,
    )
    assert results[0].status == STATUS_FAILED
    assert "fingerprint" in results[0].failure["reason"]


def test_cli_reports_failure_with_nonzero_exit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fingerprint = fingerprint_dataset(load_dataset())
    code = main(
        [
            "--candidate-id",
            CANDIDATE_MODELS[0].candidate_id,
            "--revision",
            f"{CANDIDATE_MODELS[0].model_id}={REVISION}",
            "--repetitions",
            "1",
            "--root",
            str(tmp_path),
        ],
        process_runner=_fake_success_runner(fingerprint),
        group_id="emb-group-test",
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summaries"][0]["successful_runs"] == 1

    code = main(
        [
            "--candidate-id",
            CANDIDATE_MODELS[0].candidate_id,
            "--revision",
            f"{CANDIDATE_MODELS[0].model_id}={REVISION}",
            "--repetitions",
            "1",
            "--root",
            str(tmp_path),
        ],
        process_runner=lambda command, **kwargs: ProcessOutcome(1, "", "boom"),
        group_id="emb-group-test-2",
    )
    assert code == 1


# ---------------------------------------------------------------------------
# Regressions for the two real-execution blockers
# ---------------------------------------------------------------------------


def _child_base_args(tmp_path: Path) -> list[str]:
    return [
        "--child",
        "--config-json",
        canonical_json(_config(tmp_path).as_dict()).strip(),
        "--run-id",
        "emb-run-child-cli",
        "--run-group-id",
        "emb-group-test",
        "--repetition",
        "1",
    ]


def test_child_mode_accepts_exactly_one_known_candidate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        _child_base_args(tmp_path) + ["--candidate-id", CANDIDATE_MODELS[0].candidate_id],
        dependencies=_dependencies(),
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model_id"] == CANDIDATE_MODELS[0].model_id
    assert payload["status"] == STATUS_COMPLETED


def test_child_mode_rejects_missing_multiple_and_unknown_candidates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _child_base_args(tmp_path)
    assert main(base, dependencies=_dependencies()) == 2
    assert "exactly one --candidate-id" in capsys.readouterr().err

    assert main(
        base
        + [
            "--candidate-id",
            CANDIDATE_MODELS[0].candidate_id,
            "--candidate-id",
            CANDIDATE_MODELS[1].candidate_id,
        ],
        dependencies=_dependencies(),
    ) == 2
    assert "exactly one --candidate-id" in capsys.readouterr().err

    assert main(
        base + ["--candidate-id", "unknown-candidate"],
        dependencies=_dependencies(),
    ) == 2
    assert "unknown candidate_id" in capsys.readouterr().err


def test_multi_model_orchestration_creates_one_summary_per_model(tmp_path: Path) -> None:
    fingerprint = fingerprint_dataset(load_dataset())
    config = _config(tmp_path, repetitions=1)

    def runner(command: Any, *, cwd: Any, timeout: Any) -> ProcessOutcome:
        candidate_id = command[command.index("--candidate-id") + 1]
        candidate = next(item for item in CANDIDATE_MODELS if item.candidate_id == candidate_id)
        run_id = command[command.index("--run-id") + 1]
        payload = _completed_payload(
            run_id, 1, candidate.model_id, config.revision_for(candidate), fingerprint
        )
        return ProcessOutcome(0, canonical_json(payload), "")

    results, summaries = run_all(
        config, CANDIDATE_MODELS, group_id="emb-group-multi", process_runner=runner
    )
    assert len(results) == 3
    assert len(summaries) == 3
    assert {item.model_id for item in summaries} == {item.model_id for item in CANDIDATE_MODELS}
    assert len(list((tmp_path / "summaries").glob("*.json"))) == 3


def test_keyword_only_loader_receives_exact_arguments(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def keyword_loader(
        *, candidate: ModelCandidate, execution: CpuExecutionConfig, formatter: Any
    ):
        calls.append(
            {"candidate": candidate, "execution": execution, "formatter": formatter}
        )
        return _FakeModel(candidate, formatter)

    deps = RunDependencies(
        clock=_clock(),
        memory_provider=_SequenceProvider(),
        token_counter_factory=_fake_token_factory,
        model_loader=keyword_loader,
    )
    config = _config(tmp_path, threads=1, sampling_interval_ms=1.0)
    result = execute_single_run(
        config,
        CANDIDATE_MODELS[1],  # E5: formatter prefix is observable
        run_id="emb-run-keyword",
        group_id="emb-group-test",
        repetition=1,
        dependencies=deps,
    )

    assert result.status == STATUS_COMPLETED
    assert len(calls) == 1
    assert calls[0]["candidate"].model_id == CANDIDATE_MODELS[1].model_id
    assert calls[0]["candidate"].revision == REVISION
    assert calls[0]["execution"].threads == 1
    assert calls[0]["execution"].device == "cpu"
    assert calls[0]["formatter"]("text", "query") == "query: text"
    assert calls[0]["formatter"]("text", "passage") == "passage: text"


def test_positional_only_loader_cannot_satisfy_the_call(tmp_path: Path) -> None:
    def positional_loader(candidate: Any, execution: Any, formatter: Any, /) -> Any:
        return _FakeModel(candidate, formatter)

    deps = RunDependencies(
        clock=_clock(),
        memory_provider=_SequenceProvider(),
        token_counter_factory=_fake_token_factory,
        model_loader=positional_loader,
    )
    with pytest.raises(TypeError):
        execute_single_run(
            _config(tmp_path, sampling_interval_ms=1.0),
            CANDIDATE_MODELS[0],
            run_id="emb-run-positional",
            group_id="emb-group-test",
            repetition=1,
            dependencies=deps,
        )


class _SpySampler:
    """Records sampler construction and lifecycle without real sleeping."""

    instances: list[_SpySampler] = []

    def __init__(
        self,
        provider: Any,
        *,
        interval_ms: float,
        clock: Any,
        sleep: Any = None,
    ) -> None:
        self.provider = provider
        self.interval_ms = interval_ms
        self.clock = clock
        self.sleep = sleep
        self.start_calls = 0
        self.stop_calls = 0
        _SpySampler.instances.append(self)

    def start(self) -> None:
        self.start_calls += 1

    def stop(self) -> None:
        self.stop_calls += 1

    def stats(self) -> SamplingStats:
        return SamplingStats(
            configured_interval_ms=self.interval_ms,
            observed_interval_ms=None,
            sample_count=0,
            max_rss_bytes=None,
            status="ok",
            limitations=(),
        )


def test_runner_uses_real_sampler_sleep_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _SpySampler.instances.clear()
    monkeypatch.setattr(runner, "RssSampler", _SpySampler)

    result = execute_single_run(
        _config(tmp_path, sampling_interval_ms=25.0),
        CANDIDATE_MODELS[0],
        run_id="emb-run-sampler",
        group_id="emb-group-test",
        repetition=1,
        dependencies=_dependencies(),
    )

    assert result.status == STATUS_COMPLETED
    assert len(_SpySampler.instances) == 1
    spy = _SpySampler.instances[0]
    assert spy.interval_ms == 25.0
    assert spy.sleep is None or spy.sleep is time.sleep
    assert not (callable(spy.sleep) and spy.sleep is not time.sleep)
    assert (spy.start_calls, spy.stop_calls) == (1, 1)


def test_runner_sampler_cleanup_on_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _SpySampler.instances.clear()
    monkeypatch.setattr(runner, "RssSampler", _SpySampler)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(runner, "run_retrieval", boom)
    with pytest.raises(RuntimeError, match="boom"):
        execute_single_run(
            _config(tmp_path, sampling_interval_ms=25.0),
            CANDIDATE_MODELS[0],
            run_id="emb-run-sampler-fail",
            group_id="emb-group-test",
            repetition=1,
            dependencies=_dependencies(),
        )

    spy = _SpySampler.instances[0]
    assert (spy.start_calls, spy.stop_calls) == (1, 1)


def test_failed_run_remains_in_its_own_model_summary(tmp_path: Path) -> None:
    fingerprint = fingerprint_dataset(load_dataset())
    config = _config(tmp_path, repetitions=1)
    failing_model = CANDIDATE_MODELS[1]

    def runner(command: Any, *, cwd: Any, timeout: Any) -> ProcessOutcome:
        candidate_id = command[command.index("--candidate-id") + 1]
        if candidate_id == failing_model.candidate_id:
            return ProcessOutcome(1, "", "boom")
        candidate = next(item for item in CANDIDATE_MODELS if item.candidate_id == candidate_id)
        run_id = command[command.index("--run-id") + 1]
        payload = _completed_payload(
            run_id, 1, candidate.model_id, config.revision_for(candidate), fingerprint
        )
        return ProcessOutcome(0, canonical_json(payload), "")

    results, summaries = run_all(
        config, CANDIDATE_MODELS, group_id="emb-group-failure", process_runner=runner
    )
    assert len(results) == 3
    by_model = {item.model_id: item for item in summaries}
    assert by_model[failing_model.model_id].successful_runs == 0
    assert len(by_model[failing_model.model_id].failed_runs) == 1
    assert by_model[CANDIDATE_MODELS[0].model_id].successful_runs == 1
    assert by_model[CANDIDATE_MODELS[2].model_id].successful_runs == 1
