"""Phase 3B embedding benchmark runner and CLI.

Each complete model run executes in a fresh OS process so process high-water
memory measurements are meaningful. This module orchestrates accepted Groups
1–5 and writes machine-readable artifacts under the ignored ``runtime/`` tree;
it never selects a production model or downloads weights during validation.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .dataset import fingerprint_dataset, load_dataset
from .formatting import audit, formatter_for
from .measurement import (
    DEFAULT_SAMPLING_INTERVAL_MS,
    Clock,
    MemoryProvider,
    RssSampler,
    TimingConfig,
    build_checkpoints,
    default_memory_provider,
    interpret_memory,
    measure_inference,
    timed_call,
)
from .metrics import evaluate_retrieval
from .models import (
    CANDIDATE_MODELS,
    CpuExecutionConfig,
    EmbeddingModel,
    ModelCandidate,
    TextFormatter,
    load_model,
    with_resolved_revision,
)
from .results import (
    STATUS_COMPLETED,
    STATUS_FAILED,
    AggregatedResult,
    BenchmarkRunResult,
    aggregate_runs,
    canonical_json,
    capture_environment,
    make_failed_run_result,
    run_result_from_dict,
    save_run_result,
    save_summary,
)
from .retrieval import run_retrieval

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT_ROOT / "runtime" / "embedding_evaluation"
WARMUP_TEXT = "Embedding benchmark warm-up text."

DEFAULT_REPETITIONS = 3
DEFAULT_THREADS = 1
DEFAULT_WARMUP_CALLS = 3
DEFAULT_MEASURED_REPETITIONS = 3
CHILD_TIMEOUT_SECONDS = 1800

__all__ = [
    "DEFAULT_REPETITIONS",
    "DEFAULT_THREADS",
    "BenchmarkConfig",
    "ProcessOutcome",
    "RunDependencies",
    "build_child_command",
    "build_parser",
    "config_from_dict",
    "execute_single_run",
    "main",
    "run_all",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkConfig:
    """Approved benchmark settings; revisions must be supplied explicitly."""

    repetitions: int = DEFAULT_REPETITIONS
    threads: int = DEFAULT_THREADS
    sampling_interval_ms: float = DEFAULT_SAMPLING_INTERVAL_MS
    warmup_calls: int = DEFAULT_WARMUP_CALLS
    measured_repetitions: int = DEFAULT_MEASURED_REPETITIONS
    revisions: dict[str, str] = field(default_factory=dict)
    root: Path = DEFAULT_ROOT
    backend: str = "sentence-transformers"
    device: str = "cpu"

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("repetitions", self.repetitions, 1),
            ("threads", self.threads, 1),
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
        if not isinstance(self.root, Path):
            raise TypeError("root must be a Path")
        if self.backend != "sentence-transformers" or self.device != "cpu":
            raise ValueError("only the sentence-transformers CPU backend is approved")

    def revision_for(self, candidate: ModelCandidate) -> str:
        revision = self.revisions.get(candidate.model_id)
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError(f"no resolved revision supplied for {candidate.model_id}")
        return revision

    def validate(self, candidates: Sequence[ModelCandidate] = CANDIDATE_MODELS) -> None:
        """Validate all settings before any expensive work begins."""
        known_models = {item.model_id for item in CANDIDATE_MODELS}
        known_ids = {item.candidate_id for item in CANDIDATE_MODELS}
        for model_id in self.revisions:
            if model_id not in known_models:
                raise ValueError(f"revision supplied for unapproved model: {model_id}")
            value = self.revisions[model_id]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"empty revision supplied for {model_id}")
        for candidate in candidates:
            if (
                candidate.model_id not in known_models
                or candidate.candidate_id not in known_ids
            ):
                raise ValueError(f"unapproved candidate: {candidate.model_id}")
            self.revision_for(candidate)

    def as_dict(self) -> dict[str, Any]:
        try:
            relative_root: str | None = str(self.root.relative_to(PROJECT_ROOT))
        except ValueError:
            relative_root = None
        return {
            "repetitions": self.repetitions,
            "threads": self.threads,
            "sampling_interval_ms": float(self.sampling_interval_ms),
            "warmup_calls": self.warmup_calls,
            "measured_repetitions": self.measured_repetitions,
            "revisions": dict(self.revisions),
            "runtime_root": relative_root,
            "backend": self.backend,
            "device": self.device,
        }


def config_from_dict(payload: Mapping[str, Any]) -> BenchmarkConfig:
    """Rebuild a config from the JSON passed to a child process."""
    data = dict(payload)
    root_value = data.get("runtime_root")
    root = PROJECT_ROOT / root_value if root_value else DEFAULT_ROOT
    return BenchmarkConfig(
        repetitions=int(data["repetitions"]),
        threads=int(data["threads"]),
        sampling_interval_ms=float(data["sampling_interval_ms"]),
        warmup_calls=int(data["warmup_calls"]),
        measured_repetitions=int(data["measured_repetitions"]),
        revisions=dict(data["revisions"]),
        root=root,
        backend=str(data["backend"]),
        device=str(data["device"]),
    )


# ---------------------------------------------------------------------------
# Injectable dependencies and process boundary
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunDependencies:
    """Test seams for clocks, providers, tokenizers, and model loading."""

    clock: Clock = time.perf_counter
    sleep: Callable[[float], None] | None = None
    memory_provider: MemoryProvider | None = None
    token_counter_factory: Callable[[ModelCandidate, str], Any] | None = None
    # Called with keywords to match load_model(candidate, *, execution, formatter).
    model_loader: Callable[..., EmbeddingModel] = load_model


class TransformersTokenCounter:
    """Real tokenizer wrapper; imports transformers only when constructed."""

    def __init__(self, candidate: ModelCandidate, revision: str) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            candidate.model_id, revision=revision
        )

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=True))


@dataclass(frozen=True)
class ProcessOutcome:
    returncode: int
    stdout: str
    stderr: str


ProcessRunner = Callable[..., ProcessOutcome]


def default_process_runner(
    command: Sequence[str], *, cwd: Path, timeout: int = CHILD_TIMEOUT_SECONDS
) -> ProcessOutcome:
    """Run one child process to completion with captured output."""
    completed = subprocess.run(
        list(command),
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return ProcessOutcome(completed.returncode, completed.stdout, completed.stderr)


def build_child_command(
    config: BenchmarkConfig,
    candidate: ModelCandidate,
    *,
    run_id: str,
    group_id: str,
    repetition: int,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "experiments.embedding_evaluation.runner",
        "--child",
        "--config-json",
        canonical_json(config.as_dict()).strip(),
        "--candidate-id",
        candidate.candidate_id,
        "--run-id",
        run_id,
        "--run-group-id",
        group_id,
        "--repetition",
        str(repetition),
    ]


# ---------------------------------------------------------------------------
# One run in one process
# ---------------------------------------------------------------------------


def execute_single_run(
    config: BenchmarkConfig,
    candidate: ModelCandidate,
    *,
    run_id: str,
    group_id: str,
    repetition: int,
    dependencies: RunDependencies | None = None,
) -> BenchmarkRunResult:
    """Load, warm up, sample, retrieve, score, and report one model run."""
    deps = RunDependencies() if dependencies is None else dependencies
    revision = config.revision_for(candidate)
    resolved = with_resolved_revision(candidate, revision)
    config.validate((resolved,))

    dataset = load_dataset()
    fingerprint = fingerprint_dataset(dataset)
    provider = deps.memory_provider or default_memory_provider()
    clock = deps.clock

    preload = provider.read()
    execution = CpuExecutionConfig(threads=config.threads)
    formatter = formatter_for(resolved)
    load_observation, model = timed_call(
        clock,
        "model_load",
        lambda: deps.model_loader(
            candidate=resolved, execution=execution, formatter=formatter
        ),
    )

    for _ in range(config.warmup_calls):
        model.encode([WARMUP_TEXT], role="query")
    preinf = provider.read()

    captured: dict[str, Any] = {}

    def inference_fn() -> None:
        result = run_retrieval(lambda _formatter: model, resolved, dataset=dataset)
        captured["result"] = result

    # No no-op sleep override: RssSampler keeps its real time.sleep default so
    # the configured sampling interval is respected in real runs. An injected
    # sleep remains available as a deterministic test seam only.
    sampler_kwargs: dict[str, Any] = {
        "provider": provider,
        "interval_ms": config.sampling_interval_ms,
        "clock": clock,
    }
    if deps.sleep is not None:
        sampler_kwargs["sleep"] = deps.sleep
    sampler = RssSampler(**sampler_kwargs)
    sampler.start()
    try:
        timing = measure_inference(
            clock,
            TimingConfig(warmup_calls=0, repetitions=config.measured_repetitions),
            inference_fn,
        )
    finally:
        sampler.stop()

    full = provider.read()
    sampling = sampler.stats()
    checkpoints = build_checkpoints(preload=preload, preinf=preinf, full=full)
    interpretation = interpret_memory(
        checkpoints,
        sampled_rss_bytes=sampling.max_rss_bytes,
        sampling_interval_ms=sampling.observed_interval_ms,
    )

    retrieval = captured.get("result")
    if retrieval is None:
        raise RuntimeError("inference produced no retrieval result")
    evaluation = evaluate_retrieval(retrieval, dataset=dataset)

    tokenizer_factory = deps.token_counter_factory or TransformersTokenCounter
    tokenizer = tokenizer_factory(resolved, revision)
    audit_result = audit(
        [(item.query_id, item.text) for item in dataset.queries],
        [(item.passage_id, item.text) for item in dataset.corpus],
        model=resolved,
        tokenizer=tokenizer,
    )

    limitations = (
        *interpretation.limitations,
        *sampling.limitations,
        "Latency covers full retrieval repetitions with warm-up excluded.",
        "Same-environment repeatability only; cross-environment comparability "
        "requires identical versions, hardware, and settings.",
    )
    return BenchmarkRunResult(
        schema_version=1,
        group_id=group_id,
        run_id=run_id,
        repetition=repetition,
        model_id=resolved.model_id,
        revision=revision,
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        dataset_fingerprint=fingerprint,
        config=config.as_dict(),
        environment=capture_environment(threads=config.threads),
        status=STATUS_COMPLETED,
        load_observation=load_observation.as_dict(),
        timing=timing.as_dict(),
        memory=checkpoints.as_dict(),
        interpretation=interpretation.as_dict(),
        sampling=sampling.as_dict(),
        tokenization_audit=audit_result.as_dict(),
        metrics=evaluation.as_dict(),
        retrieval_metadata={
            "passage_embeddings": retrieval.passage_embeddings.as_dict(),
            "query_embeddings": retrieval.query_embeddings.as_dict(),
            "ranking_count": len(retrieval.rankings),
        },
        failure=None,
        limitations=limitations,
    )


# ---------------------------------------------------------------------------
# Orchestration across fresh processes
# ---------------------------------------------------------------------------


def _new_identifier(prefix: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}-{uuid4().hex[:8]}"


def run_all(
    config: BenchmarkConfig,
    candidates: Sequence[ModelCandidate],
    *,
    group_id: str | None = None,
    process_runner: ProcessRunner | None = None,
    root: Path | None = None,
) -> tuple[list[BenchmarkRunResult], tuple[AggregatedResult, ...]]:
    """Run every candidate repetition in its own process and persist results.

    Individual runs are preserved verbatim. Aggregates are computed strictly
    per (model_id, revision), so mixed-model results are never combined.
    """
    config.validate(candidates)
    group = group_id or _new_identifier("emb-group")
    output_root = root if root is not None else config.root
    runner = process_runner or default_process_runner
    fingerprint = fingerprint_dataset(load_dataset())
    results: list[BenchmarkRunResult] = []

    for candidate in candidates:
        revision = config.revision_for(candidate)
        for repetition in range(1, config.repetitions + 1):
            run_id = _new_identifier("emb-run")
            command = build_child_command(
                config,
                candidate,
                run_id=run_id,
                group_id=group,
                repetition=repetition,
            )
            environment = capture_environment(threads=config.threads)
            outcome = runner(command, cwd=PROJECT_ROOT, timeout=CHILD_TIMEOUT_SECONDS)
            try:
                payload = json.loads(outcome.stdout)
                result = run_result_from_dict(payload)
                if result.status != STATUS_COMPLETED:
                    raise ValueError("child reported a failed run")
                if result.dataset_fingerprint != fingerprint:
                    raise ValueError("child dataset fingerprint mismatch")
                if result.model_id != candidate.model_id or result.revision != revision:
                    raise ValueError("child result identity mismatch")
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                result = make_failed_run_result(
                    group_id=group,
                    run_id=run_id,
                    repetition=repetition,
                    candidate=with_resolved_revision(candidate, revision),
                    config=config.as_dict(),
                    dataset_fingerprint=fingerprint,
                    reason=f"child run failed: {type(exc).__name__}: {str(exc)[:300]}",
                    detail=(
                        f"returncode={outcome.returncode}; stderr={outcome.stderr[:1000]}; "
                        f"stdout={outcome.stdout[:500]}"
                    ),
                    environment=environment,
                )
            save_run_result(result, output_root)
            results.append(result)

    grouped: dict[tuple[str, str], list[BenchmarkRunResult]] = {}
    for result in results:
        grouped.setdefault((result.model_id, result.revision), []).append(result)
    summaries = tuple(
        aggregate_runs(
            group_results,
            group_id=group,
            dataset_fingerprint=fingerprint,
            config=config.as_dict(),
        )
        for group_results in grouped.values()
    )
    for summary in summaries:
        save_summary(summary, output_root)
    return results, summaries


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_revisions(entries: Sequence[str] | None) -> dict[str, str]:
    revisions: dict[str, str] = {}
    for entry in entries or ():
        if "=" not in entry:
            raise ValueError(f"revision must be MODEL_ID=REVISION: {entry}")
        model_id, revision = entry.split("=", 1)
        if not model_id.strip() or not revision.strip():
            raise ValueError(f"revision must be MODEL_ID=REVISION: {entry}")
        revisions[model_id.strip()] = revision.strip()
    return revisions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="experiments.embedding_evaluation.runner",
        description="Run the local embedding benchmark (no automatic downloads).",
    )
    parser.add_argument("--candidate-id", action="append", default=[], help="candidate to run")
    parser.add_argument("--all", action="store_true", help="run all approved candidates")
    parser.add_argument("--revision", action="append", default=[], metavar="MODEL_ID=REVISION")
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument(
        "--sampling-interval-ms", type=float, default=DEFAULT_SAMPLING_INTERVAL_MS
    )
    parser.add_argument("--warmup-calls", type=int, default=DEFAULT_WARMUP_CALLS)
    parser.add_argument("--measured-repetitions", type=int, default=DEFAULT_MEASURED_REPETITIONS)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--list-candidates", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config-json", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--run-id", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--run-group-id", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--repetition", type=int, default=1, help=argparse.SUPPRESS)
    return parser


def _select_candidates(args: argparse.Namespace) -> tuple[ModelCandidate, ...]:
    by_id = {item.candidate_id: item for item in CANDIDATE_MODELS}
    if args.all or not args.candidate_id:
        return CANDIDATE_MODELS
    selected: list[ModelCandidate] = []
    for candidate_id in args.candidate_id:
        if candidate_id not in by_id:
            raise ValueError(f"unknown candidate_id: {candidate_id}")
        if by_id[candidate_id] not in selected:
            selected.append(by_id[candidate_id])
    return tuple(selected)


def _build_config(args: argparse.Namespace) -> BenchmarkConfig:
    return BenchmarkConfig(
        repetitions=args.repetitions,
        threads=args.threads,
        sampling_interval_ms=args.sampling_interval_ms,
        warmup_calls=args.warmup_calls,
        measured_repetitions=args.measured_repetitions,
        revisions=_parse_revisions(args.revision),
        root=args.root,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    process_runner: ProcessRunner | None = None,
    group_id: str | None = None,
    dependencies: RunDependencies | None = None,
) -> int:
    args = build_parser().parse_args(argv)

    if args.list_candidates:
        print(
            canonical_json(
                {
                    "candidates": [
                        {
                            "candidate_id": item.candidate_id,
                            "model_id": item.model_id,
                            "revision_required": True,
                        }
                        for item in CANDIDATE_MODELS
                    ]
                }
            ).strip()
        )
        return 0

    if args.child:
        if not args.config_json or not args.run_id or not args.run_group_id:
            print("child invocation requires config/run identifiers", file=sys.stderr)
            return 2
        try:
            # --candidate-id is list-valued (action="append"); child mode must
            # receive exactly one value. Reject missing/multiple/unknown IDs
            # explicitly instead of raising StopIteration.
            child_ids = list(args.candidate_id or [])
            if len(child_ids) != 1:
                print(
                    "child invocation requires exactly one --candidate-id",
                    file=sys.stderr,
                )
                return 2
            candidate = next(
                (item for item in CANDIDATE_MODELS if item.candidate_id == child_ids[0]),
                None,
            )
            if candidate is None:
                print(f"unknown candidate_id: {child_ids[0]}", file=sys.stderr)
                return 2
            config = config_from_dict(json.loads(args.config_json))
            result = execute_single_run(
                config,
                candidate,
                run_id=args.run_id,
                group_id=args.run_group_id,
                repetition=args.repetition,
                dependencies=dependencies,
            )
        except Exception as exc:  # report failures explicitly, never silently
            print(f"child run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(canonical_json(result.as_dict()).strip())
        return 0 if result.status == STATUS_COMPLETED else 1

    try:
        config = _build_config(args)
        candidates = _select_candidates(args)
        config.validate(candidates)
    except (ValueError, TypeError) as exc:
        print(f"invalid benchmark configuration: {exc}", file=sys.stderr)
        return 2

    if args.validate_only:
        print(canonical_json(config.as_dict()).strip())
        return 0

    results, summaries = run_all(
        config,
        candidates,
        group_id=group_id,
        process_runner=process_runner,
        root=config.root,
    )
    print(
        canonical_json({"summaries": [item.as_dict() for item in summaries]}).strip()
    )
    return 1 if any(item.status == STATUS_FAILED for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
