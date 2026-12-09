"""Persistent storage for Phase 2 LLM evaluation runs.

Each run owns one directory containing an immutable configuration manifest and
an append-only JSONL file of execution records. All record bytes come from the
existing sanitized serializer; this module never builds its own record format.

The store is single-writer by design: one process appends to a run directory at
a time, and only one live RunStore instance may own a directory in that process.
Threads are serialized with a lock and a module-level registry enforces single
ownership. Cross-process locking is deliberately out of scope.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import secrets
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .cases import EvaluationDataset
from .config import PROJECT_ROOT, ModelConfig
from .manifest import fingerprint_dataset, fingerprint_run
from .records import (
    HARNESS_VERSION,
    RECORD_SCHEMA_VERSION,
    EffectiveModelConfig,
    ExecutionRecord,
    ExecutionStatus,
    config_fingerprint,
)
from .serialization import canonical_json_text, record_to_json_text

STORAGE_SCHEMA_VERSION = 1

MANIFEST_FILENAME = "manifest.json"
EXECUTIONS_FILENAME = "executions.jsonl"

_RUN_ID_RE = re.compile(r"run-\d{8}T\d{6}Z-[0-9a-f]{8}-[0-9a-f]{6}")
_RUN_FINGERPRINT_RE = re.compile(r"run-[0-9a-f]{64}")
_DATASET_FINGERPRINT_RE = re.compile(r"ds-[0-9a-f]{64}")
_COMPACT_TIMESTAMP_RE = re.compile(r"\d{8}T\d{6}Z")
_SUFFIX_RE = re.compile(r"[0-9a-f]{6}")
_SHORT_FINGERPRINT_LENGTH = 8

_REQUIRED_RECORD_FIELDS = frozenset(
    {
        "schema_version",
        "run_id",
        "execution_id",
        "dataset_id",
        "dataset_version",
        "case_id",
        "repetition_index",
        "provider",
        "model_id",
        "config_fingerprint",
        "status",
        "attempts",
        "retried",
        "timestamp",
    }
)
_STATUS_VALUES = frozenset(status.value for status in ExecutionStatus)

# At most one live store may own a run directory inside this process. The keys
# are resolved paths so two spellings of the same directory share one entry.
_REGISTRY_LOCK = threading.Lock()
_RUN_REGISTRY: dict[Path, RunStore] = {}


class StorageError(Exception):
    """Base class for storage failures with sanitized messages."""


class ConflictingExecutionError(StorageError):
    """An execution ID is already stored with different canonical content."""


class UnsupportedSchemaError(StorageError):
    """A record or manifest uses an unsupported schema version."""


class InvalidRecordError(StorageError):
    """A complete JSONL line is malformed or missing required fields."""


class IncompleteRecordError(StorageError):
    """A JSONL file ends with a record that has no terminating newline."""


@dataclass(frozen=True)
class RecoveryInfo:
    """Sanitized description of trailing data repaired during recovery."""

    truncated_bytes: int
    line_number: int
    reason: str

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe projection without any recovered content."""
        return {
            "truncated_bytes": self.truncated_bytes,
            "line_number": self.line_number,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class _ScanResult:
    records: tuple[dict[str, Any], ...]
    digests: tuple[str, ...]
    incomplete: RecoveryInfo | None
    valid_end: int


def _compact_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _iso_utc() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _restrict_permissions(path: Path) -> None:
    """Apply owner-only permissions where the platform supports them."""
    try:
        path.chmod(0o600)
    except (OSError, NotImplementedError):
        pass


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def default_storage_root() -> Path:
    """Return the default directory that contains per-run directories."""
    return PROJECT_ROOT / "runtime" / "llm_evaluation" / "runs"


def _resolve_root(root: Path | None) -> Path:
    if root is None:
        return default_storage_root()
    if not isinstance(root, Path):
        raise TypeError("root must be a Path")
    return root


def make_run_id(
    run_fingerprint: str,
    *,
    timestamp: str | None = None,
    suffix: str | None = None,
) -> str:
    """Return a unique, filesystem-safe identifier for one evaluation run.

    The fingerprint identifies configuration only, so a random suffix keeps
    two identical runs started in the same second distinct.
    """
    if not isinstance(run_fingerprint, str) or not _RUN_FINGERPRINT_RE.fullmatch(
        run_fingerprint
    ):
        raise ValueError("run_fingerprint must be a canonical run fingerprint")

    value = _compact_utc() if timestamp is None else timestamp
    if not isinstance(value, str) or not _COMPACT_TIMESTAMP_RE.fullmatch(value):
        raise ValueError("timestamp must be a compact UTC timestamp")

    random_suffix = secrets.token_hex(3) if suffix is None else suffix
    if not isinstance(random_suffix, str) or not _SUFFIX_RE.fullmatch(random_suffix):
        raise ValueError("suffix must be six lowercase hexadecimal characters")

    short_fingerprint = run_fingerprint[4 : 4 + _SHORT_FINGERPRINT_LENGTH]
    return f"run-{value}-{short_fingerprint}-{random_suffix}"


def validate_run_id(run_id: str) -> str:
    """Validate a run ID before it is used as a filesystem path component."""
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError("invalid run id")
    return run_id


def _model_payload(models: Sequence[ModelConfig]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for model in models:
        if not isinstance(model, ModelConfig):
            raise ValueError("models must contain ModelConfig entries")
        effective = EffectiveModelConfig(
            api_key_env=model.api_key_env,
            timeout_seconds=model.timeout_seconds,
            temperature=model.temperature,
        )
        payload.append(
            {
                "provider": model.provider.value,
                "model_id": model.model_id,
                "api_key_env": model.api_key_env,
                "timeout_seconds": model.timeout_seconds,
                "temperature": model.temperature,
                "config_fingerprint": config_fingerprint(
                    model.provider, model.model_id, effective
                ),
            }
        )
    return payload


def build_manifest(
    *,
    run_id: str,
    dataset: EvaluationDataset,
    dataset_fingerprint: str,
    run_fingerprint: str,
    models: Sequence[ModelConfig],
) -> dict[str, Any]:
    """Return the initial, deterministic manifest for one run."""
    validate_run_id(run_id)
    if not isinstance(dataset, EvaluationDataset):
        raise ValueError("dataset must be an EvaluationDataset")
    if not isinstance(dataset_fingerprint, str) or not _DATASET_FINGERPRINT_RE.fullmatch(
        dataset_fingerprint
    ):
        raise ValueError("dataset_fingerprint must be a canonical dataset fingerprint")
    if not isinstance(run_fingerprint, str) or not _RUN_FINGERPRINT_RE.fullmatch(
        run_fingerprint
    ):
        raise ValueError("run_fingerprint must be a canonical run fingerprint")
    model_list = list(models)
    if not model_list:
        raise ValueError("models must not be empty")

    created_at = _iso_utc()
    return {
        "storage_schema_version": STORAGE_SCHEMA_VERSION,
        "run_id": run_id,
        "run_fingerprint": run_fingerprint,
        "dataset_id": dataset.dataset_id,
        "dataset_version": dataset.version,
        "dataset_fingerprint": dataset_fingerprint,
        "repetitions_per_case": dataset.repetitions_per_case,
        "models": _model_payload(model_list),
        "harness_version": HARNESS_VERSION,
        "record_schema_version": RECORD_SCHEMA_VERSION,
        "created_at": created_at,
        "updated_at": created_at,
        "expected_executions": (
            len(dataset.cases) * dataset.repetitions_per_case * len(model_list)
        ),
        "actual_executions": 0,
        "counts_by_status": {status.value: 0 for status in ExecutionStatus},
        "files": {
            "manifest": MANIFEST_FILENAME,
            "executions": EXECUTIONS_FILENAME,
        },
        "recovery": None,
    }


def write_manifest_atomic(
    path: Path,
    payload: Mapping[str, Any],
    *,
    sync: bool = True,
) -> None:
    """Write a manifest via temp file, fsync, and atomic replacement."""
    text = canonical_json_text(payload)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            if sync:
                os.fsync(handle.fileno())
        _restrict_permissions(temp_path)
        os.replace(temp_path, path)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        _unlink_quietly(temp_path)
        raise


def read_manifest(path: Path) -> dict[str, Any]:
    """Read and validate a manifest without exposing its raw content."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise StorageError("manifest file does not exist") from None
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        raise StorageError("manifest is not valid JSON") from None
    if not isinstance(payload, dict):
        raise StorageError("manifest must be a JSON object")
    version = payload.get("storage_schema_version")
    if not isinstance(version, int) or isinstance(version, bool):
        raise UnsupportedSchemaError("manifest schema version is invalid")
    if version != STORAGE_SCHEMA_VERSION:
        raise UnsupportedSchemaError("unsupported manifest schema version")
    if not isinstance(payload.get("run_id"), str):
        raise StorageError("manifest run id is invalid")
    return payload


def _validate_record_dict(payload: Any, line_number: int) -> None:
    if not isinstance(payload, dict):
        raise InvalidRecordError(f"record line {line_number} is not a JSON object")
    missing = _REQUIRED_RECORD_FIELDS - payload.keys()
    if missing:
        raise InvalidRecordError(f"record line {line_number} is missing required fields")
    version = payload["schema_version"]
    if not isinstance(version, int) or isinstance(version, bool):
        raise UnsupportedSchemaError(f"record line {line_number} has an invalid schema version")
    if version != RECORD_SCHEMA_VERSION:
        raise UnsupportedSchemaError(f"unsupported record schema version on line {line_number}")
    for name in ("run_id", "execution_id", "status"):
        if not isinstance(payload[name], str) or not payload[name]:
            raise InvalidRecordError(f"record line {line_number} has an invalid {name}")


def _scan_jsonl(path: Path) -> _ScanResult:
    """Validate complete lines and locate an incomplete trailing record."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        data = b""

    records: list[dict[str, Any]] = []
    digests: list[str] = []
    offset = 0
    line_number = 0
    incomplete: RecoveryInfo | None = None

    while offset < len(data):
        newline = data.find(b"\n", offset)
        if newline < 0:
            fragment = data[offset:]
            incomplete = RecoveryInfo(
                truncated_bytes=len(fragment),
                line_number=line_number + 1,
                reason="missing terminating newline",
            )
            break

        raw = data[offset:newline]
        line_number += 1
        offset = newline + 1
        content = raw[:-1] if raw.endswith(b"\r") else raw
        if not content.strip():
            raise InvalidRecordError(f"blank record line {line_number}")

        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            raise InvalidRecordError(f"record line {line_number} is not UTF-8") from None
        try:
            payload = json.loads(text)
        except (ValueError, TypeError):
            raise InvalidRecordError(f"record line {line_number} is not valid JSON") from None

        _validate_record_dict(payload, line_number)
        records.append(payload)
        digests.append(hashlib.sha256(content).hexdigest())

    return _ScanResult(
        records=tuple(records),
        digests=tuple(digests),
        incomplete=incomplete,
        valid_end=offset,
    )


def read_records(path: Path) -> list[dict[str, Any]]:
    """Read stored records as dictionaries; reject incomplete trailing data."""
    result = _scan_jsonl(path)
    if result.incomplete is not None:
        raise IncompleteRecordError("executions file ends with an incomplete record")
    return [copy.deepcopy(record) for record in result.records]


def _truncate_to(path: Path, size: int) -> None:
    with path.open("r+b") as handle:
        handle.truncate(size)
        handle.flush()
        os.fsync(handle.fileno())


def _reconcile(
    manifest: dict[str, Any],
    records: Sequence[dict[str, Any]],
    recovery: RecoveryInfo | None,
) -> dict[str, Any]:
    updated = copy.deepcopy(manifest)
    counts = {status.value: 0 for status in ExecutionStatus}
    for record in records:
        status = record["status"]
        if status in _STATUS_VALUES:
            counts[status] += 1
    updated["actual_executions"] = len(records)
    updated["counts_by_status"] = counts
    updated["updated_at"] = _iso_utc()
    updated["recovery"] = None if recovery is None else recovery.as_dict()
    return updated


class RunStore:
    """Append-only storage for one Phase 2 evaluation run.

    Use ``RunStore.create`` for a new run and ``RunStore.open`` for an existing
    one. Instances support the context-manager protocol.
    """

    def __init__(self, run_dir: Path, *, sync: bool = True) -> None:
        if not isinstance(run_dir, Path):
            raise TypeError("run_dir must be a Path")
        validate_run_id(run_dir.name)

        self._run_dir = run_dir
        self._manifest_path = run_dir / MANIFEST_FILENAME
        self._executions_path = run_dir / EXECUTIONS_FILENAME
        self._sync = bool(sync)
        self._lock = threading.Lock()
        self._closed = False
        self._broken = False
        self._recovery: RecoveryInfo | None = None
        self._registry_key = run_dir.resolve()

        # Claim ownership before reading files so two concurrent opens cannot
        # both build independent indexes for the same directory.
        with _REGISTRY_LOCK:
            if self._registry_key in _RUN_REGISTRY:
                raise StorageError("run directory already has an active store")
            _RUN_REGISTRY[self._registry_key] = self
        try:
            self._initialize()
        except BaseException:
            self._release_registry()
            raise

    def _initialize(self) -> None:
        self._manifest = read_manifest(self._manifest_path)
        if self._manifest["run_id"] != self._run_dir.name:
            raise StorageError("manifest run id does not match run directory")

        scan = _scan_jsonl(self._executions_path)
        self._records = list(scan.records)
        self._ids = {
            record["execution_id"]: digest
            for record, digest in zip(scan.records, scan.digests)
        }

        if scan.incomplete is not None:
            _truncate_to(self._executions_path, scan.valid_end)
            self._recovery = scan.incomplete
            self._manifest = _reconcile(self._manifest, self._records, scan.incomplete)
            write_manifest_atomic(self._manifest_path, self._manifest, sync=True)
        elif self._manifest["actual_executions"] != len(self._records):
            self._manifest = _reconcile(self._manifest, self._records, None)
            write_manifest_atomic(self._manifest_path, self._manifest, sync=self._sync)

    def _release_registry(self) -> None:
        with _REGISTRY_LOCK:
            # Identity check prevents a stale instance from releasing a newer
            # owner of the same directory.
            if _RUN_REGISTRY.get(self._registry_key) is self:
                del _RUN_REGISTRY[self._registry_key]

    @classmethod
    def create(
        cls,
        dataset: EvaluationDataset,
        models: Sequence[ModelConfig],
        *,
        root: Path | None = None,
        run_id: str | None = None,
        sync: bool = True,
    ) -> RunStore:
        """Create a new run directory with its manifest and empty JSONL file."""
        if not isinstance(dataset, EvaluationDataset):
            raise ValueError("dataset must be an EvaluationDataset")
        model_list = list(models)
        if not model_list:
            raise ValueError("models must not be empty")
        if any(not isinstance(model, ModelConfig) for model in model_list):
            raise ValueError("models must contain ModelConfig entries")

        dataset_fingerprint = fingerprint_dataset(dataset)
        run_fingerprint = fingerprint_run(dataset, model_list)
        identifier = make_run_id(run_fingerprint) if run_id is None else validate_run_id(run_id)
        run_dir = _resolve_root(root) / identifier
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            raise StorageError("run directory already exists") from None
        try:
            run_dir.chmod(0o700)
        except (OSError, NotImplementedError):
            pass

        manifest = build_manifest(
            run_id=identifier,
            dataset=dataset,
            dataset_fingerprint=dataset_fingerprint,
            run_fingerprint=run_fingerprint,
            models=model_list,
        )
        write_manifest_atomic(run_dir / MANIFEST_FILENAME, manifest, sync=sync)
        executions = run_dir / EXECUTIONS_FILENAME
        executions.touch()
        _restrict_permissions(executions)
        return cls(run_dir, sync=sync)

    @classmethod
    def open(
        cls,
        run_id: str,
        *,
        root: Path | None = None,
        sync: bool = True,
    ) -> RunStore:
        """Open an existing run directory."""
        identifier = validate_run_id(run_id)
        run_dir = _resolve_root(root) / identifier
        if not run_dir.is_dir():
            raise StorageError("run directory does not exist")
        return cls(run_dir, sync=sync)

    @property
    def run_id(self) -> str:
        return self._run_dir.name

    @property
    def run_dir(self) -> Path:
        return self._run_dir

    @property
    def manifest_path(self) -> Path:
        return self._manifest_path

    @property
    def executions_path(self) -> Path:
        return self._executions_path

    @property
    def recovery(self) -> RecoveryInfo | None:
        """Details of trailing data repaired when this store was opened."""
        return self._recovery

    def append(self, record: ExecutionRecord) -> str:
        """Append one record idempotently and return its execution ID.

        The JSONL append and the manifest update are treated as one operation.
        If either fails, the appended bytes are rolled back and all in-memory
        state stays consistent with the persisted files.
        """
        with self._lock:
            if self._closed:
                raise StorageError("run store is closed")
            if self._broken:
                raise StorageError("run store requires reopening before further appends")
            if not isinstance(record, ExecutionRecord):
                raise StorageError("record must be an ExecutionRecord")
            if record.schema_version != RECORD_SCHEMA_VERSION:
                raise UnsupportedSchemaError("unsupported record schema version")

            try:
                text = record_to_json_text(record)
            except Exception as exc:
                raise StorageError("failed to serialize execution record") from exc
            execution_id = record.execution_id
            if not isinstance(execution_id, str) or not execution_id:
                raise StorageError("record has no execution id")
            try:
                stored_record = json.loads(text)
            except (ValueError, TypeError) as exc:
                raise StorageError("serialized record is not valid JSON") from exc

            digest = hashlib.sha256(text.rstrip("\n").encode("utf-8")).hexdigest()
            known_digest = self._ids.get(execution_id)
            if known_digest is not None:
                if known_digest == digest:
                    return execution_id
                raise ConflictingExecutionError(
                    "execution id already stored with different content"
                )

            try:
                original_size = self._executions_path.stat().st_size
                manifest_before = self._manifest_path.read_bytes()
            except OSError as exc:
                raise StorageError("cannot inspect run files") from exc

            try:
                with self._executions_path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(text)
                    handle.flush()
                    if self._sync:
                        os.fsync(handle.fileno())
            except Exception as exc:
                self._rollback_append(original_size)
                raise StorageError("failed to append execution record") from exc

            updated = copy.deepcopy(self._manifest)
            updated["actual_executions"] = len(self._records) + 1
            counts = dict(updated["counts_by_status"])
            counts[record.status.value] = counts.get(record.status.value, 0) + 1
            updated["counts_by_status"] = counts
            updated["updated_at"] = _iso_utc()

            try:
                write_manifest_atomic(self._manifest_path, updated, sync=self._sync)
            except Exception as exc:
                try:
                    manifest_changed = self._manifest_path.read_bytes() != manifest_before
                except OSError:
                    manifest_changed = True
                if not manifest_changed:
                    self._rollback_append(original_size)
                    raise StorageError("failed to update manifest after append") from exc
                # Replacement already happened; rollback would create a second
                # inconsistency. Require a reopen so recovery can reconcile both
                # files from the persisted state.
                self._broken = True
                raise StorageError(
                    "manifest replacement completed with an error; reopen store to recover"
                ) from exc

            self._ids[execution_id] = digest
            self._records.append(stored_record)
            self._manifest = updated
            return execution_id

    def _rollback_append(self, original_size: int) -> None:
        """Restore the JSONL file to its pre-append size, syncing the rollback."""
        try:
            _truncate_to(self._executions_path, original_size)
        except Exception as exc:
            self._broken = True
            raise StorageError("rollback failed; reopen store to recover") from exc

    @property
    def requires_reopen(self) -> bool:
        """Whether append operations are blocked until the store is reopened."""
        return self._broken

    def records(self) -> list[dict[str, Any]]:
        """Return stored records as dictionaries without reconstructing models."""
        with self._lock:
            return copy.deepcopy(self._records)

    def summary(self) -> dict[str, Any]:
        """Return a copy of the current manifest, including execution counts."""
        with self._lock:
            return copy.deepcopy(self._manifest)

    def close(self) -> None:
        """Mark the store closed and release ownership of the run directory."""
        with self._lock:
            self._closed = True
        self._release_registry()

    def __enter__(self) -> RunStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def create_run(
    dataset: EvaluationDataset,
    models: Sequence[ModelConfig],
    *,
    root: Path | None = None,
    run_id: str | None = None,
    sync: bool = True,
) -> RunStore:
    """Convenience wrapper for ``RunStore.create`` for a future runner."""
    return RunStore.create(dataset, models, root=root, run_id=run_id, sync=sync)
