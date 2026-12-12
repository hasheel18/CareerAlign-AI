"""Immutable execution record models for Phase 2 LLM evaluation."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

from .cases import EvaluationDataset, NormalizedCase
from .config import ModelConfig, Provider
from .errors import (
    ErrorCategory,
    ErrorInfo,
    ModelInvocationError,
    _RETRYABLE,
    _SAFE_MESSAGES,
)
from .response import AdapterResponse
from .structured import StructuredResult, StructuredStatus

RECORD_SCHEMA_VERSION = 1
HARNESS_VERSION = "phase2-llm-v1"

_PREPARATION_MESSAGES = {
    "configuration": "Execution configuration is invalid.",
    "schema": "Dataset or response schema validation failed.",
    "message_preparation": "Message preparation failed.",
}
_PROVIDER_CATEGORIES = frozenset(category.value for category in ErrorCategory)


class ExecutionStatus(str, Enum):
    """Status of one evaluation execution."""

    COMPLETED = "COMPLETED"
    PROVIDER_FAILED = "PROVIDER_FAILED"
    PREPARATION_FAILED = "PREPARATION_FAILED"


class PreparationErrorCategory(str, Enum):
    """Sanitized categories for failures before provider invocation."""

    CONFIGURATION = "configuration"
    SCHEMA = "schema"
    MESSAGE_PREPARATION = "message_preparation"


_PREPARATION_CATEGORIES = frozenset(
    category.value for category in PreparationErrorCategory
)
_ALLOWED_ERROR_CATEGORIES = _PROVIDER_CATEGORIES | _PREPARATION_CATEGORIES
_PROVIDER_METADATA_KEYS = frozenset({"retry_after_seconds"})
_SAFE_EXCEPTION_TYPE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_json_like(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool)):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, Mapping):
        return all(isinstance(key, str) and _is_json_like(item) for key, item in value.items())
    if isinstance(value, list):
        return all(_is_json_like(item) for item in value)
    return False


def _copy_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(dict(value))


def _validate_provider_metadata(metadata: Mapping[str, Any]) -> None:
    for key, value in metadata.items():
        if not isinstance(key, str) or key not in _PROVIDER_METADATA_KEYS:
            raise ValueError("unsafe provider error metadata key")
        if not _finite_number(value) or value < 0:
            raise ValueError("unsafe provider error metadata value")


def _is_utc_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value.endswith("Z"):
        return False
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        return False
    return parsed.utcoffset() == timedelta(0)


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def make_repetition_id(case_id: str, repetition_index: int) -> str:
    """Return a deterministic, human-readable repetition identifier."""
    if not _non_empty_string(case_id):
        raise ValueError("case_id must be a non-empty string")
    if not (
        isinstance(repetition_index, int)
        and not isinstance(repetition_index, bool)
        and repetition_index >= 1
    ):
        raise ValueError("repetition_index must be a positive integer")
    return f"{case_id}#r{repetition_index:03d}"


@dataclass(frozen=True)
class EffectiveModelConfig:
    """Provider-neutral model settings without secret values."""

    api_key_env: str
    timeout_seconds: float
    temperature: float | None

    def __post_init__(self) -> None:
        if not _non_empty_string(self.api_key_env):
            raise ValueError("api_key_env must be a non-empty string")
        if not _finite_number(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a finite positive number")
        if self.temperature is not None and not _finite_number(self.temperature):
            raise ValueError("temperature must be finite when provided")


@dataclass(frozen=True)
class ErrorRecord:
    """Sanitized error information safe for persisted records."""

    category: str
    message: str
    exception_type: str
    status_code: int | None
    retryable: bool
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.category not in _ALLOWED_ERROR_CATEGORIES:
            raise ValueError("unsupported error category")
        if not _non_empty_string(self.message):
            raise ValueError("error message must be non-empty")
        if not _non_empty_string(self.exception_type):
            raise ValueError("exception_type must be non-empty")
        if not _SAFE_EXCEPTION_TYPE.fullmatch(self.exception_type):
            raise ValueError("unsafe exception_type")
        if self.status_code is not None and not (
            isinstance(self.status_code, int) and not isinstance(self.status_code, bool)
        ):
            raise ValueError("status_code must be an integer or None")
        if not isinstance(self.retryable, bool):
            raise ValueError("retryable must be a boolean")
        if not isinstance(self.metadata, Mapping) or not _is_json_like(self.metadata):
            raise ValueError("error metadata must be a JSON-compatible mapping")

        if self.category in _PROVIDER_CATEGORIES:
            provider_category = ErrorCategory(self.category)
            if self.message != _SAFE_MESSAGES[provider_category]:
                raise ValueError("provider error message is not sanitized")
            if self.retryable != (provider_category in _RETRYABLE):
                raise ValueError("provider error retryability is inconsistent")
            _validate_provider_metadata(self.metadata)
        elif self.category in _PREPARATION_CATEGORIES:
            if self.message != _PREPARATION_MESSAGES[self.category]:
                raise ValueError("preparation error message is not sanitized")
            if self.exception_type != "PreparationError":
                raise ValueError("preparation error exception_type is not sanitized")
            if self.retryable is not False:
                raise ValueError("preparation errors are not retryable")
            if self.status_code is not None or self.metadata:
                raise ValueError("preparation errors cannot carry status or metadata")

        object.__setattr__(self, "metadata", _copy_mapping(self.metadata))


@dataclass(frozen=True)
class StructuredRecord:
    """Structured-output outcome without the nested AdapterResponse."""

    status: StructuredStatus
    value: Any | None = None
    error: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, StructuredStatus):
            raise ValueError("status must be a StructuredStatus")

        if self.status is StructuredStatus.VALID:
            if self.value is None:
                raise ValueError("VALID structured result requires a value")
            if not _is_json_like(self.value):
                raise ValueError("structured value must be JSON-compatible")
            if self.error is not None or self.reason is not None:
                raise ValueError("VALID structured result cannot carry error or reason")
            object.__setattr__(self, "value", copy.deepcopy(self.value))
            return

        if self.value is not None:
            raise ValueError("invalid structured result cannot carry a parsed value")
        if not _non_empty_string(self.reason):
            raise ValueError("invalid structured result requires a reason")


def config_fingerprint(
    provider: Provider,
    model_id: str,
    effective_config: EffectiveModelConfig,
) -> str:
    """Return a deterministic fingerprint of non-secret model configuration."""
    if not isinstance(provider, Provider):
        raise ValueError("provider must be a Provider")
    if not _non_empty_string(model_id):
        raise ValueError("model_id must be a non-empty string")
    if not isinstance(effective_config, EffectiveModelConfig):
        raise ValueError("effective_config must be an EffectiveModelConfig")

    payload = {
        "provider": provider.value,
        "model_id": model_id,
        "api_key_env": effective_config.api_key_env,
        "timeout_seconds": effective_config.timeout_seconds,
        "temperature": effective_config.temperature,
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"cfg-{digest}"


def make_execution_id(
    run_id: str,
    provider: Provider,
    model_id: str,
    config_fingerprint_value: str,
    case_id: str,
    repetition_index: int,
) -> str:
    """Return a deterministic, filesystem-safe execution identifier."""
    if not isinstance(provider, Provider):
        raise ValueError("provider must be a Provider")
    for name, value in (
        ("run_id", run_id),
        ("model_id", model_id),
        ("config_fingerprint_value", config_fingerprint_value),
        ("case_id", case_id),
    ):
        if not _non_empty_string(value):
            raise ValueError(f"{name} must be a non-empty string")
    if not (
        isinstance(repetition_index, int)
        and not isinstance(repetition_index, bool)
        and repetition_index >= 1
    ):
        raise ValueError("repetition_index must be a positive integer")

    payload = [
        run_id,
        provider.value,
        model_id,
        config_fingerprint_value,
        case_id,
        f"{repetition_index:03d}",
    ]
    canonical = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"exec-{digest}"


@dataclass(frozen=True)
class ExecutionRecord:
    """One immutable, provider-neutral evaluation execution."""

    schema_version: int
    run_id: str
    execution_id: str
    dataset_id: str
    dataset_version: int
    case_id: str
    category: str
    repetition_index: int
    provider: Provider
    model_id: str
    status: ExecutionStatus
    attempts: int
    retried: bool
    timestamp: str
    latency_seconds: float | None
    usage: Mapping[str, Any] | None
    effective_config: EffectiveModelConfig
    config_fingerprint: str
    response: AdapterResponse | None = None
    structured: StructuredRecord | None = None
    error: ErrorRecord | None = None

    def __post_init__(self) -> None:
        self._validate_common_fields()
        self._validate_identity()
        self._validate_status_state()
        if self.usage is not None:
            object.__setattr__(self, "usage", _copy_mapping(self.usage))

    def _validate_common_fields(self) -> None:
        if self.schema_version != RECORD_SCHEMA_VERSION:
            raise ValueError("unsupported record schema version")
        for name in (
            "run_id",
            "execution_id",
            "dataset_id",
            "case_id",
            "category",
            "model_id",
            "config_fingerprint",
        ):
            if not _non_empty_string(getattr(self, name)):
                raise ValueError(f"{name} must be a non-empty string")
        if not (
            isinstance(self.dataset_version, int)
            and not isinstance(self.dataset_version, bool)
            and self.dataset_version >= 1
        ):
            raise ValueError("dataset_version must be a positive integer")
        if not (
            isinstance(self.repetition_index, int)
            and not isinstance(self.repetition_index, bool)
            and self.repetition_index >= 1
        ):
            raise ValueError("repetition_index must be a positive integer")
        if not isinstance(self.provider, Provider):
            raise ValueError("provider must be a Provider")
        if not isinstance(self.status, ExecutionStatus):
            raise ValueError("status must be an ExecutionStatus")
        if not (
            isinstance(self.attempts, int)
            and not isinstance(self.attempts, bool)
            and self.attempts >= 0
        ):
            raise ValueError("attempts must be a non-negative integer")
        if not isinstance(self.retried, bool):
            raise ValueError("retried must be a boolean")
        if self.retried != (self.attempts > 1):
            raise ValueError("retried must match attempts")
        if not _is_utc_timestamp(self.timestamp):
            raise ValueError("timestamp must be UTC ISO-8601 with a Z suffix")
        if self.latency_seconds is not None and (
            not _finite_number(self.latency_seconds) or self.latency_seconds < 0
        ):
            raise ValueError("latency_seconds must be finite and non-negative")
        if self.usage is not None and (
            not isinstance(self.usage, Mapping) or not _is_json_like(self.usage)
        ):
            raise ValueError("usage must be a JSON-compatible mapping or None")
        if not isinstance(self.effective_config, EffectiveModelConfig):
            raise ValueError("effective_config must be an EffectiveModelConfig")

    def _validate_identity(self) -> None:
        expected = make_execution_id(
            self.run_id,
            self.provider,
            self.model_id,
            self.config_fingerprint,
            self.case_id,
            self.repetition_index,
        )
        if self.execution_id != expected:
            raise ValueError("execution_id does not match identity fields")

    def _validate_status_state(self) -> None:
        if self.status is ExecutionStatus.COMPLETED:
            if self.response is None:
                raise ValueError("COMPLETED record requires a response")
            if self.error is not None:
                raise ValueError("COMPLETED record cannot carry an error")
            if self.structured is not None and self.category != "Structured output":
                raise ValueError("structured result requires Structured output category")
            if self.response.provider is not self.provider:
                raise ValueError("provider projection does not match response")
            if self.response.model_id != self.model_id:
                raise ValueError("model_id projection does not match response")
            if self.response.attempts != self.attempts:
                raise ValueError("attempts projection does not match response")
            if self.response.latency_seconds != self.latency_seconds:
                raise ValueError("latency projection does not match response")
            if dict(self.response.usage or {}) != dict(self.usage or {}):
                raise ValueError("usage projection does not match response")
            return

        if self.response is not None:
            raise ValueError(f"{self.status.value} record cannot carry a response")
        if self.structured is not None:
            raise ValueError(f"{self.status.value} record cannot carry a structured result")
        if self.error is None:
            raise ValueError(f"{self.status.value} record requires an error")
        if self.usage is not None:
            raise ValueError(f"{self.status.value} record cannot carry usage")

        if self.status is ExecutionStatus.PROVIDER_FAILED:
            if self.attempts < 1:
                raise ValueError("PROVIDER_FAILED record requires attempts >= 1")
            if self.latency_seconds is None:
                raise ValueError("PROVIDER_FAILED record requires failure latency")
            if self.error.category not in _PROVIDER_CATEGORIES:
                raise ValueError("PROVIDER_FAILED record requires a provider error category")
            return

        if self.status is ExecutionStatus.PREPARATION_FAILED:
            if self.attempts != 0:
                raise ValueError("PREPARATION_FAILED record requires attempts == 0")
            if self.latency_seconds is not None:
                raise ValueError("PREPARATION_FAILED record cannot carry provider latency")
            if self.error.category not in _PREPARATION_CATEGORIES:
                raise ValueError("unsupported preparation error category")
            if self.error.message != _PREPARATION_MESSAGES[self.error.category]:
                raise ValueError("preparation error message is not the fixed message")
            if self.error.exception_type != "PreparationError":
                raise ValueError("preparation error exception_type must be PreparationError")
            if self.error.retryable is not False:
                raise ValueError("preparation errors are not retryable")
            if self.error.status_code is not None or self.error.metadata:
                raise ValueError("preparation errors cannot carry status or metadata")


def error_record_from_info(info: ErrorInfo) -> ErrorRecord:
    """Convert sanitized ErrorInfo into a persisted ErrorRecord."""
    if not isinstance(info, ErrorInfo):
        raise ValueError("info must be an ErrorInfo")
    return ErrorRecord(
        category=info.category.value,
        message=info.message,
        exception_type=info.exception_type,
        status_code=info.status_code,
        retryable=info.retryable,
        metadata=info.metadata,
    )


def _effective_config_from_model(config: ModelConfig) -> EffectiveModelConfig:
    if not isinstance(config, ModelConfig):
        raise ValueError("config must be a ModelConfig")
    return EffectiveModelConfig(
        api_key_env=config.api_key_env,
        timeout_seconds=config.timeout_seconds,
        temperature=config.temperature,
    )


def _timestamp_value(timestamp: str | None) -> str:
    return timestamp if timestamp is not None else _utc_now()


def _common_record_fields(
    run_id: str,
    dataset: EvaluationDataset,
    case: NormalizedCase,
    config: ModelConfig,
    repetition_index: int,
    timestamp: str | None,
) -> dict[str, Any]:
    if not isinstance(dataset, EvaluationDataset):
        raise ValueError("dataset must be an EvaluationDataset")
    if not isinstance(case, NormalizedCase):
        raise ValueError("case must be a NormalizedCase")
    if case not in dataset.cases:
        raise ValueError("case does not belong to dataset")

    effective_config = _effective_config_from_model(config)
    fingerprint = config_fingerprint(config.provider, config.model_id, effective_config)
    record_timestamp = _timestamp_value(timestamp)
    return {
        "run_id": run_id,
        "dataset_id": dataset.dataset_id,
        "dataset_version": dataset.version,
        "case_id": case.case_id,
        "category": case.category,
        "repetition_index": repetition_index,
        "provider": config.provider,
        "model_id": config.model_id,
        "effective_config": effective_config,
        "config_fingerprint": fingerprint,
        "execution_id": make_execution_id(
            run_id,
            config.provider,
            config.model_id,
            fingerprint,
            case.case_id,
            repetition_index,
        ),
        "timestamp": record_timestamp,
        "schema_version": RECORD_SCHEMA_VERSION,
    }


def completed_record(
    *,
    run_id: str,
    dataset: EvaluationDataset,
    case: NormalizedCase,
    config: ModelConfig,
    repetition_index: int,
    response: AdapterResponse,
    structured_result: StructuredResult | None = None,
    timestamp: str | None = None,
) -> ExecutionRecord:
    """Build a COMPLETED record from a normalized response."""
    if not isinstance(response, AdapterResponse):
        raise ValueError("response must be an AdapterResponse")
    if structured_result is not None:
        if not isinstance(structured_result, StructuredResult):
            raise ValueError("structured_result must be a StructuredResult")
        if structured_result.response is not response:
            raise ValueError("structured_result.response must be the supplied response")
        structured = StructuredRecord(
            status=structured_result.status,
            value=structured_result.value,
            error=structured_result.error,
            reason=structured_result.reason,
        )
    else:
        structured = None

    return ExecutionRecord(
        **_common_record_fields(
            run_id, dataset, case, config, repetition_index, timestamp
        ),
        status=ExecutionStatus.COMPLETED,
        attempts=response.attempts,
        retried=response.attempts > 1,
        latency_seconds=response.latency_seconds,
        usage=dict(response.usage) if response.usage is not None else None,
        response=response,
        structured=structured,
        error=None,
    )


def provider_failed_record(
    *,
    run_id: str,
    dataset: EvaluationDataset,
    case: NormalizedCase,
    config: ModelConfig,
    repetition_index: int,
    error: ModelInvocationError,
    timestamp: str | None = None,
) -> ExecutionRecord:
    """Build a PROVIDER_FAILED record from a sanitized invocation error."""
    if not isinstance(error, ModelInvocationError):
        raise ValueError("error must be a ModelInvocationError")
    if error.latency_seconds is None or not _finite_number(error.latency_seconds):
        raise ValueError("provider failure requires finite failure latency")
    if error.latency_seconds < 0:
        raise ValueError("failure latency cannot be negative")

    return ExecutionRecord(
        **_common_record_fields(
            run_id, dataset, case, config, repetition_index, timestamp
        ),
        status=ExecutionStatus.PROVIDER_FAILED,
        attempts=error.attempts,
        retried=error.attempts > 1,
        latency_seconds=error.latency_seconds,
        usage=None,
        response=None,
        structured=None,
        error=error_record_from_info(error.info),
    )


def preparation_failed_record(
    *,
    run_id: str,
    dataset: EvaluationDataset,
    case: NormalizedCase,
    config: ModelConfig,
    repetition_index: int,
    category: PreparationErrorCategory,
    timestamp: str | None = None,
) -> ExecutionRecord:
    """Build a PREPARATION_FAILED record with a fixed sanitized message."""
    if not isinstance(category, PreparationErrorCategory):
        raise ValueError("category must be a PreparationErrorCategory")

    return ExecutionRecord(
        **_common_record_fields(
            run_id, dataset, case, config, repetition_index, timestamp
        ),
        status=ExecutionStatus.PREPARATION_FAILED,
        attempts=0,
        retried=False,
        latency_seconds=None,
        usage=None,
        response=None,
        structured=None,
        error=ErrorRecord(
            category=category.value,
            message=_PREPARATION_MESSAGES[category.value],
            exception_type="PreparationError",
            status_code=None,
            retryable=False,
            metadata={},
        ),
    )
