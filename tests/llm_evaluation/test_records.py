"""Offline tests for immutable execution record models."""

from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness.cases import load_dataset  # noqa: E402
from experiments.llm_evaluation.harness.config import (  # noqa: E402
    CANDIDATE_MODELS,
    ModelConfig,
    Provider,
)
from experiments.llm_evaluation.harness.errors import (  # noqa: E402
    ErrorCategory,
    ErrorInfo,
    ModelInvocationError,
)
from experiments.llm_evaluation.harness.records import (  # noqa: E402
    HARNESS_VERSION,
    RECORD_SCHEMA_VERSION,
    EffectiveModelConfig,
    ErrorRecord,
    ExecutionRecord,
    ExecutionStatus,
    PreparationErrorCategory,
    StructuredRecord,
    completed_record,
    config_fingerprint,
    error_record_from_info,
    make_execution_id,
    make_repetition_id,
    preparation_failed_record,
    provider_failed_record,
)
from experiments.llm_evaluation.harness.response import AdapterResponse  # noqa: E402
from experiments.llm_evaluation.harness.structured import (  # noqa: E402
    StructuredResult,
    StructuredStatus,
)

CONFIG = CANDIDATE_MODELS[0]
RUN_ID = "run-20261205T101500Z-8ab12cd4"
TIMESTAMP = "2026-12-05T10:15:07.482Z"
USAGE = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}


@pytest.fixture(scope="module")
def dataset() -> Any:
    return load_dataset()


def _case(dataset: Any, case_id: str = "P2-REASON-001") -> Any:
    return next(case for case in dataset.cases if case.case_id == case_id)


def _effective_config(config: ModelConfig = CONFIG) -> EffectiveModelConfig:
    return EffectiveModelConfig(
        api_key_env=config.api_key_env,
        timeout_seconds=config.timeout_seconds,
        temperature=config.temperature,
    )


def _fingerprint(config: ModelConfig = CONFIG) -> str:
    return config_fingerprint(config.provider, config.model_id, _effective_config(config))


def _response(
    *,
    attempts: int = 1,
    latency_seconds: float | None = 0.5,
    provider: Provider = CONFIG.provider,
    model_id: str = CONFIG.model_id,
) -> AdapterResponse:
    return AdapterResponse(
        provider=provider,
        model_id=model_id,
        content="ok",
        usage=dict(USAGE),
        latency_seconds=latency_seconds,
        attempts=attempts,
    )


def _provider_error(
    *,
    attempts: int = 1,
    latency_seconds: float | None = 1.0,
) -> ModelInvocationError:
    info = ErrorInfo(
        category=ErrorCategory.SERVER,
        message="The provider returned a transient server error.",
        exception_type="ProviderError",
        status_code=503,
        retryable=True,
    )
    return ModelInvocationError(
        info,
        attempts=attempts,
        latency_seconds=latency_seconds,
    )


def _provider_error_record() -> ErrorRecord:
    return error_record_from_info(_provider_error().info)


def _preparation_error(category: PreparationErrorCategory) -> ErrorRecord:
    return ErrorRecord(
        category=category.value,
        message={
            PreparationErrorCategory.CONFIGURATION: "Execution configuration is invalid.",
            PreparationErrorCategory.SCHEMA: "Dataset or response schema validation failed.",
            PreparationErrorCategory.MESSAGE_PREPARATION: "Message preparation failed.",
        }[category],
        exception_type="PreparationError",
        status_code=None,
        retryable=False,
        metadata={},
    )


def _base_kwargs(dataset: Any, repetition_index: int = 1) -> dict[str, Any]:
    case = _case(dataset)
    fingerprint = _fingerprint()
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "run_id": RUN_ID,
        "execution_id": make_execution_id(
            RUN_ID,
            CONFIG.provider,
            CONFIG.model_id,
            fingerprint,
            case.case_id,
            repetition_index,
        ),
        "dataset_id": dataset.dataset_id,
        "dataset_version": dataset.version,
        "case_id": case.case_id,
        "category": case.category,
        "repetition_index": repetition_index,
        "provider": CONFIG.provider,
        "model_id": CONFIG.model_id,
        "status": ExecutionStatus.COMPLETED,
        "attempts": 1,
        "retried": False,
        "timestamp": TIMESTAMP,
        "latency_seconds": 0.5,
        "usage": dict(USAGE),
        "effective_config": _effective_config(),
        "config_fingerprint": fingerprint,
        "response": _response(),
        "structured": None,
        "error": None,
    }


def test_constants() -> None:
    assert RECORD_SCHEMA_VERSION == 1
    assert HARNESS_VERSION == "phase2-llm-v1"


def test_completed_record_preserves_response_and_projections(dataset: Any) -> None:
    response = _response(attempts=3, latency_seconds=2.0)

    record = completed_record(
        run_id=RUN_ID,
        dataset=dataset,
        case=_case(dataset),
        config=CONFIG,
        repetition_index=1,
        response=response,
        timestamp=TIMESTAMP,
    )

    assert record.status is ExecutionStatus.COMPLETED
    assert record.response is response
    assert record.attempts == 3
    assert record.retried is True
    assert record.latency_seconds == 2.0
    assert dict(record.usage or {}) == USAGE
    assert record.error is None
    assert record.schema_version == RECORD_SCHEMA_VERSION


def test_provider_failed_record_uses_sanitized_error_and_latency(dataset: Any) -> None:
    error = _provider_error(attempts=3, latency_seconds=4.25)

    record = provider_failed_record(
        run_id=RUN_ID,
        dataset=dataset,
        case=_case(dataset),
        config=CONFIG,
        repetition_index=2,
        error=error,
        timestamp=TIMESTAMP,
    )

    assert record.status is ExecutionStatus.PROVIDER_FAILED
    assert record.attempts == 3
    assert record.retried is True
    assert record.latency_seconds == 4.25
    assert record.usage is None
    assert record.response is None
    assert record.structured is None
    assert record.error is not None
    assert record.error.category == ErrorCategory.SERVER.value
    assert record.error.exception_type == "ProviderError"


@pytest.mark.parametrize(
    ("category", "message"),
    [
        (
            PreparationErrorCategory.CONFIGURATION,
            "Execution configuration is invalid.",
        ),
        (
            PreparationErrorCategory.SCHEMA,
            "Dataset or response schema validation failed.",
        ),
        (
            PreparationErrorCategory.MESSAGE_PREPARATION,
            "Message preparation failed.",
        ),
    ],
)
def test_preparation_failed_record_fixed_messages(
    dataset: Any,
    category: PreparationErrorCategory,
    message: str,
) -> None:
    record = preparation_failed_record(
        run_id=RUN_ID,
        dataset=dataset,
        case=_case(dataset),
        config=CONFIG,
        repetition_index=3,
        category=category,
        timestamp=TIMESTAMP,
    )

    assert record.status is ExecutionStatus.PREPARATION_FAILED
    assert record.attempts == 0
    assert record.retried is False
    assert record.latency_seconds is None
    assert record.usage is None
    assert record.response is None
    assert record.structured is None
    assert record.error is not None
    assert record.error.category == category.value
    assert record.error.message == message
    assert record.error.exception_type == "PreparationError"
    assert record.error.retryable is False
    assert record.error.status_code is None
    assert record.error.metadata == {}


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"response": None}, "COMPLETED record requires a response"),
        (
            {"error": _provider_error_record()},
            "COMPLETED record cannot carry an error",
        ),
        (
            {"response": _response(provider=Provider.GROQ)},
            "provider projection",
        ),
        (
            {
                "status": ExecutionStatus.PROVIDER_FAILED,
                "response": None,
                "error": _provider_error_record(),
                "latency_seconds": None,
                "usage": None,
            },
            "PROVIDER_FAILED record requires failure latency",
        ),
        (
            {
                "status": ExecutionStatus.PROVIDER_FAILED,
                "response": None,
                "error": _provider_error_record(),
                "latency_seconds": 1.0,
                "usage": None,
                "attempts": 0,
                "retried": False,
            },
            "PROVIDER_FAILED record requires attempts",
        ),
        (
            {
                "status": ExecutionStatus.PREPARATION_FAILED,
                "error": _preparation_error(PreparationErrorCategory.SCHEMA),
                "attempts": 0,
                "retried": False,
                "latency_seconds": None,
                "usage": None,
            },
            "PREPARATION_FAILED record cannot carry a response",
        ),
        (
            {
                "status": ExecutionStatus.PREPARATION_FAILED,
                "response": None,
                "error": _preparation_error(PreparationErrorCategory.SCHEMA),
                "retried": False,
                "latency_seconds": None,
                "usage": None,
            },
            "PREPARATION_FAILED record requires attempts",
        ),
        (
            {
                "status": ExecutionStatus.PREPARATION_FAILED,
                "response": None,
                "error": _preparation_error(PreparationErrorCategory.SCHEMA),
                "attempts": 0,
                "retried": False,
                "latency_seconds": 0.5,
                "usage": None,
            },
            "PREPARATION_FAILED record cannot carry provider latency",
        ),
        ({"retried": True}, "retried must match attempts"),
        ({"execution_id": "exec-wrong"}, "execution_id does not match"),
        ({"timestamp": "2026-12-05T10:15:07"}, "timestamp must be UTC"),
        ({"timestamp": "2026-12-05T10:15:07+00:00"}, "timestamp must be UTC"),
        ({"schema_version": 2}, "unsupported record schema version"),
        ({"latency_seconds": -0.1}, "finite and non-negative"),
        ({"usage": None}, "usage projection does not match"),
    ],
)
def test_invalid_state_combinations(
    dataset: Any,
    overrides: dict[str, Any],
    match: str,
) -> None:
    kwargs = _base_kwargs(dataset)
    kwargs.update(overrides)
    with pytest.raises(ValueError, match=match):
        ExecutionRecord(**kwargs)


def test_preparation_error_message_must_be_fixed() -> None:
    error = _preparation_error(PreparationErrorCategory.SCHEMA)
    with pytest.raises(ValueError, match="preparation error message is not sanitized"):
        ErrorRecord(
            category=error.category,
            message="arbitrary raw message",
            exception_type=error.exception_type,
            status_code=error.status_code,
            retryable=error.retryable,
            metadata=error.metadata,
        )


def test_structured_result_success_is_deep_copied(dataset: Any) -> None:
    response = _response()
    value = {"nested": {"status": "ok"}}
    structured_result = StructuredResult(
        status=StructuredStatus.VALID,
        response=response,
        value=value,
    )

    record = completed_record(
        run_id=RUN_ID,
        dataset=dataset,
        case=_case(dataset, "P2-STRUCTURED-001"),
        config=CONFIG,
        repetition_index=1,
        response=response,
        structured_result=structured_result,
        timestamp=TIMESTAMP,
    )

    assert record.structured is not None
    assert record.structured.status is StructuredStatus.VALID
    assert record.structured.value == value
    value["nested"]["status"] = "changed"
    assert record.structured.value == {"nested": {"status": "ok"}}


def test_structured_result_invalid_state_is_preserved(dataset: Any) -> None:
    response = _response()
    structured_result = StructuredResult(
        status=StructuredStatus.SCHEMA_VIOLATION,
        response=response,
        reason="type_mismatch",
    )

    record = completed_record(
        run_id=RUN_ID,
        dataset=dataset,
        case=_case(dataset, "P2-STRUCTURED-001"),
        config=CONFIG,
        repetition_index=1,
        response=response,
        structured_result=structured_result,
        timestamp=TIMESTAMP,
    )

    assert record.structured is not None
    assert record.structured.status is StructuredStatus.SCHEMA_VIOLATION
    assert record.structured.value is None
    assert record.structured.reason == "type_mismatch"


def test_structured_result_must_match_response(dataset: Any) -> None:
    response = _response()
    other_response = _response()
    structured_result = StructuredResult(
        status=StructuredStatus.VALID,
        response=other_response,
        value={"ok": True},
    )
    with pytest.raises(ValueError, match="structured_result.response"):
        completed_record(
            run_id=RUN_ID,
            dataset=dataset,
            case=_case(dataset),
            config=CONFIG,
            repetition_index=1,
            response=response,
            structured_result=structured_result,
            timestamp=TIMESTAMP,
        )


@pytest.mark.parametrize(
    ("status", "value", "reason", "error"),
    [
        (StructuredStatus.VALID, None, None, None),
        (StructuredStatus.VALID, {"ok": True}, "reason", None),
        (StructuredStatus.SCHEMA_VIOLATION, {"ok": True}, "type_mismatch", None),
        (StructuredStatus.SCHEMA_VIOLATION, None, None, None),
    ],
)
def test_structured_record_rejects_invalid_states(
    status: StructuredStatus,
    value: Any,
    reason: str | None,
    error: str | None,
) -> None:
    with pytest.raises(ValueError):
        StructuredRecord(status=status, value=value, error=error, reason=reason)


def test_error_record_from_info_copies_metadata() -> None:
    metadata = {"retry_after_seconds": 2.0}
    info = ErrorInfo(
        category=ErrorCategory.RATE_LIMIT,
        message="The provider rate limit was reached.",
        exception_type="RateError",
        status_code=429,
        retryable=True,
        metadata=metadata,
    )

    record = error_record_from_info(info)
    metadata["retry_after_seconds"] = 99.0

    assert record.category == ErrorCategory.RATE_LIMIT.value
    assert record.status_code == 429
    assert record.metadata == {"retry_after_seconds": 2.0}


def test_error_record_rejects_unknown_category() -> None:
    with pytest.raises(ValueError, match="unsupported error category"):
        ErrorRecord(
            category="not_a_category",
            message="message",
            exception_type="Error",
            status_code=None,
            retryable=False,
            metadata={},
        )


def test_execution_id_is_deterministic_and_identity_sensitive() -> None:
    fingerprint = _fingerprint()
    base = (RUN_ID, CONFIG.provider, CONFIG.model_id, fingerprint, "P2-REASON-001", 1)
    assert make_execution_id(*base) == make_execution_id(*base)

    changed = [
        ("different-run", CONFIG.provider, CONFIG.model_id, fingerprint, "P2-REASON-001", 1),
        (RUN_ID, Provider.GROQ, CONFIG.model_id, fingerprint, "P2-REASON-001", 1),
        (RUN_ID, CONFIG.provider, "other-model", fingerprint, "P2-REASON-001", 1),
        (RUN_ID, CONFIG.provider, CONFIG.model_id, "cfg-different", "P2-REASON-001", 1),
        (RUN_ID, CONFIG.provider, CONFIG.model_id, fingerprint, "P2-REASON-002", 1),
        (RUN_ID, CONFIG.provider, CONFIG.model_id, fingerprint, "P2-REASON-001", 2),
    ]
    original = make_execution_id(*base)
    assert all(make_execution_id(*values) != original for values in changed)


def test_repetition_id_is_deterministic() -> None:
    assert make_repetition_id("P2-REASON-001", 1) == "P2-REASON-001#r001"
    assert make_repetition_id("P2-REASON-001", 12) == "P2-REASON-001#r012"


def test_config_fingerprint_is_deterministic_and_sensitive() -> None:
    effective = _effective_config()
    base = config_fingerprint(CONFIG.provider, CONFIG.model_id, effective)
    assert base == config_fingerprint(CONFIG.provider, CONFIG.model_id, _effective_config())

    changed = [
        config_fingerprint(Provider.GROQ, CONFIG.model_id, effective),
        config_fingerprint(CONFIG.provider, "other-model", effective),
        config_fingerprint(
            CONFIG.provider,
            CONFIG.model_id,
            EffectiveModelConfig("GOOGLE_API_KEY", 60.0, None),
        ),
        config_fingerprint(
            CONFIG.provider,
            CONFIG.model_id,
            EffectiveModelConfig("GOOGLE_API_KEY", 30.0, 0.5),
        ),
        config_fingerprint(
            CONFIG.provider,
            CONFIG.model_id,
            EffectiveModelConfig("OTHER_ENV", 30.0, None),
        ),
    ]
    assert all(candidate != base for candidate in changed)


def test_config_fingerprint_excludes_secret_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    effective = _effective_config()
    before = config_fingerprint(CONFIG.provider, CONFIG.model_id, effective)
    monkeypatch.setenv("GOOGLE_API_KEY", "SECRET_VALUE")
    after = config_fingerprint(CONFIG.provider, CONFIG.model_id, effective)

    assert before == after
    assert "SECRET_VALUE" not in after


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_effective_config_rejects_non_finite_numbers(bad_value: float) -> None:
    with pytest.raises(ValueError):
        EffectiveModelConfig("GOOGLE_API_KEY", bad_value, None)
    with pytest.raises(ValueError):
        EffectiveModelConfig("GOOGLE_API_KEY", 30.0, bad_value)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_execution_record_rejects_non_finite_latency(
    dataset: Any, bad_value: float
) -> None:
    kwargs = _base_kwargs(dataset)
    kwargs["latency_seconds"] = bad_value
    with pytest.raises(ValueError, match="finite and non-negative"):
        ExecutionRecord(**kwargs)


def test_usage_mapping_is_defensively_copied(dataset: Any) -> None:
    usage = dict(USAGE)
    response = AdapterResponse(
        provider=CONFIG.provider,
        model_id=CONFIG.model_id,
        content="ok",
        usage=usage,
        latency_seconds=0.5,
        attempts=1,
    )
    record = completed_record(
        run_id=RUN_ID,
        dataset=dataset,
        case=_case(dataset),
        config=CONFIG,
        repetition_index=1,
        response=response,
        timestamp=TIMESTAMP,
    )

    usage["total_tokens"] = 999
    assert record.usage is not None
    assert record.usage["total_tokens"] == 5


@pytest.mark.parametrize(
    ("factory", "field"),
    [
        (lambda: _effective_config(), "api_key_env"),
        (lambda: _provider_error_record(), "category"),
        (lambda: StructuredRecord(status=StructuredStatus.VALID, value={"ok": True}), "status"),
        (lambda: ExecutionRecord(**_base_kwargs(_load_dataset_once())), "run_id"),
    ],
)
def test_dataclasses_are_frozen(factory: Any, field: str) -> None:
    instance = factory()
    with pytest.raises(FrozenInstanceError):
        setattr(instance, field, "changed")


def _load_dataset_once() -> Any:
    return load_dataset()


def test_builder_generates_utc_timestamp(dataset: Any) -> None:
    record = completed_record(
        run_id=RUN_ID,
        dataset=dataset,
        case=_case(dataset),
        config=CONFIG,
        repetition_index=1,
        response=_response(),
    )
    assert record.timestamp.endswith("Z")
    parsed = datetime.fromisoformat(record.timestamp[:-1] + "+00:00")
    assert parsed.utcoffset() is not None
    assert parsed.utcoffset().total_seconds() == 0


@pytest.mark.parametrize(
    ("message", "metadata", "retryable", "exception_type", "match"),
    [
        (
            "api_key=SECRET raw traceback",
            {},
            True,
            "ProviderError",
            "provider error message is not sanitized",
        ),
        (
            "The provider returned a transient server error.",
            {"traceback": "SECRET"},
            True,
            "ProviderError",
            "unsafe provider error metadata key",
        ),
        (
            "The provider returned a transient server error.",
            {"api_key": "SECRET"},
            True,
            "ProviderError",
            "unsafe provider error metadata key",
        ),
        (
            "The provider returned a transient server error.",
            {"retry_after_seconds": "SECRET"},
            True,
            "ProviderError",
            "unsafe provider error metadata value",
        ),
        (
            "The provider returned a transient server error.",
            {},
            False,
            "ProviderError",
            "provider error retryability is inconsistent",
        ),
        (
            "The provider returned a transient server error.",
            {},
            True,
            "Provider Error traceback",
            "unsafe exception_type",
        ),
    ],
)
def test_direct_provider_error_record_rejects_unsafe_fields(
    message: str,
    metadata: dict[str, Any],
    retryable: bool,
    exception_type: str,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        ErrorRecord(
            category=ErrorCategory.SERVER.value,
            message=message,
            exception_type=exception_type,
            status_code=503,
            retryable=retryable,
            metadata=metadata,
        )


def test_provider_failed_record_rejects_unsanitized_error_info(dataset: Any) -> None:
    bad_info = ErrorInfo(
        category=ErrorCategory.SERVER,
        message="SECRET provider traceback",
        exception_type="ProviderError",
        status_code=503,
        retryable=True,
    )
    error = ModelInvocationError(
        bad_info,
        attempts=1,
        latency_seconds=1.0,
    )

    with pytest.raises(ValueError, match="provider error message is not sanitized"):
        provider_failed_record(
            run_id=RUN_ID,
            dataset=dataset,
            case=_case(dataset),
            config=CONFIG,
            repetition_index=1,
            error=error,
            timestamp=TIMESTAMP,
        )


def test_rate_limit_error_record_retains_fixed_policy() -> None:
    info = ErrorInfo(
        category=ErrorCategory.RATE_LIMIT,
        message="The provider rate limit was reached.",
        exception_type="RateError",
        status_code=429,
        retryable=True,
        metadata={"retry_after_seconds": 2.0},
    )

    record = error_record_from_info(info)

    assert record.category == ErrorCategory.RATE_LIMIT.value
    assert record.retryable is True
    assert record.metadata == {"retry_after_seconds": 2.0}


@pytest.mark.parametrize("bad_value", ["", "   ", None, 1])
def test_make_execution_id_rejects_invalid_identity_components(bad_value: Any) -> None:
    valid = [
        RUN_ID,
        CONFIG.provider,
        CONFIG.model_id,
        _fingerprint(),
        "P2-REASON-001",
        1,
    ]
    for index in (0, 2, 3, 4):
        values = list(valid)
        values[index] = bad_value
        with pytest.raises(ValueError):
            make_execution_id(*values)


@pytest.mark.parametrize("bad_value", [True, False, 0, -1, 1.0, "1"])
def test_make_execution_id_rejects_invalid_repetition(bad_value: Any) -> None:
    with pytest.raises(ValueError, match="repetition_index"):
        make_execution_id(
            RUN_ID,
            CONFIG.provider,
            CONFIG.model_id,
            _fingerprint(),
            "P2-REASON-001",
            bad_value,
        )


@pytest.mark.parametrize("bad_case_id", ["", "   ", None, 1])
def test_make_repetition_id_rejects_invalid_case_id(bad_case_id: Any) -> None:
    with pytest.raises(ValueError, match="case_id"):
        make_repetition_id(bad_case_id, 1)


@pytest.mark.parametrize("bad_repetition", [True, False, 0, -1, 1.0, "1"])
def test_make_repetition_id_rejects_invalid_repetition(bad_repetition: Any) -> None:
    with pytest.raises(ValueError, match="repetition_index"):
        make_repetition_id("P2-REASON-001", bad_repetition)


def test_structured_result_requires_structured_output_category(dataset: Any) -> None:
    response = _response()
    structured_result = StructuredResult(
        status=StructuredStatus.VALID,
        response=response,
        value={"ok": True},
    )

    with pytest.raises(ValueError, match="structured result requires Structured output"):
        completed_record(
            run_id=RUN_ID,
            dataset=dataset,
            case=_case(dataset),
            config=CONFIG,
            repetition_index=1,
            response=response,
            structured_result=structured_result,
            timestamp=TIMESTAMP,
        )


def test_nested_usage_mapping_is_deep_copied(dataset: Any) -> None:
    nested_usage = {"tokens": {"input": 3}}
    response = AdapterResponse(
        provider=CONFIG.provider,
        model_id=CONFIG.model_id,
        content="ok",
        usage=nested_usage,
        latency_seconds=0.5,
        attempts=1,
    )

    record = completed_record(
        run_id=RUN_ID,
        dataset=dataset,
        case=_case(dataset),
        config=CONFIG,
        repetition_index=1,
        response=response,
        timestamp=TIMESTAMP,
    )

    nested_usage["tokens"]["input"] = 999
    assert record.usage == {"tokens": {"input": 3}}


def test_nested_error_metadata_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsafe provider error metadata value"):
        ErrorRecord(
            category=ErrorCategory.SERVER.value,
            message="The provider returned a transient server error.",
            exception_type="ProviderError",
            status_code=503,
            retryable=True,
            metadata={"retry_after_seconds": {"value": 2.0}},
        )
