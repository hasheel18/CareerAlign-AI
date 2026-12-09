"""Deterministic fingerprints for evaluation datasets and run configuration.

The dataset fingerprint identifies normalized content that affects evaluation:
case definitions, tool and structured-output contracts, and the content of
fixtures reachable from those cases. Descriptive metadata is excluded so
documentation-only edits do not invalidate a dataset.

The run fingerprint identifies execution configuration: the dataset
fingerprint, per-model configuration fingerprints, the shared retry policy, and
harness/schema versions. Runtime results, credentials, and run labels are
excluded so equivalent configurations compare equal across runs.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .cases import EvaluationDataset, FixtureContent, NormalizedCase
from .config import ModelConfig
from .records import (
    HARNESS_VERSION,
    RECORD_SCHEMA_VERSION,
    EffectiveModelConfig,
    config_fingerprint,
)
from . import retry as retry_module

_PREFIX = "ds-"
_RUN_PREFIX = "run-"


def _error(detail: str) -> ValueError:
    """Build a validation error without echoing dataset content."""
    return ValueError(f"dataset fingerprint: {detail}")


def _run_error(detail: str) -> ValueError:
    """Build a validation error without echoing run configuration values."""
    return ValueError(f"run fingerprint: {detail}")


def _canonical(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _require_string(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise _error(f"{label} must be a string")
    return value


def _require_positive_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise _error(f"{label} must be an integer")
    if value <= 0:
        raise _error(f"{label} must be a positive integer")
    return value


def _require_sequence(value: Any, label: str) -> list[Any]:
    if not isinstance(value, (list, tuple)):
        raise _error(f"{label} must be a sequence")
    return list(value)


def _clone(value: Any) -> Any:
    """Return a JSON-only copy of ``value`` without invoking user formatting."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _error("non-finite number in dataset")
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise _error("non-string mapping key in dataset")
            result[key] = _clone(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_clone(item) for item in value]
    raise _error("unsupported object type in dataset")


def _fixture_payload(fixture: Any) -> dict[str, Any]:
    if not isinstance(fixture, FixtureContent):
        raise _error("invalid fixture entry")
    return {
        "fixture_id": _require_string(fixture.fixture_id, "fixture id"),
        "fixture_type": _require_string(fixture.fixture_type, "fixture type"),
        "content": _clone(fixture.content),
    }


def _case_payload(case: Any) -> dict[str, Any]:
    if not isinstance(case, NormalizedCase):
        raise _error("invalid case entry")
    return {
        "case_id": _require_string(case.case_id, "case id"),
        "category": _require_string(case.category, "case category"),
        "prompt": _require_string(case.prompt, "case prompt"),
        "expected_behavior": _require_string(
            case.expected_behavior, "case expected behavior"
        ),
        "fixture_ids": [
            _require_string(item, "fixture id")
            for item in _require_sequence(case.fixture_ids, "fixture ids")
        ],
        "tool_definitions": [
            _clone(item)
            for item in _require_sequence(case.tool_definitions, "tool definitions")
        ],
        "expected_tool_calls": [
            _clone(item)
            for item in _require_sequence(case.expected_tool_calls, "expected tool calls")
        ],
        "response_schema": _clone(case.response_schema),
        "semantic_constraints": _clone(case.semantic_constraints),
        "cv_evidence": [
            _fixture_payload(item)
            for item in _require_sequence(case.cv_evidence, "cv evidence")
        ],
        "jd_context": [
            _fixture_payload(item)
            for item in _require_sequence(case.jd_context, "jd context")
        ],
    }


def _validate_case_fixtures(payload: dict[str, Any]) -> None:
    """Enforce the per-case fixture contract established by ``normalize_case``."""
    references = payload["fixture_ids"]
    if len(set(references)) != len(references):
        raise _error("duplicate fixture reference")

    embedded = payload["cv_evidence"] + payload["jd_context"]
    embedded_ids = [fixture["fixture_id"] for fixture in embedded]
    if len(set(embedded_ids)) != len(embedded_ids):
        raise _error("duplicate fixture identity")
    if set(embedded_ids) != set(references):
        raise _error("fixture references do not match embedded fixtures")

    for fixture in payload["cv_evidence"]:
        if fixture["fixture_type"] != "cv":
            raise _error("fixture type does not match evidence category")
    for fixture in payload["jd_context"]:
        if fixture["fixture_type"] != "job_description":
            raise _error("fixture type does not match context category")

    # normalize_case() builds each projection by filtering the fixtures resolved
    # in fixture_ids order; interleaving between types is therefore preserved.
    by_id = {fixture["fixture_id"]: fixture for fixture in embedded}
    expected_cv = [
        fixture_id
        for fixture_id in references
        if by_id[fixture_id]["fixture_type"] == "cv"
    ]
    expected_jd = [
        fixture_id
        for fixture_id in references
        if by_id[fixture_id]["fixture_type"] == "job_description"
    ]
    if [fixture["fixture_id"] for fixture in payload["cv_evidence"]] != expected_cv:
        raise _error("cv evidence projection order does not match fixture references")
    if [fixture["fixture_id"] for fixture in payload["jd_context"]] != expected_jd:
        raise _error("jd context projection order does not match fixture references")


def _validate_fixture_consistency(case_payloads: list[dict[str, Any]]) -> None:
    """A fixture ID resolves from one shared mapping, so its content is unique."""
    by_id: dict[str, dict[str, Any]] = {}
    for payload in case_payloads:
        for fixture in payload["cv_evidence"] + payload["jd_context"]:
            fixture_id = fixture["fixture_id"]
            known = by_id.get(fixture_id)
            if known is None:
                by_id[fixture_id] = fixture
            elif known != fixture:
                raise _error("conflicting fixture content for fixture id")


def fingerprint_dataset(dataset: EvaluationDataset) -> str:
    """Return a deterministic fingerprint of normalized dataset content.

    Only fixtures reachable through cases are represented: ``EvaluationDataset``
    does not retain unreferenced fixtures, so their changes cannot be observed
    through this API.
    """
    if not isinstance(dataset, EvaluationDataset):
        raise _error("dataset must be an EvaluationDataset")

    raw_cases = _require_sequence(dataset.cases, "cases")
    seen_case_ids: set[str] = set()
    for case in raw_cases:
        if not isinstance(case, NormalizedCase):
            raise _error("invalid case entry")
        case_id = _require_string(case.case_id, "case id")
        if case_id in seen_case_ids:
            raise _error("duplicate case id")
        seen_case_ids.add(case_id)

    case_payloads = [_case_payload(case) for case in raw_cases]
    for case in case_payloads:
        _validate_case_fixtures(case)
    _validate_fixture_consistency(case_payloads)

    payload = {
        "dataset_id": _require_string(dataset.dataset_id, "dataset id"),
        "version": _require_positive_int(dataset.version, "dataset version"),
        "repetitions_per_case": _require_positive_int(
            dataset.repetitions_per_case, "repetitions per case"
        ),
        "cases": sorted(case_payloads, key=lambda case: case["case_id"]),
    }
    canonical = _canonical(payload)
    return _PREFIX + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _run_string(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise _run_error(f"{label} must be a string")
    return value


def _run_sequence(value: Any, label: str) -> list[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise _run_error(f"{label} must be a sequence")
    return list(value)


def _run_positive_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise _run_error(f"{label} must be a positive integer")
    return value


def _run_number(value: Any, label: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _run_error(f"{label} must be a number")
    if not math.isfinite(value) or value < 0:
        raise _run_error(f"{label} must be a finite non-negative number")
    return value


def _retry_payload() -> dict[str, Any]:
    # invoke_model() calls run_with_retries_detailed() without max_retries, so
    # the effective budget is the bound default, not the module constant.
    defaults = retry_module.run_with_retries_detailed.__kwdefaults__
    max_retries = defaults["max_retries"] if defaults is not None else None
    if (
        not isinstance(max_retries, int)
        or isinstance(max_retries, bool)
        or max_retries < 0
    ):
        raise _run_error("max retries must be a non-negative integer")
    rate_limit = retry_module.RATE_LIMIT_MAX_RETRIES
    if not isinstance(rate_limit, int) or isinstance(rate_limit, bool) or rate_limit < 0:
        raise _run_error("rate limit max retries must be a non-negative integer")
    delays = _run_sequence(retry_module.TRANSIENT_DELAYS_SECONDS, "transient delays")
    if not delays:
        raise _run_error("transient delays must not be empty")
    return {
        "max_retries": max_retries,
        "rate_limit_max_retries": rate_limit,
        "transient_delays_seconds": [
            _run_number(delay, "transient delay") for delay in delays
        ],
        "rate_limit_default_delay_seconds": _run_number(
            retry_module.RATE_LIMIT_DEFAULT_DELAY_SECONDS, "rate limit default delay"
        ),
    }


def fingerprint_run(
    dataset: EvaluationDataset,
    models: Sequence[ModelConfig],
) -> str:
    """Return a deterministic fingerprint of run-level configuration.

    The dataset is represented by its dataset fingerprint, each model by its
    existing per-model configuration fingerprint, and retry settings by the
    policy actually used by invocation. Runtime results and credentials are
    never included.
    """
    if not isinstance(dataset, EvaluationDataset):
        raise _run_error("dataset must be an EvaluationDataset")

    model_list = _run_sequence(models, "models")
    if not model_list:
        raise _run_error("models must not be empty")

    model_fingerprints: list[str] = []
    for model in model_list:
        if not isinstance(model, ModelConfig):
            raise _run_error("models must contain ModelConfig entries")
        effective = EffectiveModelConfig(
            api_key_env=model.api_key_env,
            timeout_seconds=model.timeout_seconds,
            temperature=model.temperature,
        )
        model_fingerprints.append(
            config_fingerprint(model.provider, model.model_id, effective)
        )
    if len(set(model_fingerprints)) != len(model_fingerprints):
        raise _run_error("duplicate model configuration")

    payload = {
        "dataset": fingerprint_dataset(dataset),
        "models": sorted(model_fingerprints),
        "retry": _retry_payload(),
        "harness_version": _run_string(HARNESS_VERSION, "harness version"),
        "record_schema_version": _run_positive_int(
            RECORD_SCHEMA_VERSION, "record schema version"
        ),
    }
    canonical = _canonical(payload)
    return _RUN_PREFIX + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
