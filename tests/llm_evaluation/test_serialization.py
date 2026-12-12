"""Offline tests for deterministic execution-record serialization."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness.cases import load_dataset  # noqa: E402
from experiments.llm_evaluation.harness.config import CANDIDATE_MODELS  # noqa: E402
from experiments.llm_evaluation.harness.errors import (  # noqa: E402
    ErrorCategory,
    ErrorInfo,
    ModelInvocationError,
)
from experiments.llm_evaluation.harness.records import (  # noqa: E402
    RECORD_SCHEMA_VERSION,
    PreparationErrorCategory,
    completed_record,
    preparation_failed_record,
    provider_failed_record,
)
from experiments.llm_evaluation.harness.response import (  # noqa: E402
    AdapterResponse,
    ToolCallRecord,
)
from experiments.llm_evaluation.harness.serialization import (  # noqa: E402
    canonical_json_text,
    record_to_json_dict,
    record_to_json_text,
)
from experiments.llm_evaluation.harness.structured import (  # noqa: E402
    StructuredResult,
    StructuredStatus,
)

CONFIG = CANDIDATE_MODELS[0]
RUN_ID = "run-20261205T101500Z-8ab12cd4"
TIMESTAMP = "2026-12-05T10:15:07.482Z"
USAGE = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}


class Opaque:
    pass


class HostileRepr:
    def __repr__(self) -> str:
        raise AssertionError("repr called")

    def __str__(self) -> str:
        raise AssertionError("str called")


class SentinelRepr:
    def __repr__(self) -> str:
        return "SENTINEL_REPR_SENTINEL"

    def __str__(self) -> str:
        return "SENTINEL_STR_SENTINEL"


@pytest.fixture(scope="module")
def dataset() -> Any:
    return load_dataset()


def _case(dataset: Any, case_id: str = "P2-REASON-001") -> Any:
    return next(case for case in dataset.cases if case.case_id == case_id)


def _response(**overrides: Any) -> AdapterResponse:
    defaults: dict[str, Any] = {
        "provider": CONFIG.provider,
        "model_id": CONFIG.model_id,
        "content": "ok",
        "tool_calls": (),
        "invalid_tool_calls": (),
        "usage": dict(USAGE),
        "latency_seconds": 0.5,
        "raw_content": None,
        "metadata": {"finish_reason": "stop"},
        "attempts": 1,
    }
    defaults.update(overrides)
    return AdapterResponse(**defaults)


def _completed(
    dataset: Any,
    *,
    response: AdapterResponse | None = None,
    case_id: str = "P2-REASON-001",
    structured_result: StructuredResult | None = None,
) -> Any:
    chosen_response = response or _response()
    return completed_record(
        run_id=RUN_ID,
        dataset=dataset,
        case=_case(dataset, case_id),
        config=CONFIG,
        repetition_index=1,
        response=chosen_response,
        structured_result=structured_result,
        timestamp=TIMESTAMP,
    )


def _provider_error() -> ModelInvocationError:
    return ModelInvocationError(
        ErrorInfo(
            category=ErrorCategory.SERVER,
            message="The provider returned a transient server error.",
            exception_type="ProviderError",
            status_code=503,
            retryable=True,
        ),
        attempts=3,
        latency_seconds=2.0,
    )


def test_canonical_json_text_is_deterministic() -> None:
    text = canonical_json_text({"b": 1, "a": [2, 3]})

    assert text == '{"a":[2,3],"b":1}\n'
    assert text.endswith("\n")
    assert not text.endswith("\n\n")


def test_canonical_json_text_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="not JSON-compatible"):
        canonical_json_text({"value": float("nan")})


def test_canonical_json_text_rejects_unknown_objects_without_repr() -> None:
    with pytest.raises(ValueError) as exc_info:
        canonical_json_text({"value": Opaque()})

    assert "not JSON-compatible" in str(exc_info.value)
    assert "object at 0x" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("kind", "expected_status"),
    [
        ("completed", "COMPLETED"),
        ("provider_failed", "PROVIDER_FAILED"),
        ("preparation_failed", "PREPARATION_FAILED"),
    ],
)
def test_all_execution_statuses_are_serialized(
    dataset: Any, kind: str, expected_status: str
) -> None:
    if kind == "completed":
        record = _completed(dataset)
    elif kind == "provider_failed":
        record = provider_failed_record(
            run_id=RUN_ID,
            dataset=dataset,
            case=_case(dataset),
            config=CONFIG,
            repetition_index=1,
            error=_provider_error(),
            timestamp=TIMESTAMP,
        )
    else:
        record = preparation_failed_record(
            run_id=RUN_ID,
            dataset=dataset,
            case=_case(dataset),
            config=CONFIG,
            repetition_index=1,
            category=PreparationErrorCategory.SCHEMA,
            timestamp=TIMESTAMP,
        )

    payload = record_to_json_dict(record)
    assert payload["status"] == expected_status
    assert payload["schema_version"] == 1


def test_optional_response_structured_and_error_fields(dataset: Any) -> None:
    completed = record_to_json_dict(_completed(dataset))
    failed = record_to_json_dict(
        provider_failed_record(
            run_id=RUN_ID,
            dataset=dataset,
            case=_case(dataset),
            config=CONFIG,
            repetition_index=1,
            error=_provider_error(),
            timestamp=TIMESTAMP,
        )
    )

    assert completed["response"] is not None
    assert completed["structured"] is None
    assert completed["error"] is None
    assert failed["response"] is None
    assert failed["structured"] is None
    assert failed["error"] is not None


def test_response_projection_omits_raw_content_and_duplicates(dataset: Any) -> None:
    response = _response(
        raw_content={"type": "text", "text": "secret raw"},
        tool_calls=(ToolCallRecord(name="lookup", args={"q": "Python"}, id="c1"),),
    )

    payload = record_to_json_dict(_completed(dataset, response=response))
    projected = payload["response"]

    assert "raw_content" not in projected
    assert "provider" not in projected
    assert "model_id" not in projected
    assert "usage" not in projected
    assert "attempts" not in projected
    assert "latency_seconds" not in projected
    assert payload["usage"] == USAGE
    assert payload["attempts"] == 1
    assert payload["latency_seconds"] == 0.5


def test_tool_calls_and_invalid_tool_calls_are_serialized(dataset: Any) -> None:
    response = _response(
        tool_calls=(ToolCallRecord(name="valid", args={"q": "Python"}, id="call-1"),),
        invalid_tool_calls=(
            ToolCallRecord(name="broken", args="{oops", id="call-2", error="bad JSON"),
        ),
    )

    projected = record_to_json_dict(_completed(dataset, response=response))["response"]

    assert projected["tool_calls"] == [
        {"name": "valid", "args": {"q": "Python"}, "id": "call-1", "error": None}
    ]
    assert projected["invalid_tool_calls"] == [
        {
            "name": "broken",
            "args": "{oops",
            "id": "call-2",
            "error": "bad JSON",
        }
    ]


def test_tool_arguments_are_recursively_sanitized(dataset: Any) -> None:
    args = {
        "query": "Python",
        "nested": {
            "API_KEY": "SECRET_KEY",
            "note": "token=SECRET_TOKEN",
            "items": [{"PASSWORD": "SECRET_PW", "ok": "value"}],
        },
    }
    response = _response(
        tool_calls=(ToolCallRecord(name="lookup", args=args, id="call-1"),)
    )

    projected = record_to_json_dict(_completed(dataset, response=response))["response"]
    serialized_args = projected["tool_calls"][0]["args"]

    assert serialized_args["query"] == "Python"
    assert serialized_args["nested"]["API_KEY"] == "[REDACTED]"
    assert "SECRET_TOKEN" not in serialized_args["nested"]["note"]
    assert serialized_args["nested"]["items"][0]["PASSWORD"] == "[REDACTED]"
    assert serialized_args["nested"]["items"][0]["ok"] == "value"


def test_metadata_uses_strict_allowlist(dataset: Any) -> None:
    response = _response(
        metadata={
            "finish_reason": "stop",
            "model_name": "gemini-3.5-flash-lite",
            "system_fingerprint": "fp_123",
            "model_provider": "google",
            "debug": "ignored",
            "api_key": "SECRET",
        }
    )

    projected = record_to_json_dict(_completed(dataset, response=response))["response"]

    assert projected["metadata"] == {
        "finish_reason": "stop",
        "model_name": "gemini-3.5-flash-lite",
        "system_fingerprint": "fp_123",
        "model_provider": "google",
    }


def test_secret_like_values_are_redacted(dataset: Any) -> None:
    secret_text = (
        "Bearer SECRET_BEARER api_key=SECRET_VALUE password: SECRET_PW "
        "token=SECRET_TOKEN sk-AAAAAAAAAAAAAAAAAAAA "
        "AIzaBBBBBBBBBBBBBBBBBBBBBBBBB ghp_CCCCCCCCCCCCCCCCCCCCCCCCC "
        "xoxb-DDDDDDDDDDDDDDD"
    )
    response = _response(content=secret_text)

    projected = record_to_json_dict(_completed(dataset, response=response))["response"]

    for secret in (
        "SECRET_BEARER",
        "SECRET_VALUE",
        "SECRET_PW",
        "SECRET_TOKEN",
        "sk-AAAAAAAAAAAAAAAAAAAA",
        "AIzaBBBBBBBBBBBBBBBBBBBBBBBBB",
        "ghp_CCCCCCCCCCCCCCCCCCCCCCCCC",
        "xoxb-DDDDDDDDDDDDDDD",
    ):
        assert secret not in projected["content"]
    assert "[REDACTED]" in projected["content"]


def test_structured_value_is_sanitized_recursively(dataset: Any) -> None:
    response = _response()
    structured = StructuredResult(
        status=StructuredStatus.VALID,
        response=response,
        value={
            "status": "ok",
            "details": {"authorization": "Bearer SECRET", "items": ["safe"]},
        },
    )

    payload = record_to_json_dict(
        _completed(
            dataset,
            response=response,
            case_id="P2-STRUCTURED-001",
            structured_result=structured,
        )
    )

    assert payload["structured"]["status"] == "valid"
    assert payload["structured"]["value"]["status"] == "ok"
    assert payload["structured"]["value"]["details"]["authorization"] == "[REDACTED]"
    assert payload["structured"]["value"]["details"]["items"] == ["safe"]


def test_unknown_objects_use_safe_type_marker(dataset: Any) -> None:
    response = _response(
        tool_calls=(
            ToolCallRecord(name="lookup", args={"opaque": Opaque()}, id="call-1"),
        )
    )

    payload = record_to_json_dict(_completed(dataset, response=response))
    marker = payload["response"]["tool_calls"][0]["args"]["opaque"]

    assert marker == {"__unserializable__": "Opaque"}
    assert "object at 0x" not in str(payload)


def test_serialization_does_not_mutate_original_record(dataset: Any) -> None:
    response = _response(
        tool_calls=(
            ToolCallRecord(name="lookup", args={"nested": {"q": "Python"}}, id="c1"),
        )
    )
    record = _completed(dataset, response=response)

    payload = record_to_json_dict(record)
    payload["response"]["content"] = "changed"
    payload["response"]["tool_calls"][0]["args"]["nested"]["q"] = "changed"

    assert record.response.content == "ok"
    assert record.response.tool_calls[0].args == {"nested": {"q": "Python"}}


def test_record_to_json_text_is_canonical(dataset: Any) -> None:
    record = _completed(dataset)
    text = record_to_json_text(record)

    assert text.endswith("\n")
    assert not text.endswith("\n\n")
    assert '"case_id":"P2-REASON-001"' in text
    assert '"status":"COMPLETED"' in text


def test_record_serialization_is_deterministic(dataset: Any) -> None:
    record = _completed(dataset)

    assert record_to_json_dict(record) == record_to_json_dict(record)
    assert record_to_json_text(record) == record_to_json_text(record)


def test_unicode_is_preserved(dataset: Any) -> None:
    unicode_content = "café — 日本語 🚀"
    record = _completed(dataset, response=_response(content=unicode_content))

    text = record_to_json_text(record)

    assert unicode_content in text
    assert "\\u" not in text


def test_non_finite_numbers_in_nested_values_are_redacted(dataset: Any) -> None:
    response = _response(
        tool_calls=(
            ToolCallRecord(
                name="numeric",
                args={"bad_inf": float("inf"), "bad_nan": float("nan"), "ok": 1.5},
                id="c1",
            ),
        )
    )

    args = record_to_json_dict(_completed(dataset, response=response))["response"][
        "tool_calls"
    ][0]["args"]

    assert args == {"bad_inf": "[REDACTED]", "bad_nan": "[REDACTED]", "ok": 1.5}


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: record_to_json_dict("not-a-record"), "record must be an ExecutionRecord"),
        (lambda: record_to_json_text("not-a-record"), "record must be an ExecutionRecord"),
        (lambda: canonical_json_text([1, 2]), "payload must be a mapping"),  # type: ignore[arg-type]
    ],
)
def test_invalid_inputs_are_rejected(call: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        call()


def test_schema_version_is_preserved(dataset: Any) -> None:
    record = _completed(dataset)

    payload = record_to_json_dict(record)
    text = record_to_json_text(record)

    assert payload["schema_version"] == RECORD_SCHEMA_VERSION == 1
    assert '"schema_version":1' in text


@pytest.mark.parametrize(
    "sensitive_key",
    [
        "API KEY",
        "Pass Word",
        "Client Secret",
        "MY API KEY",
        " api_key ",
        "my-api-key",
        "client.secret",
        "CLIENT_SECRET_VALUE",
        "token-count",
        "A\u00a0PI\u00a0KEY",
    ],
)
def test_sensitive_dictionary_keys_are_normalized(
    dataset: Any, sensitive_key: str
) -> None:
    response = _response(
        tool_calls=(
            ToolCallRecord(
                name="lookup",
                args={sensitive_key: "SECRET_VALUE"},
                id="call-1",
            ),
        )
    )

    args = record_to_json_dict(_completed(dataset, response=response))["response"][
        "tool_calls"
    ][0]["args"]

    assert args[sensitive_key] == "[REDACTED]"


@pytest.mark.parametrize(
    ("text", "secret", "expected"),
    [
        ("my_api_key=SECRET", "SECRET", "my_api_key=[REDACTED]"),
        ("password: SECRET", "SECRET", "password: [REDACTED]"),
        (
            "client_secret_value=SECRET",
            "SECRET",
            "client_secret_value=[REDACTED]",
        ),
        ("API KEY = SECRET", "SECRET", "API KEY = [REDACTED]"),
        ("my password: SECRET", "SECRET", "my password: [REDACTED]"),
        ("api-key: SECRET", "SECRET", "api-key: [REDACTED]"),
    ],
)
def test_sensitive_assignments_are_redacted(
    dataset: Any, text: str, secret: str, expected: str
) -> None:
    response = _response(content=text)

    content = record_to_json_dict(_completed(dataset, response=response))["response"][
        "content"
    ]

    assert secret not in content
    assert expected in content


def test_multiple_sensitive_assignments_are_redacted(dataset: Any) -> None:
    text = "my_api_key=ONE and password: TWO and API KEY = THREE"
    response = _response(content=text)

    content = record_to_json_dict(_completed(dataset, response=response))["response"][
        "content"
    ]

    assert "ONE" not in content
    assert "TWO" not in content
    assert "THREE" not in content
    assert "and" in content
    assert content.count("[REDACTED]") == 3


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("query=api_key=SECRET", "query=api_key=[REDACTED]"),
        ("url=https://x?api_key=SECRET", "url=https://x?api_key=[REDACTED]"),
        ("cfg=password:SECRET", "cfg=password:[REDACTED]"),
        ("note=hello token=SECRET", "note=hello token=[REDACTED]"),
        ("data=prefix password: SECRET", "data=prefix password: [REDACTED]"),
        ("a=1 token=SECRET", "a=1 token=[REDACTED]"),
        (
            "outer=value; inner=api_key=SECRET",
            "outer=value; inner=api_key=[REDACTED]",
        ),
    ],
)
def test_embedded_sensitive_assignments_are_redacted(
    dataset: Any, text: str, expected: str
) -> None:
    content = record_to_json_dict(
        _completed(dataset, response=_response(content=text))
    )["response"]["content"]

    assert "SECRET" not in content
    assert expected == content


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("api.key=SECRET", "api.key=[REDACTED]"),
        ("access.key=SECRET", "access.key=[REDACTED]"),
        ("pass.word=SECRET", "pass.word=[REDACTED]"),
        ("API\tKEY = SECRET", "API\tKEY = [REDACTED]"),
        ("client.secret: SECRET", "client.secret: [REDACTED]"),
        ("my.api.key=SECRET", "my.api.key=[REDACTED]"),
    ],
)
def test_dotted_and_separator_assignment_keys_are_redacted(
    dataset: Any, text: str, expected: str
) -> None:
    content = record_to_json_dict(
        _completed(dataset, response=_response(content=text))
    )["response"]["content"]

    assert "SECRET" not in content
    assert expected == content


@pytest.mark.parametrize(
    "name",
    [
        "my_api_key",
        "client_secret_value",
        "my_password",
        "access_key",
        "refresh_token",
    ],
)
def test_required_sensitive_assignment_variants_are_redacted(
    dataset: Any, name: str
) -> None:
    content = record_to_json_dict(
        _completed(dataset, response=_response(content=f"{name}=SECRET"))
    )["response"]["content"]

    assert content == f"{name}=[REDACTED]"


@pytest.mark.parametrize(
    "text",
    [
        "token_count=5",
        "cookie_recipe: 42",
        "Use the session: notes",
        "count=5 and name=test",
        "Note: Use the session: notes",
    ],
)
def test_benign_assignments_and_prose_are_unchanged(dataset: Any, text: str) -> None:
    content = record_to_json_dict(
        _completed(dataset, response=_response(content=text))
    )["response"]["content"]

    assert content == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('api_key="SECRET"', 'api_key="[REDACTED]"'),
        ("api_key='SECRET'", "api_key='[REDACTED]'"),
        ("api_key= ", "api_key= "),
        (
            "password: SECRET1\ntoken: SECRET2",
            "password: [REDACTED]\ntoken: [REDACTED]",
        ),
    ],
)
def test_assignment_value_shapes_are_handled(
    dataset: Any, text: str, expected: str
) -> None:
    content = record_to_json_dict(
        _completed(dataset, response=_response(content=text))
    )["response"]["content"]

    assert content == expected


def test_fullwidth_sensitive_keys_are_normalized(dataset: Any) -> None:
    fullwidth_key = "\uff21\uff30\uff29 \uff2b\uff25\uff39"
    response = _response(
        content=f"{fullwidth_key}=SECRET",
        tool_calls=(
            ToolCallRecord(
                name="lookup", args={fullwidth_key: "SECRET_VALUE"}, id="call-1"
            ),
        ),
    )
    payload = record_to_json_dict(_completed(dataset, response=response))

    assert payload["response"]["content"] == f"{fullwidth_key}=[REDACTED]"
    assert payload["response"]["tool_calls"][0]["args"][fullwidth_key] == "[REDACTED]"


def test_malicious_objects_never_invoke_repr_or_str(dataset: Any) -> None:
    response = _response(
        tool_calls=(
            ToolCallRecord(
                name="lookup",
                args={"raiser": HostileRepr(), "sentinel": SentinelRepr()},
                id="call-1",
            ),
        )
    )
    record = _completed(dataset, response=response)

    payload = record_to_json_dict(record)

    assert payload["response"]["tool_calls"][0]["args"] == {
        "raiser": {"__unserializable__": "HostileRepr"},
        "sentinel": {"__unserializable__": "SentinelRepr"},
    }
    text = record_to_json_text(record)
    assert "SENTINEL_REPR_SENTINEL" not in text
    assert "SENTINEL_STR_SENTINEL" not in text


def test_distinct_non_string_keys_use_unique_markers(dataset: Any) -> None:
    response = _response(
        tool_calls=(
            ToolCallRecord(
                name="lookup", args={1: "a", 2: "b", "ok": "c"}, id="call-1"
            ),
        )
    )

    args = record_to_json_dict(_completed(dataset, response=response))["response"][
        "tool_calls"
    ][0]["args"]

    assert args == {
        "__invalid_key_int_0__": "a",
        "__invalid_key_int_1__": "b",
        "ok": "c",
    }


def _serialized_content(dataset: Any, text: str) -> str:
    payload = record_to_json_dict(_completed(dataset, response=_response(content=text)))
    return payload["response"]["content"]


@pytest.mark.parametrize(
    "name",
    [
        "db_password",
        "user_password",
        "oauth_token",
        "2fa_token",
        "x_api_key",
        "aws_secret",
        "github_token",
        "openai_api_key",
        "admin_password",
        "password_hash",
        "myApiKey",
        "accessToken",
        "userPassword",
        "dbPassword",
        "apiToken",
        "authToken",
        "sessionToken",
        "bearerToken",
        "secretKey",
        "tokenValue",
    ],
)
def test_qualified_and_camelcase_secret_names_are_redacted(
    dataset: Any, name: str
) -> None:
    content = _serialized_content(dataset, f"{name}=SECRET")

    assert "SECRET" not in content
    assert content == f"{name}=[REDACTED]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("API\u00a0KEY=SECRET", "API\u00a0KEY=[REDACTED]"),
        ("api\u00a0key=SECRET", "api\u00a0key=[REDACTED]"),
        ("api\u00a0-key=SECRET", "api\u00a0-key=[REDACTED]"),
        ("api_key\uff1dSECRET", "api_key\uff1d[REDACTED]"),
        ("api_key\uff1aSECRET", "api_key\uff1a[REDACTED]"),
    ],
)
def test_unicode_whitespace_and_compatibility_separators_are_redacted(
    dataset: Any, text: str, expected: str
) -> None:
    content = _serialized_content(dataset, text)

    assert "SECRET" not in content
    assert content == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("api_key=[REDACTED]SECRET", "api_key=[REDACTED]"),
        ('api_key="[REDACTED]SECRET"', 'api_key="[REDACTED]"'),
        (
            "api_key=[REDACTED]SECRET; name=ok",
            "api_key=[REDACTED]; name=ok",
        ),
    ],
)
def test_redaction_marker_suffix_is_redacted_and_idempotent(
    dataset: Any, text: str, expected: str
) -> None:
    content = _serialized_content(dataset, text)

    assert "SECRET" not in content
    assert content == expected
    assert _serialized_content(dataset, content) == content


def test_long_assignment_chains_are_fully_redacted_and_idempotent(
    dataset: Any,
) -> None:
    chain = " ".join(f"token={index}" for index in range(1, 9))
    text = f"{chain} token=FINAL_SECRET"

    content = _serialized_content(dataset, text)

    assert "FINAL_SECRET" not in content
    assert content.count("[REDACTED]") == 9
    assert _serialized_content(dataset, content) == content


@pytest.mark.parametrize(
    "text",
    [
        "query=api_key=SECRET",
        "url=https://x?api_key=SECRET",
        "cfg=password:SECRET",
        "note=hello token=SECRET",
        "data=prefix password: SECRET",
        "my_api_key=ONE and password: TWO and API KEY = THREE",
        "db_password=SECRET",
        "myApiKey=SECRET",
        "API\u00a0KEY=SECRET",
        "api_key\uff1dSECRET",
    ],
)
def test_secret_serialization_is_idempotent(dataset: Any, text: str) -> None:
    once = _serialized_content(dataset, text)

    assert _serialized_content(dataset, once) == once


def test_prose_with_article_before_sensitive_word_is_unchanged(
    dataset: Any,
) -> None:
    text = "x=1 the session: notes"

    assert _serialized_content(dataset, text) == text


def test_unrelated_text_is_preserved_around_sensitive_assignments(
    dataset: Any,
) -> None:
    text = "start=ok db_password=SECRET1 middle=42 token=SECRET2 end=ok"

    content = _serialized_content(dataset, text)

    assert "SECRET1" not in content
    assert "SECRET2" not in content
    assert "start=ok" in content
    assert "middle=42" in content
    assert "end=ok" in content


@pytest.mark.parametrize(
    "name",
    [
        "HTTPAPIKey",
        "AWSAPIKey",
        "GCPAPIKey",
        "OpenAIAPIKey",
        "HTTPAPIToken",
        "SSLCertSecret",
        "MYPASSWORD",
        "APIKEY",
        "JSONWebToken",
    ],
)
def test_acronym_and_camelcase_names_are_redacted(dataset: Any, name: str) -> None:
    content = _serialized_content(dataset, f"{name}=SECRET")

    assert "SECRET" not in content
    assert content == f"{name}=[REDACTED]"


@pytest.mark.parametrize(
    "name",
    [
        "password_name",
        "secret_name",
        "api_key_name",
        "token_name",
        "password_count",
        "secret_version",
        "token_type",
        "password_user",
        "api_key_backup_old_v2_extra",
        "a_b_c_d_e_api_key",
        "my_prod_us_eu_api_gateway_secret_key",
        "a_b_c_d_api_key_extra1_extra2_extra3_extra4_extra5",
    ],
)
def test_strong_stems_and_long_qualifiers_are_redacted(
    dataset: Any, name: str
) -> None:
    content = _serialized_content(dataset, f"{name}=SECRET")

    assert "SECRET" not in content
    assert content == f"{name}=[REDACTED]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("token_count=5", "token_count=5"),
        ("cookie_recipe: 42", "cookie_recipe: 42"),
        ("Use the session: notes", "Use the session: notes"),
        ("Note: Use the session: notes", "Note: Use the session: notes"),
        ("x=1 the session: notes", "x=1 the session: notes"),
        ("The password is important but not shown here.", "The password is important but not shown here."),
        ("We use a token for authentication.", "We use a token for authentication."),
    ],
)
def test_benign_suffixes_and_prose_remain_unchanged(
    dataset: Any, text: str, expected: str
) -> None:
    assert _serialized_content(dataset, text) == expected


@pytest.mark.parametrize(
    "name",
    [
        "the_api_key",
        "use_api_key",
        "note_password",
        "for_api_key",
        "with_token",
    ],
)
def test_prose_words_in_identifiers_are_still_redacted(
    dataset: Any, name: str
) -> None:
    content = _serialized_content(dataset, f"{name}=SECRET")

    assert "SECRET" not in content
    assert content == f"{name}=[REDACTED]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("api\u0301_key=SECRET", "api\u0301_key=[REDACTED]"),
        ("pa\u0307ssword=SECRET", "pa\u0307ssword=[REDACTED]"),
        ("api_key\u0301=SECRET", "api_key\u0301=[REDACTED]"),
        ("API\u0301KEY=SECRET", "API\u0301KEY=[REDACTED]"),
        ("caf\u00e9_token=SECRET", "caf\u00e9_token=[REDACTED]"),
        ("\ufb01_password=SECRET", "\ufb01_password=[REDACTED]"),
    ],
)
def test_unicode_combining_marks_are_normalized(
    dataset: Any, text: str, expected: str
) -> None:
    content = _serialized_content(dataset, text)

    assert "SECRET" not in content
    assert content == expected


def test_identifier_redaction_preserves_unrelated_text(dataset: Any) -> None:
    text = "start=ok the_api_key=SECRET1 middle=42 token_type=SECRET2 end=ok"

    content = _serialized_content(dataset, text)

    assert "SECRET1" not in content
    assert "SECRET2" not in content
    assert "start=ok" in content
    assert "middle=42" in content
    assert "end=ok" in content


@pytest.mark.parametrize(
    "name",
    [
        "tokens",
        "secrets",
        "passwords",
        "passwordx",
        "tokenx",
        "secretx",
        "mytokenx",
        "alltokens",
        "tokenvalue",
        "passwordvalue",
        "apikeyx",
        "clientsecretx",
        "PASSWORDX",
        "TOKENVALUE",
        "PASSWORD2",
        "TOKENS",
        "MyTokenX",
        "ApiKeyX",
        "pretokensuffix",
        "allpasswords",
    ],
)
def test_single_word_credential_assignments_are_redacted(
    dataset: Any, name: str
) -> None:
    text = f"prefix=ok {name}=SECRET_VALUE middle=42"

    content = _serialized_content(dataset, text)

    assert "SECRET_VALUE" not in content
    assert "[REDACTED]" in content
    assert "prefix=ok" in content
    assert "middle=42" in content


@pytest.mark.parametrize(
    "name",
    [
        "tokens",
        "secrets",
        "passwords",
        "passwordx",
        "mytokenx",
        "tokenvalue",
        "apikeyx",
        "PASSWORDX",
        "PASSWORD2",
    ],
)
def test_single_word_credentials_are_redacted_as_dictionary_keys(
    dataset: Any, name: str
) -> None:
    response = _response(
        tool_calls=(
            ToolCallRecord(name="lookup", args={name: "SECRET_VALUE"}, id="call-1"),
        )
    )

    args = record_to_json_dict(_completed(dataset, response=response))["response"][
        "tool_calls"
    ][0]["args"]

    assert args[name] == "[REDACTED]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("token_count=5", "token_count=5"),
        ("tokencount=5", "tokencount=5"),
        ("cookie_recipe: 42", "cookie_recipe: 42"),
        ("cookierecipe: 42", "cookierecipe: 42"),
        ("monkey=1", "monkey=1"),
        ("keyboard=ok", "keyboard=ok"),
        ("license=abc", "license=abc"),
        ("Use the session: notes", "Use the session: notes"),
        ("Note: Use the session: notes", "Note: Use the session: notes"),
        ("x=1 the session: notes", "x=1 the session: notes"),
    ],
)
def test_benign_and_license_style_names_remain_unchanged(
    dataset: Any, text: str, expected: str
) -> None:
    assert _serialized_content(dataset, text) == expected


def test_fused_credential_names_are_idempotent(dataset: Any) -> None:
    text = "start=ok tokens=SECRET1 middle=42 passwordx=SECRET2 end=ok"

    once = _serialized_content(dataset, text)

    assert "SECRET1" not in once
    assert "SECRET2" not in once
    assert "middle=42" in once
    assert "end=ok" in once
    assert _serialized_content(dataset, once) == once
