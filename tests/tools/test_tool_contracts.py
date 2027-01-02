"""Unit and conformance tests for the common tool contract schemas."""

from __future__ import annotations

import copy
import json
import pickle

import pytest
from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from backend.schemas.tools import (
    TOOL_ERROR_MESSAGES,
    TOOL_NAME_PATTERN,
    ToolErrorCode,
    ToolErrorInfo,
    ToolPayload,
    ToolResult,
    ToolStatus,
    require_tool_name,
    safe_tool_name,
)
from backend.tools.config import DEFAULT_TOOL_LIMITS, ToolLimits
from backend.tools.errors import ToolError
from backend.tools.execution import tool_result_from_message

from .conftest import (
    INTERNAL_MARKER,
    SENSITIVE_MARKER,
    SCOPE_TOKEN,
    TOOL_NAME,
    EchoArgs,
    EchoPayload,
    make_spec,
)
from .tool_contract import CONFORMANCE_CHECKS, assert_tool_conformance


@pytest.mark.parametrize("name,check", CONFORMANCE_CHECKS)
def test_synthetic_tool_conformance(name: str, check: object) -> None:
    """Every reusable conformance check passes for the synthetic reference tool."""
    assert name
    check(make_spec())  # type: ignore[operator]


def test_full_conformance_suite_runs() -> None:
    """The aggregate conformance helper runs every check."""
    assert_tool_conformance(make_spec())


@pytest.mark.parametrize("code", list(ToolErrorCode))
def test_every_error_code_has_one_fixed_safe_message(code: ToolErrorCode) -> None:
    """Error messages are fixed, safe, and free of document identifiers."""
    info = ToolErrorInfo.from_code(code, tool_name=TOOL_NAME)
    assert info.code is code
    assert info.message == TOOL_ERROR_MESSAGES[code]
    assert "\n" not in info.message
    assert info.retryable is False
    assert "document_id" not in info.as_dict()
    assert json.loads(json.dumps(info.as_dict())) == {
        "code": code.value,
        "message": info.message,
        "tool_name": TOOL_NAME,
        "retryable": False,
    }


def test_tool_error_info_rejects_custom_or_unsafe_values() -> None:
    """Free-form messages and unsafe tool names cannot enter an error envelope."""
    info = ToolErrorInfo.from_code(ToolErrorCode.INTERNAL_ERROR, tool_name="bad\nname")
    assert info.tool_name == "tool"
    with pytest.raises(ValidationError):
        ToolErrorInfo(
            code=ToolErrorCode.INTERNAL_ERROR,
            message=f"leaked {SENSITIVE_MARKER} {SCOPE_TOKEN}",
            tool_name=TOOL_NAME,
        )
    with pytest.raises(ValidationError):
        ToolErrorInfo.model_validate(info.as_dict() | {"tool_name": "Bad-Name"})
    with pytest.raises(ValidationError):
        ToolErrorInfo.model_validate(
            info.as_dict() | {"document_id": "doc-" + "a" * 32}
        )


def test_tool_result_enforces_status_invariants() -> None:
    """SUCCESS requires data without error; ERROR requires error without data."""
    payload = EchoPayload(text="synthetic")
    error = ToolErrorInfo.from_code(ToolErrorCode.DEPENDENCY_FAILED, tool_name=TOOL_NAME)
    success = ToolResult(
        tool_name=TOOL_NAME,
        status=ToolStatus.SUCCESS,
        data=payload,
        error=None,
    )
    failure = ToolResult(
        tool_name=TOOL_NAME,
        status=ToolStatus.ERROR,
        data=None,
        error=error,
    )
    assert success.data is payload
    assert success.error is None
    assert failure.error is error
    assert failure.data is None

    for kwargs in (
        {"status": ToolStatus.SUCCESS, "data": None, "error": None},
        {"status": ToolStatus.SUCCESS, "data": payload, "error": error},
        {"status": ToolStatus.ERROR, "data": None, "error": None},
        {"status": ToolStatus.ERROR, "data": payload, "error": error},
    ):
        with pytest.raises(ValidationError):
            ToolResult(tool_name=TOOL_NAME, **kwargs)

    with pytest.raises(ValidationError):
        success.tool_name = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ToolResult(  # type: ignore[call-arg]
            tool_name=TOOL_NAME, status=ToolStatus.SUCCESS, data=payload, extra="x"
        )


def test_tool_payload_requires_explicit_llm_serialization() -> None:
    """ToolPayload cannot be instantiated without as_llm_dict()."""
    with pytest.raises(TypeError):
        ToolPayload()  # type: ignore[abstract]
    with pytest.raises(ValidationError):
        EchoPayload(text="synthetic", extra="x")  # type: ignore[call-arg]


def test_tool_result_llm_content_is_compact_deterministic_and_redacted() -> None:
    """as_llm_content() uses only the explicit sanitized projection."""
    sensitive_text = f"{SENSITIVE_MARKER} {SCOPE_TOKEN}"
    result = ToolResult(
        tool_name=TOOL_NAME,
        status=ToolStatus.SUCCESS,
        data=EchoPayload(text=sensitive_text),
        error=None,
    )
    content = result.as_llm_content()
    assert content == result.as_llm_content()
    assert "\n" not in content
    assert SENSITIVE_MARKER not in content
    assert SCOPE_TOKEN not in content
    assert json.loads(content) == {
        "tool_name": TOOL_NAME,
        "status": "success",
        "data": {"length": len(sensitive_text)},
    }
    assert "text" not in result.model_dump()["data"]

    class _NanPayload(ToolPayload):
        def as_llm_dict(self) -> dict[str, object]:
            return {"value": float("nan")}

    nan_result = ToolResult(
        tool_name=TOOL_NAME,
        status=ToolStatus.SUCCESS,
        data=_NanPayload(),
        error=None,
    )
    with pytest.raises(ValueError):
        nan_result.as_llm_content()


def test_safe_tool_name_and_pattern() -> None:
    """Static tool names are constrained; error fallbacks never echo raw input."""
    assert safe_tool_name(TOOL_NAME) == TOOL_NAME
    assert safe_tool_name(None) == "tool"
    assert safe_tool_name("Bad Name\x00") == "tool"
    assert require_tool_name(TOOL_NAME) == TOOL_NAME
    with pytest.raises(ValueError):
        require_tool_name("Bad Name\x00")
    assert TOOL_NAME_PATTERN.fullmatch("a" * 64)
    assert not TOOL_NAME_PATTERN.fullmatch("a" * 65)
    assert not TOOL_NAME_PATTERN.fullmatch("1_tool")


def test_tool_error_messages_are_immutable() -> None:
    """Fixed safe messages cannot be mutated at runtime."""
    with pytest.raises(TypeError):
        TOOL_ERROR_MESSAGES[ToolErrorCode.INTERNAL_ERROR] = "custom"  # type: ignore[index]


def test_tool_result_from_message_fails_closed_on_malformed_content() -> None:
    """Unrecognized or tampered observations yield a fixed INTERNAL_ERROR."""
    custom = ToolErrorInfo.from_code(ToolErrorCode.INTERNAL_ERROR, tool_name=TOOL_NAME)
    for content in (
        "not json",
        "[]",
        json.dumps({"tool_name": TOOL_NAME, "status": "success"}),
        json.dumps(
            {
                "tool_name": TOOL_NAME,
                "status": "error",
                "error": custom.as_dict() | {"message": f"leaked {SENSITIVE_MARKER}"},
            }
        ),
        json.dumps(
            {
                "tool_name": TOOL_NAME,
                "status": "error",
                "error": custom.as_dict() | {"document_id": "doc-" + "a" * 32},
            }
        ),
        json.dumps(
            {
                "tool_name": "Bad Name",
                "status": "error",
                "error": custom.as_dict(),
            }
        ),
    ):
        message = ToolMessage(content=content, tool_call_id="call-1")
        outcome = tool_result_from_message(message)
        assert outcome.status is ToolStatus.ERROR
        assert outcome.error is not None
        assert outcome.error.code is ToolErrorCode.INTERNAL_ERROR
        assert outcome.error.message == TOOL_ERROR_MESSAGES[ToolErrorCode.INTERNAL_ERROR]
        assert SENSITIVE_MARKER not in outcome.as_llm_content()

    direct = ToolResult(tool_name=TOOL_NAME, status=ToolStatus.ERROR, error=custom)
    assert tool_result_from_message(direct) is direct
    assert (
        tool_result_from_message(object()).error.code  # type: ignore[arg-type]
        is ToolErrorCode.INTERNAL_ERROR
    )


def test_failed_tool_result_and_message_round_trip_without_exposing_cause() -> None:
    """copy/pickle work on failed artifacts while private causes stay private."""
    sensitive = f"{SENSITIVE_MARKER} {SCOPE_TOKEN} {INTERNAL_MARKER}"
    tool_error = ToolError(ToolErrorCode.INTERNAL_ERROR, tool_name=TOOL_NAME)
    try:
        raise tool_error from RuntimeError(sensitive)
    except ToolError as caught:
        result = ToolResult(
            tool_name=TOOL_NAME,
            status=ToolStatus.ERROR,
            error=caught.info,
        )
        result._cause = caught
        message = ToolMessage(content=result.as_llm_content(), artifact=result, tool_call_id="c1")

        for copied in (
            copy.deepcopy(result),
            pickle.loads(pickle.dumps(result)),
            copy.deepcopy(message).artifact,
            pickle.loads(pickle.dumps(message)).artifact,
        ):
            assert isinstance(copied, ToolResult)
            assert copied.status is ToolStatus.ERROR
            assert copied.error == caught.info
            assert copied.error.message == TOOL_ERROR_MESSAGES[ToolErrorCode.INTERNAL_ERROR]
            assert copied.error.tool_name == TOOL_NAME
            assert copied._cause is not None
            assert copied._cause.__cause__ is None
            for text in (
                repr(copied),
                str(copied),
                copied.model_dump(),
                copied.model_dump_json(),
                copied.as_llm_content(),
                repr(message),
                str(message),
            ):
                assert sensitive not in str(text)


def test_tool_limits_validation() -> None:
    """Common limits are frozen positive integers."""
    assert DEFAULT_TOOL_LIMITS.max_args_chars == 8_000
    assert DEFAULT_TOOL_LIMITS.max_content_chars == 32_000
    with pytest.raises(ValueError):
        ToolLimits(max_args_chars=0)
    with pytest.raises(ValueError):
        ToolLimits(max_content_chars=True)  # type: ignore[arg-type]
    with pytest.raises(Exception):
        DEFAULT_TOOL_LIMITS.max_args_chars = 1  # type: ignore[misc]


def test_args_schema_is_frozen_and_forbids_extra_fields() -> None:
    """Synthetic LLM argument schema mirrors the tool-foundation contract."""
    assert EchoArgs.model_config.get("frozen") is True
    assert EchoArgs.model_config.get("extra") == "forbid"
    with pytest.raises(ValidationError):
        EchoArgs.model_validate({"query": "ok", "candidate_scope": SCOPE_TOKEN})
