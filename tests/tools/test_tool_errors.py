"""Unit tests for the centralized, sanitized tool error translation layer."""

from __future__ import annotations

import copy
import json
import pickle

import pytest
from pydantic import BaseModel, ValidationError

from backend.ingestion.errors import ErrorCode as IngestionErrorCode
from backend.ingestion.errors import IngestionError, IngestionStage
from backend.rag.errors import (
    EvidenceIntegrityError,
    RetrievalError,
    RetrievalErrorCode,
    RetrievalStage,
)
from backend.schemas.tools import TOOL_ERROR_MESSAGES, ToolErrorCode
from backend.tools.errors import ToolError, translate_tool_error

from .conftest import SENSITIVE_MARKER, SCOPE_TOKEN, TOOL_NAME

_INGESTION_EXPECTED: dict[IngestionErrorCode, ToolErrorCode] = {
    IngestionErrorCode.INVALID_INPUT: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.FORMAT_MISMATCH: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.UNSUPPORTED_FORMAT: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.UNSUPPORTED_DOCUMENT_FEATURE: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.ENCRYPTED_DOCUMENT: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.EMPTY_DOCUMENT: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.CORRUPT_DOCUMENT: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.UNSAFE_ARCHIVE: ToolErrorCode.INVALID_ARGUMENTS,
    IngestionErrorCode.FILE_TOO_LARGE: ToolErrorCode.LIMIT_EXCEEDED,
    IngestionErrorCode.PAGE_LIMIT_EXCEEDED: ToolErrorCode.LIMIT_EXCEEDED,
    IngestionErrorCode.TEXT_LIMIT_EXCEEDED: ToolErrorCode.LIMIT_EXCEEDED,
    IngestionErrorCode.EMBEDDING_NOT_CONFIGURED: ToolErrorCode.NOT_CONFIGURED,
    IngestionErrorCode.INDEXING_NOT_CONFIGURED: ToolErrorCode.NOT_CONFIGURED,
    IngestionErrorCode.PARSER_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
    IngestionErrorCode.CHUNKING_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
    IngestionErrorCode.EMBEDDING_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
    IngestionErrorCode.INDEXING_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
}

_RETRIEVAL_EXPECTED: dict[RetrievalErrorCode, ToolErrorCode] = {
    RetrievalErrorCode.INVALID_QUERY: ToolErrorCode.INVALID_ARGUMENTS,
    RetrievalErrorCode.INVALID_FILTER: ToolErrorCode.INVALID_ARGUMENTS,
    RetrievalErrorCode.INVALID_SCOPE: ToolErrorCode.DEPENDENCY_FAILED,
    RetrievalErrorCode.EMBEDDING_NOT_CONFIGURED: ToolErrorCode.NOT_CONFIGURED,
    RetrievalErrorCode.STORE_NOT_CONFIGURED: ToolErrorCode.NOT_CONFIGURED,
    RetrievalErrorCode.EMBEDDING_INCOMPATIBLE: ToolErrorCode.DEPENDENCY_FAILED,
    RetrievalErrorCode.EMBEDDING_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
    RetrievalErrorCode.RETRIEVAL_FAILED: ToolErrorCode.DEPENDENCY_FAILED,
    RetrievalErrorCode.EVIDENCE_INTEGRITY_ERROR: ToolErrorCode.DEPENDENCY_FAILED,
}


def test_expected_partitions_cover_every_phase6_and_phase7_code() -> None:
    """Translation expectations stay total as upstream error enums evolve."""
    assert set(_INGESTION_EXPECTED) == set(IngestionErrorCode)
    assert set(_RETRIEVAL_EXPECTED) == set(RetrievalErrorCode)
    assert set(TOOL_ERROR_MESSAGES) == set(ToolErrorCode)


@pytest.mark.parametrize("code,expected", list(_INGESTION_EXPECTED.items()))
def test_ingestion_errors_translate_to_safe_tool_errors(
    code: IngestionErrorCode, expected: ToolErrorCode
) -> None:
    """Every Phase 6 ingestion code maps to one fixed safe tool category."""
    source = IngestionError(code, IngestionStage.VALIDATION)
    translated = translate_tool_error(source, tool_name=TOOL_NAME)
    assert isinstance(translated, ToolError)
    assert translated.code is expected
    assert translated.info.message == TOOL_ERROR_MESSAGES[expected]
    assert translated.info.tool_name == TOOL_NAME
    assert translated.retryable is False
    assert "document_id" not in translated.info.as_dict()


@pytest.mark.parametrize("code,expected", list(_RETRIEVAL_EXPECTED.items()))
def test_retrieval_errors_translate_to_safe_tool_errors(
    code: RetrievalErrorCode, expected: ToolErrorCode
) -> None:
    """Every Phase 7 retrieval code maps to one fixed safe tool category."""
    source = RetrievalError(code, RetrievalStage.VALIDATION)
    translated = translate_tool_error(source, tool_name=TOOL_NAME)
    assert isinstance(translated, ToolError)
    assert translated.code is expected
    assert translated.info.message == TOOL_ERROR_MESSAGES[expected]
    assert translated.info.tool_name == TOOL_NAME
    assert translated.retryable is False
    assert "document_id" not in translated.info.as_dict()


def test_validation_timeout_unexpected_and_existing_tool_errors() -> None:
    """Pydantic, timeout, unknown, and already-sanitized errors are handled."""

    class Args(BaseModel):
        query: str

    with pytest.raises(ValidationError) as exc_info:
        Args.model_validate({"query": 123})
    assert translate_tool_error(exc_info.value, tool_name=TOOL_NAME).code is (
        ToolErrorCode.INVALID_ARGUMENTS
    )
    assert translate_tool_error(TimeoutError("timed out"), tool_name=TOOL_NAME).code is (
        ToolErrorCode.DEPENDENCY_FAILED
    )
    assert translate_tool_error(
        RuntimeError(f"{SENSITIVE_MARKER} {SCOPE_TOKEN}"), tool_name=TOOL_NAME
    ).code is ToolErrorCode.INTERNAL_ERROR

    existing = ToolError(ToolErrorCode.NOT_CONFIGURED, tool_name=TOOL_NAME)
    assert translate_tool_error(existing, tool_name="other_tool") is existing


def test_tool_error_preserves_cause_without_exposing_sensitive_text() -> None:
    """Chaining preserves local context while serialization stays fixed."""
    sensitive = f"{SENSITIVE_MARKER} {SCOPE_TOKEN}"
    source = EvidenceIntegrityError()
    try:
        raise source from RuntimeError(sensitive)
    except RetrievalError as caught:
        translated = translate_tool_error(caught, tool_name="bad\nname")
        try:
            raise translated from caught
        except ToolError as final:
            assert final.code is ToolErrorCode.DEPENDENCY_FAILED
            assert final.info.tool_name == "tool"
            assert str(final) == TOOL_ERROR_MESSAGES[final.code]
            assert sensitive not in str(final)
            assert sensitive not in json.dumps(final.info.as_dict())
            assert final.__cause__ is caught
            assert caught.__cause__ is not None
            assert sensitive in str(caught.__cause__)


def test_tool_error_deepcopy_and_pickle_round_trip() -> None:
    """ToolError reconstruction preserves safe info and drops the private chain."""
    sensitive = f"{SENSITIVE_MARKER} {SCOPE_TOKEN}"
    original = ToolError(ToolErrorCode.DEPENDENCY_FAILED, tool_name=TOOL_NAME)
    try:
        raise original from RuntimeError(sensitive)
    except ToolError as caught:
        for reconstructed in (
            copy.deepcopy(caught),
            pickle.loads(pickle.dumps(caught)),
        ):
            assert isinstance(reconstructed, ToolError)
            assert reconstructed.code is ToolErrorCode.DEPENDENCY_FAILED
            assert reconstructed.info == caught.info
            assert reconstructed.info.tool_name == TOOL_NAME
            assert reconstructed.retryable is False
            assert str(reconstructed) == TOOL_ERROR_MESSAGES[ToolErrorCode.DEPENDENCY_FAILED]
            assert reconstructed.__cause__ is None
            assert sensitive not in repr(reconstructed)
            assert sensitive not in str(reconstructed)
