"""Unit tests for the sanitized Group 1 retrieval error taxonomy."""

from __future__ import annotations

import json

import pytest

from backend.rag import (
    RetrievalError,
    RetrievalErrorCode,
    RetrievalErrorInfo,
    RetrievalStage,
)
from backend.rag.errors import (
    EmbeddingFailedError,
    EmbeddingIncompatibleError,
    EvidenceIntegrityError,
    InvalidFilterError,
    InvalidQueryError,
    InvalidScopeError,
    RetrievalFailedError,
    RetrievalNotConfiguredError,
)


@pytest.mark.parametrize("code", list(RetrievalErrorCode))
def test_every_error_code_has_a_fixed_safe_message(code: RetrievalErrorCode) -> None:
    error = RetrievalError(code, RetrievalStage.VALIDATION)
    assert error.info.code == code
    assert error.info.stage == RetrievalStage.VALIDATION
    assert error.info.message and "\n" not in error.info.message
    assert error.info.document_id is None
    assert json.loads(json.dumps(error.info.as_dict())) == {
        "code": code.value,
        "stage": RetrievalStage.VALIDATION.value,
        "message": error.info.message,
        "document_id": None,
    }
    assert str(error) == error.info.message


def test_error_subclasses_carry_expected_code_and_stage() -> None:
    cases = (
        (InvalidQueryError(), RetrievalErrorCode.INVALID_QUERY, RetrievalStage.VALIDATION),
        (InvalidFilterError(), RetrievalErrorCode.INVALID_FILTER, RetrievalStage.VALIDATION),
        (InvalidScopeError(), RetrievalErrorCode.INVALID_SCOPE, RetrievalStage.VALIDATION),
        (
            EmbeddingIncompatibleError(),
            RetrievalErrorCode.EMBEDDING_INCOMPATIBLE,
            RetrievalStage.COMPATIBILITY,
        ),
        (EmbeddingFailedError(), RetrievalErrorCode.EMBEDDING_FAILED, RetrievalStage.EMBEDDING),
        (RetrievalFailedError(), RetrievalErrorCode.RETRIEVAL_FAILED, RetrievalStage.RETRIEVAL),
        (
            EvidenceIntegrityError(),
            RetrievalErrorCode.EVIDENCE_INTEGRITY_ERROR,
            RetrievalStage.EVIDENCE,
        ),
        (
            RetrievalNotConfiguredError(RetrievalErrorCode.EMBEDDING_NOT_CONFIGURED),
            RetrievalErrorCode.EMBEDDING_NOT_CONFIGURED,
            RetrievalStage.RETRIEVAL,
        ),
        (
            RetrievalNotConfiguredError(RetrievalErrorCode.STORE_NOT_CONFIGURED),
            RetrievalErrorCode.STORE_NOT_CONFIGURED,
            RetrievalStage.RETRIEVAL,
        ),
    )
    for error, code, stage in cases:
        assert isinstance(error, RetrievalError)
        assert error.code == code
        assert error.stage == stage


def test_error_messages_never_include_private_details() -> None:
    sensitive = "private CV text scope-dddddddddddddddddddddddddddddddd"
    error = EvidenceIntegrityError(document_id="doc-" + "a" * 32)
    try:
        raise error from RuntimeError(sensitive)
    except EvidenceIntegrityError as caught:
        assert sensitive not in str(caught)
        assert sensitive not in json.dumps(caught.info.as_dict())
        assert caught.info.document_id == "doc-" + "a" * 32
        assert caught.__cause__ is not None
        assert "secret" not in caught.info.message

    with pytest.raises(ValueError):
        RetrievalNotConfiguredError(RetrievalErrorCode.INVALID_QUERY)

    info = RetrievalErrorInfo(
        RetrievalErrorCode.INVALID_QUERY,
        RetrievalStage.VALIDATION,
        "The retrieval query is invalid.",
    )
    assert isinstance(info, RetrievalErrorInfo)
