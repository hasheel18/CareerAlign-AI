"""Focused tests for scope-bound CV document deletion."""

from __future__ import annotations

from typing import Any

import pytest

from backend.rag import delete_cv_document
from backend.rag.errors import (
    InvalidQueryError,
    InvalidScopeError,
    RetrievalError,
    RetrievalErrorCode,
    RetrievalFailedError,
    RetrievalNotConfiguredError,
)
from backend.rag.ports import ChunkVectorStore
from backend.schemas.retrieval import CorpusNamespace, CorpusScope

from conftest import CANDIDATE_SCOPE, DOC_ID, RecordingDeleteStore, make_scope


def _invalid_scopes() -> list[Any]:
    tampered = make_scope()
    object.__setattr__(tampered, "candidate_scope", None)
    return [
        None,
        "scope-" + "a" * 32,
        CorpusNamespace(CorpusScope.EMPLOYER, None),
        CorpusNamespace(CorpusScope.JOB_DESCRIPTION, None),
        tampered,
    ]


@pytest.mark.parametrize("scope", _invalid_scopes(), ids=[
    "none", "string", "employer", "job_description", "tampered_none"
])
def test_delete_cv_document_rejects_invalid_scope_before_store(scope: Any) -> None:
    store = RecordingDeleteStore()
    with pytest.raises(InvalidScopeError) as exc:
        delete_cv_document(scope=scope, document_id=DOC_ID, store=store)
    assert exc.value.code == RetrievalErrorCode.INVALID_SCOPE
    assert CANDIDATE_SCOPE not in str(exc.value)
    assert store.delete_calls == []


@pytest.mark.parametrize("document_id", [
    None,
    "",
    "doc-short",
    "doc-" + "A" * 32,
    "chk-" + "a" * 16,
    123,
], ids=["none", "blank", "short", "uppercase", "chunk_id", "int"])
def test_delete_cv_document_rejects_invalid_document_id_before_store(
    document_id: Any,
) -> None:
    store = RecordingDeleteStore()
    with pytest.raises(InvalidQueryError) as exc:
        delete_cv_document(scope=make_scope(), document_id=document_id, store=store)
    assert exc.value.code == RetrievalErrorCode.INVALID_QUERY
    assert store.delete_calls == []


@pytest.mark.parametrize(
    ("scope", "document_id", "store", "expected_code"),
    [
        (None, "bad-id", object(), RetrievalErrorCode.INVALID_SCOPE),
        (
            CorpusNamespace(CorpusScope.EMPLOYER, None),
            None,
            object(),
            RetrievalErrorCode.INVALID_SCOPE,
        ),
        (make_scope(), "bad-id", object(), RetrievalErrorCode.INVALID_QUERY),
        (make_scope(), None, object(), RetrievalErrorCode.INVALID_QUERY),
    ],
    ids=[
        "scope_before_id_and_store",
        "reserved_scope_before_id_and_store",
        "id_before_store_missing",
        "id_none_before_store_missing",
    ],
)
def test_delete_cv_document_validation_precedence(
    scope: Any,
    document_id: Any,
    store: Any,
    expected_code: RetrievalErrorCode,
) -> None:
    with pytest.raises(RetrievalError) as exc:
        delete_cv_document(scope=scope, document_id=document_id, store=store)
    assert exc.value.code == expected_code


def test_delete_cv_document_requires_chunk_vector_store() -> None:
    with pytest.raises(RetrievalNotConfiguredError) as exc:
        delete_cv_document(scope=make_scope(), document_id=DOC_ID, store=object())
    assert exc.value.code == RetrievalErrorCode.STORE_NOT_CONFIGURED
    assert isinstance(RecordingDeleteStore(), ChunkVectorStore)


def test_delete_cv_document_passes_exact_scope_and_document_id() -> None:
    scope = make_scope()
    store = RecordingDeleteStore()
    assert delete_cv_document(scope=scope, document_id=DOC_ID, store=store) is None
    assert len(store.delete_calls) == 1
    called_scope, called_id = store.delete_calls[0]
    assert called_scope is scope
    assert called_id == DOC_ID


def test_delete_cv_document_translates_unexpected_store_errors_safely() -> None:
    marker = f"private CV text {CANDIDATE_SCOPE}"
    store = RecordingDeleteStore(delete_error=RuntimeError(marker))
    with pytest.raises(RetrievalFailedError) as exc:
        delete_cv_document(scope=make_scope(), document_id=DOC_ID, store=store)
    assert exc.value.code == RetrievalErrorCode.RETRIEVAL_FAILED
    assert marker not in str(exc.value)
    assert exc.value.__cause__ is not None
    assert marker in str(exc.value.__cause__)
    assert len(store.delete_calls) == 1


def test_delete_cv_document_preserves_sanitized_retrieval_errors() -> None:
    existing = InvalidScopeError()
    store = RecordingDeleteStore(delete_error=existing)
    with pytest.raises(InvalidScopeError) as exc:
        delete_cv_document(scope=make_scope(), document_id=DOC_ID, store=store)
    assert exc.value is existing
    assert len(store.delete_calls) == 1
