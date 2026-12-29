"""Focused tests for the shared CV scope guard and early retrieval rejection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from backend.rag import ChunkRetriever
from backend.rag.errors import InvalidScopeError, RetrievalErrorCode
from backend.rag.scope import require_cv_scope
from backend.schemas.retrieval import CorpusNamespace, CorpusScope, EmbeddingProfile

from conftest import (
    CANDIDATE_SCOPE,
    COMPATIBILITY,
    FORMAT,
    IDENTITY,
    make_query,
    make_scope,
)


def _invalid_scopes() -> list[Any]:
    tampered = make_scope()
    object.__setattr__(tampered, "candidate_scope", None)
    uppercase = make_scope()
    object.__setattr__(uppercase, "candidate_scope", "scope-" + "A" * 32)
    blank = make_scope()
    object.__setattr__(blank, "candidate_scope", "")
    return [
        None,
        "scope-" + "a" * 32,
        CorpusNamespace(CorpusScope.EMPLOYER, None),
        CorpusNamespace(CorpusScope.JOB_DESCRIPTION, None),
        tampered,
        uppercase,
        blank,
    ]


@pytest.mark.parametrize("scope", _invalid_scopes(), ids=[
    "none", "string", "employer", "job_description", "tampered_none", "uppercase", "blank"
])
def test_require_cv_scope_rejects_invalid_or_reserved_namespaces(scope: Any) -> None:
    with pytest.raises(InvalidScopeError) as exc:
        require_cv_scope(scope)
    assert exc.value.code == RetrievalErrorCode.INVALID_SCOPE
    assert CANDIDATE_SCOPE not in str(exc.value)
    assert str(exc.value) == "The retrieval corpus scope is invalid."


def test_require_cv_scope_returns_valid_cv_namespace_unchanged() -> None:
    scope = make_scope()
    assert require_cv_scope(scope) is scope
    assert require_cv_scope(scope).candidate_scope == CANDIDATE_SCOPE


class _RecordingEmbedder:
    """Embedder double with an intentionally incomplete profile."""

    def __init__(self) -> None:
        self.identity = IDENTITY
        self.profile = EmbeddingProfile(embedding=IDENTITY, formatting=FORMAT)
        self.calls: list[tuple[tuple[str, ...], str]] = []

    def embed(self, texts: Sequence[str], *, role: str) -> np.ndarray:
        self.calls.append((tuple(texts), role))
        return np.array([[1.0, 0.0, 0.0, 0.0]] * len(texts), dtype=np.float64)


class _RecordingStore:
    """Store double recording search and resolve attempts."""

    def __init__(self) -> None:
        self.compatibility = COMPATIBILITY
        self.search_calls: list[Any] = []
        self.resolve_calls: list[Any] = []

    def upsert(self, scope, chunks, vectors, metadata):
        raise NotImplementedError

    def delete(self, scope, document_id):
        raise NotImplementedError

    def search(self, vector, *, scope, top_k, filters=None):
        self.search_calls.append(scope)
        return ()

    def resolve(self, chunk_ids, *, scope):
        self.resolve_calls.append(scope)
        return ()


@pytest.mark.parametrize("scope", _invalid_scopes(), ids=[
    "none", "string", "employer", "job_description", "tampered_none", "uppercase", "blank"
])
def test_retriever_rejects_invalid_scope_before_compatibility_embedding_and_store(
    scope: Any,
) -> None:
    embedder = _RecordingEmbedder()
    store = _RecordingStore()
    retriever = ChunkRetriever(embedder=embedder, store=store)
    query = make_query()
    object.__setattr__(query, "scope", scope)

    with pytest.raises(InvalidScopeError) as exc:
        retriever.retrieve(query)
    assert exc.value.code == RetrievalErrorCode.INVALID_SCOPE
    assert embedder.calls == []
    assert store.search_calls == []
    assert store.resolve_calls == []
