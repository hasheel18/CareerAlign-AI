"""Shared, fail-closed validation of opaque CV and employer corpus namespaces.

Indexing, retrieval, deletion, and the reference vector-store adapter all
enforce the same namespace contract through these guards. They enforce interface
boundaries only: tokens are supplied by the trusted server side of a later
composition root. No authentication, token issuance, or candidate identity
mapping is performed here.
"""

from __future__ import annotations

from typing import Any

from backend.schemas.retrieval import (
    CANDIDATE_SCOPE_PATTERN,
    EMPLOYER_SCOPE_PATTERN,
    CorpusNamespace,
    CorpusScope,
)

from .errors import InvalidScopeError

__all__ = ["require_corpus_scope", "require_cv_scope", "require_employer_scope"]


def require_cv_scope(scope: Any) -> CorpusNamespace:
    """Return ``scope`` after validating it as an implemented CV namespace.

    Fails closed with a fixed, sanitized ``InvalidScopeError`` for missing,
    malformed, tampered, or reserved non-CV namespaces. The scope token never
    appears in the error message.
    """
    if (
        not isinstance(scope, CorpusNamespace)
        or scope.employer_scope is not None
        or not scope.is_implemented
        or not isinstance(scope.candidate_scope, str)
        or not CANDIDATE_SCOPE_PATTERN.fullmatch(scope.candidate_scope)
    ):
        raise InvalidScopeError()
    return scope


def require_employer_scope(scope: Any) -> CorpusNamespace:
    """Return ``scope`` after validating it as an implemented employer namespace.

    Fails closed with a fixed, sanitized ``InvalidScopeError`` for missing,
    malformed, tampered, or non-employer namespaces. The scope token never
    appears in the error message.
    """
    if (
        not isinstance(scope, CorpusNamespace)
        or scope.candidate_scope is not None
        or scope.corpus is not CorpusScope.EMPLOYER
        or not isinstance(scope.employer_scope, str)
        or not EMPLOYER_SCOPE_PATTERN.fullmatch(scope.employer_scope)
    ):
        raise InvalidScopeError()
    return scope


def require_corpus_scope(scope: Any) -> CorpusNamespace:
    """Return ``scope`` after validating it for its declared corpus."""
    if not isinstance(scope, CorpusNamespace):
        raise InvalidScopeError()
    if scope.corpus is CorpusScope.CV:
        return require_cv_scope(scope)
    if scope.corpus is CorpusScope.EMPLOYER:
        return require_employer_scope(scope)
    raise InvalidScopeError()
