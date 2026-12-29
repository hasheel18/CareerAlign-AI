"""Shared, fail-closed validation of opaque CV corpus namespaces.

Indexing, retrieval, deletion, and the reference vector-store adapter all
enforce the same namespace contract through this guard. It enforces interface
boundaries only: tokens are supplied by the trusted server side of a later
composition root. No authentication, token issuance, or candidate identity
mapping is performed here.
"""

from __future__ import annotations

from typing import Any

from backend.schemas.retrieval import CANDIDATE_SCOPE_PATTERN, CorpusNamespace

from .errors import InvalidScopeError

__all__ = ["require_cv_scope"]


def require_cv_scope(scope: Any) -> CorpusNamespace:
    """Return ``scope`` after validating it as an implemented CV namespace.

    Fails closed with a fixed, sanitized ``InvalidScopeError`` for missing,
    malformed, tampered, or reserved non-CV namespaces. The scope token never
    appears in the error message.
    """
    if (
        not isinstance(scope, CorpusNamespace)
        or not scope.is_implemented
        or not isinstance(scope.candidate_scope, str)
        or not CANDIDATE_SCOPE_PATTERN.fullmatch(scope.candidate_scope)
    ):
        raise InvalidScopeError()
    return scope
