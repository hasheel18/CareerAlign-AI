"""Scope-bound deletion of indexed CV evidence documents.

Deletion is a storage-level operation on one caller-supplied, server-owned
``CorpusNamespace``. It performs no embedding, issues no scopes, and provides
no transactional replacement or rollback guarantees.
"""

from __future__ import annotations

from typing import Any

from backend.schemas.ingestion import DOCUMENT_ID_PATTERN

from .adapters.base import translate_store_error
from .errors import (
    InvalidQueryError,
    RetrievalError,
    RetrievalErrorCode,
    RetrievalNotConfiguredError,
)
from .ports import ChunkVectorStore
from .scope import require_cv_scope

__all__ = ["delete_cv_document"]


def delete_cv_document(
    *,
    scope: Any,
    document_id: Any,
    store: Any,
) -> None:
    """Delete ``document_id`` only within the explicitly supplied CV scope.

    Validation order is scope, document ID, store capability, then storage
    deletion. The exact ``CorpusNamespace`` is passed unchanged to
    ``ChunkVectorStore.delete``; the scope token is never serialized.
    """
    try:
        bound_scope = require_cv_scope(scope)
        if (
            not isinstance(document_id, str)
            or not DOCUMENT_ID_PATTERN.fullmatch(document_id)
        ):
            raise InvalidQueryError()
        if not isinstance(store, ChunkVectorStore):
            raise RetrievalNotConfiguredError(
                RetrievalErrorCode.STORE_NOT_CONFIGURED
            )
        store.delete(bound_scope, document_id)
    except RetrievalError:
        raise
    except Exception as exc:
        raise translate_store_error(exc) from exc
