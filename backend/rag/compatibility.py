"""Provider-neutral validation of generator and index embedding descriptors."""

from __future__ import annotations

from backend.schemas.retrieval import (
    EmbeddingCompatibility,
    validate_embedding_compatibility,
)

from .errors import EmbeddingIncompatibleError
from .ports import ChunkVectorStore, EmbeddingProfileProvider

__all__ = ["validate_store_compatibility"]


def validate_store_compatibility(
    embedder: EmbeddingProfileProvider,
    store: ChunkVectorStore,
) -> EmbeddingCompatibility:
    """Validate a generator profile against the complete store descriptor.

    Fails closed with a sanitized ``EmbeddingIncompatibleError`` when either
    descriptor is incomplete or any of the eight compatibility properties
    differs. No descriptor values are included in the raised error message.
    """
    try:
        return validate_embedding_compatibility(store.compatibility, embedder.profile)
    except (ValueError, TypeError, AttributeError) as exc:
        raise EmbeddingIncompatibleError() from exc
