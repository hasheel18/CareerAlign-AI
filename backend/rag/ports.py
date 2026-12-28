"""Narrow RAG-side ports for retrieval dependencies.

The ingestion layer never imports this module. Generators satisfy
``EmbeddingProfileProvider`` structurally by exposing a declarative
``EmbeddingProfile`` property derived from their own configuration.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from backend.schemas.retrieval import EmbeddingProfile

__all__ = ["EmbeddingProfileProvider"]


@runtime_checkable
class EmbeddingProfileProvider(Protocol):
    """Expose the declarative embedding configuration used by a generator."""

    @property
    def profile(self) -> EmbeddingProfile:
        """Return the generator's embedding profile (incomplete when unknown)."""
        ...
