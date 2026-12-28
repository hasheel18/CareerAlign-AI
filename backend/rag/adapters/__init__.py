"""Provider-neutral adapter helpers and the in-memory reference adapter.

No production vector database or embedding model is selected by this package.
"""

from __future__ import annotations

from .base import ensure_deterministic_hits, translate_store_error
from .in_memory import InMemoryChunkVectorStore

__all__ = [
    "InMemoryChunkVectorStore",
    "ensure_deterministic_hits",
    "translate_store_error",
]
