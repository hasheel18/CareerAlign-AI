"""Phase 4 vector database adapters.

Backend modules are imported lazily by the factory so importing this package
never initializes a native library or client.
"""

from __future__ import annotations

from typing import Any

from ..store import VectorStore

BACKEND_NAMES: tuple[str, ...] = ("qdrant_local", "chroma", "faiss_cpu")

__all__ = ["BACKEND_NAMES", "build_adapter"]


def build_adapter(name: str, **config: Any) -> VectorStore:
    """Return a new adapter instance for an approved backend name."""
    if name == "qdrant_local":
        from .qdrant_local import QdrantLocalAdapter

        return QdrantLocalAdapter(**config)
    if name == "chroma":
        from .chroma import ChromaAdapter

        return ChromaAdapter(**config)
    if name == "faiss_cpu":
        from .faiss_cpu import FaissCpuAdapter

        return FaissCpuAdapter(**config)
    raise KeyError(f"unknown backend: {name}")
