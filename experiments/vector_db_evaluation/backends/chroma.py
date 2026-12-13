"""ChromaDB PersistentClient adapter.

ChromaDB uses HNSW approximate nearest-neighbour search. Candidate retrieval is
therefore not guaranteed to be exact; results are re-ranked deterministically
by the shared helper, and any approximation loss is reported as a measured
delta rather than assumed away. No embedding function is supplied: vectors come
only from the frozen set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

from ..filters import MetadataFilter
from ..store import VectorHit
from ..vectors import FrozenVectorSet
from .base import (
    conditions,
    eligible_ids,
    payloads,
    query_vector,
    rank_hits,
    validate_collection_name,
    validate_vector_set,
)

__all__ = ["ChromaAdapter"]

DEFAULT_COLLECTION = "careeralign_phase4"


def _where(filter_conditions: tuple[tuple[str, str], ...]) -> dict[str, Any] | None:
    if not filter_conditions:
        return None
    clauses = [{field: value} for field, value in filter_conditions]
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class ChromaAdapter:
    """VectorStore adapter backed by an embedded persistent Chroma client."""

    def __init__(self, path: Path, collection: str = DEFAULT_COLLECTION) -> None:
        if not isinstance(path, Path):
            raise TypeError("path must be a Path")
        self._path = path
        self._collection = validate_collection_name(collection)
        self._client: Any = None
        self._stored: Any = None
        self._vectors: FrozenVectorSet | None = None

    def build(self, vectors: FrozenVectorSet) -> None:
        """Create a fresh collection and add the frozen vectors and payloads."""
        validate_vector_set(vectors)
        self._client = chromadb.PersistentClient(
            path=str(self._path),
            settings=Settings(anonymized_telemetry=False),
        )
        existing = {item.name for item in self._client.list_collections()}
        if self._collection in existing:
            self._client.delete_collection(self._collection)
        self._stored = self._client.create_collection(
            name=self._collection,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        self._stored.add(
            ids=list(vectors.passage_ids),
            embeddings=[vector.tolist() for vector in vectors.passage_vectors],
            metadatas=list(payloads(vectors)),
        )
        self._vectors = vectors

    def open(self, vectors: FrozenVectorSet) -> None:
        """Reopen an existing persisted collection without rewriting it."""
        validate_vector_set(vectors)
        client = chromadb.PersistentClient(
            path=str(self._path),
            settings=Settings(anonymized_telemetry=False),
        )
        self._stored = client.get_collection(self._collection, embedding_function=None)
        self._client = client
        self._vectors = vectors

    def query(
        self,
        query_id: str,
        k: int,
        *,
        filters: MetadataFilter | None = None,
    ) -> tuple[VectorHit, ...]:
        """Return deterministic top-k hits using cosine score conversion."""
        if self._stored is None or self._vectors is None:
            raise RuntimeError("Chroma adapter has not been built or opened")
        eligible = eligible_ids(self._vectors, filters)
        if not eligible:
            return ()
        vector = query_vector(self._vectors, query_id)
        # Request the full eligible candidate set; metadata filtering and the
        # deterministic top-k are then applied in the shared helper.
        n_results = min(len(self._vectors.passage_ids), len(eligible))
        result = self._stored.query(
            query_embeddings=[vector.tolist()],
            n_results=n_results,
            where=_where(conditions(filters)),
            include=["metadatas", "distances"],
        )
        ids = list((result.get("ids") or [[]])[0])
        distances = list((result.get("distances") or [[]])[0])
        scores = [
            max(-1.0, min(1.0, 1.0 - float(distance))) for distance in distances
        ]
        return rank_hits(ids, scores, k, eligible=eligible, require_eligible=True)

    def close(self) -> None:
        """Release references; Chroma's embedded client has no close method."""
        self._stored = None
        self._client = None

    def __enter__(self) -> ChromaAdapter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
