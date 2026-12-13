"""Qdrant local persistent-mode adapter.

Only embedded ``QdrantClient(path=...)`` is used: no server, Docker, cloud, or
network access. Local mode performs exhaustive in-process search, and exact
search is requested where the client API supports it. Local mode is a Python
implementation intended for development and small-scale evaluation; its
behavior must not be presented as server-side indexed filtering performance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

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

__all__ = ["QdrantLocalAdapter"]

DEFAULT_COLLECTION = "careeralign_phase4"


class QdrantLocalAdapter:
    """VectorStore adapter backed by Qdrant's local persistent client."""

    def __init__(self, path: Path, collection: str = DEFAULT_COLLECTION) -> None:
        if not isinstance(path, Path):
            raise TypeError("path must be a Path")
        self._path = path
        self._collection = validate_collection_name(collection)
        self._client: QdrantClient | None = None
        self._vectors: FrozenVectorSet | None = None

    def build(self, vectors: FrozenVectorSet) -> None:
        """Create a fresh local collection and upsert the frozen vectors."""
        validate_vector_set(vectors)
        self._client = QdrantClient(path=str(self._path), check_compatibility=False)
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=models.VectorParams(
                size=vectors.dimensions,
                distance=models.Distance.COSINE,
            ),
        )
        points = [
            models.PointStruct(
                id=position,
                vector=vector.tolist(),
                payload=payload,
            )
            for position, (vector, payload) in enumerate(
                zip(vectors.passage_vectors, payloads(vectors))
            )
        ]
        self._client.upsert(
            collection_name=self._collection,
            points=points,
            wait=True,
        )
        self._vectors = vectors

    def open(self, vectors: FrozenVectorSet) -> None:
        """Reopen an existing local collection without rewriting it."""
        validate_vector_set(vectors)
        client = QdrantClient(path=str(self._path), check_compatibility=False)
        if not client.collection_exists(self._collection):
            client.close()
            raise RuntimeError(f"Qdrant collection does not exist: {self._collection}")
        self._client = client
        self._vectors = vectors

    def query(
        self,
        query_id: str,
        k: int,
        *,
        filters: MetadataFilter | None = None,
    ) -> tuple[VectorHit, ...]:
        """Return exact-scored top-k hits for a frozen query vector."""
        if self._client is None or self._vectors is None:
            raise RuntimeError("Qdrant adapter has not been built or opened")
        vector = query_vector(self._vectors, query_id)
        filter_conditions = conditions(filters)
        query_filter: models.Filter | None = None
        if filter_conditions:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key=field,
                        match=models.MatchValue(value=value),
                    )
                    for field, value in filter_conditions
                ]
            )

        # Request the full corpus so filtering cannot truncate eligible
        # candidates; the shared helper applies the final deterministic top-k.
        response = self._client.query_points(
            collection_name=self._collection,
            query=vector.tolist(),
            query_filter=query_filter,
            search_params=models.SearchParams(exact=True),
            limit=len(self._vectors.passage_ids),
            with_payload=True,
            with_vectors=False,
        )
        ids: list[str] = []
        scores: list[float] = []
        for point in response.points:
            payload = point.payload
            if not isinstance(payload, dict) or not isinstance(payload.get("passage_id"), str):
                raise ValueError("Qdrant point is missing a passage_id payload")
            ids.append(payload["passage_id"])
            scores.append(float(point.score))
        return rank_hits(
            ids,
            scores,
            k,
            eligible=eligible_ids(self._vectors, filters),
            require_eligible=True,
        )

    def close(self) -> None:
        """Release the embedded client."""
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> QdrantLocalAdapter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
