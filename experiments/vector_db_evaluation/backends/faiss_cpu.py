"""CPU-only FAISS IndexFlatIP adapter.

IndexFlatIP performs exact inner-product search, subject to FAISS's float32
precision. FAISS stores no metadata, so passage payloads are kept in a
canonical sidecar file for persistence round-trips. Metadata filtering is
applied around the full index search by the shared ranking helper.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from experiments.embedding_evaluation.results import canonical_json

from ..filters import MetadataFilter
from ..store import VectorHit
from ..vectors import FrozenVectorSet
from .base import (
    eligible_ids,
    query_vector,
    rank_hits,
    validate_vector_set,
)

__all__ = ["FaissCpuAdapter"]


class FaissCpuAdapter:
    """VectorStore adapter backed by a CPU-only exact inner-product index."""

    def __init__(self, path: Path | None = None) -> None:
        if path is not None and not isinstance(path, Path):
            raise TypeError("path must be a Path or None")
        self._path = path
        self._index: Any = None
        self._vectors: FrozenVectorSet | None = None

    def build(self, vectors: FrozenVectorSet) -> None:
        """Build a flat exact index from the frozen vectors only."""
        validate_vector_set(vectors)
        self._index = faiss.IndexFlatIP(vectors.dimensions)
        matrix = np.ascontiguousarray(vectors.passage_vectors, dtype=np.float32)
        self._index.add(matrix)
        self._vectors = vectors

    def save(self) -> None:
        """Persist the index and a canonical metadata sidecar."""
        if self._path is None or self._index is None or self._vectors is None:
            raise RuntimeError("adapter must have a path and a built index")
        self._path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self._path / "index.faiss"))
        metadata = {
            "fingerprint": self._vectors.fingerprint,
            "passage_ids": list(self._vectors.passage_ids),
            "dimensions": self._vectors.dimensions,
        }
        (self._path / "metadata.json").write_text(
            canonical_json(metadata), encoding="utf-8"
        )

    def open(self, vectors: FrozenVectorSet) -> None:
        """Reopen a persisted index and verify it matches the frozen set."""
        validate_vector_set(vectors)
        if self._path is None:
            raise RuntimeError("adapter has no persistence path")
        index = faiss.read_index(str(self._path / "index.faiss"))
        if not isinstance(index, faiss.IndexFlatIP):
            raise ValueError("persisted index is not an IndexFlatIP")
        metadata = json.loads(
            (self._path / "metadata.json").read_text(encoding="utf-8")
        )
        if metadata.get("fingerprint") != vectors.fingerprint:
            raise ValueError("persisted index fingerprint does not match frozen vectors")
        if list(metadata.get("passage_ids", ())) != list(vectors.passage_ids):
            raise ValueError("persisted passage IDs do not match frozen vectors")
        if metadata.get("dimensions") != vectors.dimensions:
            raise ValueError("persisted index dimensions do not match frozen vectors")
        self._index = index
        self._vectors = vectors

    def query(
        self,
        query_id: str,
        k: int,
        *,
        filters: MetadataFilter | None = None,
    ) -> tuple[VectorHit, ...]:
        """Return deterministic top-k hits over the full eligible candidate set."""
        if self._index is None or self._vectors is None:
            raise RuntimeError("FAISS adapter has not been built or opened")
        eligible = eligible_ids(self._vectors, filters)
        if not eligible:
            return ()
        vector = query_vector(self._vectors, query_id)
        query_matrix = np.ascontiguousarray(vector.reshape(1, -1), dtype=np.float32)
        scores, indices = self._index.search(
            query_matrix, len(self._vectors.passage_ids)
        )
        ids: list[str] = []
        values: list[float] = []
        for score, index in zip(scores[0], indices[0]):
            position = int(index)
            if position < 0 or position >= len(self._vectors.passage_ids):
                continue
            ids.append(self._vectors.passage_ids[position])
            values.append(float(score))
        return rank_hits(ids, values, k, eligible=eligible)

    def close(self) -> None:
        """Release the in-memory index reference."""
        self._index = None
