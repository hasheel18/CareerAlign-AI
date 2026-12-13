"""Frozen-vector contract for Phase 4 vector database evaluation.

Vector generation happens exactly once, here, through a caller-supplied model
that was already loaded with the approved Phase 3 formatting. The resulting
``FrozenVectorSet`` is immutable and is the only vector source injected into
every backend. Adapters never encode text or generate embeddings.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from experiments.embedding_evaluation.dataset import (
    PASSAGE_CATEGORIES,
    PASSAGE_ID_PATTERN,
    PROFILE_ID_PATTERN,
    QUERY_ID_PATTERN,
    EmbeddingDataset,
    fingerprint_dataset,
)
from experiments.embedding_evaluation.formatting import MINILM_MODEL_ID, get_spec
from experiments.embedding_evaluation.models import (
    EmbeddingModel,
    get_candidate,
    with_resolved_revision,
)

FROZEN_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
NORM_TOLERANCE = 1e-6

__all__ = [
    "FROZEN_CANDIDATE",
    "FROZEN_ENCODER",
    "FROZEN_REVISION",
    "FrozenEncoder",
    "FrozenVectorSet",
    "PassageMetadata",
    "frozen_vectors_from_model",
]


def _require_non_empty(value: Any, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")


@dataclass(frozen=True)
class FrozenEncoder:
    """Identity and formatting of the one frozen embedding configuration."""

    model_id: str
    revision: str
    query_prefix: str
    passage_prefix: str
    max_tokens: int

    def __post_init__(self) -> None:
        _require_non_empty(self.model_id, "model_id")
        _require_non_empty(self.revision, "revision")
        if not isinstance(self.query_prefix, str) or not isinstance(self.passage_prefix, str):
            raise ValueError("prefixes must be strings")
        if (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer")

    def as_dict(self) -> dict[str, Any]:
        """Return a canonical identity description."""
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
            "max_tokens": self.max_tokens,
        }


_SPEC = get_spec(MINILM_MODEL_ID)
FROZEN_ENCODER = FrozenEncoder(
    model_id=MINILM_MODEL_ID,
    revision=FROZEN_REVISION,
    query_prefix=_SPEC.query_prefix,
    passage_prefix=_SPEC.passage_prefix,
    max_tokens=_SPEC.max_tokens,
)
FROZEN_CANDIDATE = with_resolved_revision(
    get_candidate("all-minilm-l6-v2"), FROZEN_REVISION
)


@dataclass(frozen=True)
class PassageMetadata:
    """Existing Phase 3 passage fields retained as backend payload metadata."""

    source_profile_id: str
    category: str
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.source_profile_id, str) or not PROFILE_ID_PATTERN.fullmatch(
            self.source_profile_id
        ):
            raise ValueError("source_profile_id is invalid")
        if self.category not in PASSAGE_CATEGORIES:
            raise ValueError("passage category is invalid")
        _require_non_empty(self.text, "text")

    def as_dict(self) -> dict[str, str]:
        """Return the metadata as plain strings."""
        return {
            "source_profile_id": self.source_profile_id,
            "category": self.category,
            "text": self.text,
        }


def _validated_ids(raw: Any, pattern: Any, label: str) -> tuple[str, ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, tuple):
        raise ValueError(f"{label} must be a tuple of IDs")
    if not raw:
        raise ValueError(f"{label} must not be empty")
    seen: set[str] = set()
    result: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not pattern.fullmatch(item):
            raise ValueError(f"{label} contains an invalid ID: {item!r}")
        if item in seen:
            raise ValueError(f"{label} contains a duplicate ID: {item}")
        seen.add(item)
        result.append(item)
    if tuple(result) != tuple(sorted(result)):
        raise ValueError(f"{label} must be sorted by ID")
    return tuple(result)


def _validated_matrix(raw: Any, expected_rows: int, label: str) -> np.ndarray:
    try:
        matrix = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not an array") from exc
    if matrix.ndim != 2 or matrix.shape[0] != expected_rows or matrix.shape[1] < 1:
        raise ValueError(f"{label} must be a 2-D array with {expected_rows} rows")
    if np.iscomplexobj(matrix) or matrix.dtype.kind not in "fiu":
        raise ValueError(f"{label} must contain real numeric values")
    matrix = np.array(matrix, dtype=np.float64, copy=True, order="C")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{label} contains NaN or infinite values")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError(f"{label} contains a zero-norm vector")
    if not np.all(np.isclose(norms, 1.0, atol=NORM_TOLERANCE, rtol=0.0)):
        raise ValueError(f"{label} vectors must be L2-normalized")
    matrix.setflags(write=False)
    return matrix


@dataclass(frozen=True)
class FrozenVectorSet:
    """Immutable, precomputed query and passage vectors shared by all backends."""

    encoder: FrozenEncoder
    dataset_id: str
    dataset_version: int
    dataset_fingerprint: str
    passage_ids: tuple[str, ...]
    query_ids: tuple[str, ...]
    passage_vectors: np.ndarray
    query_vectors: np.ndarray
    passage_metadata: tuple[PassageMetadata, ...]
    fingerprint: str = field(default="")

    def __post_init__(self) -> None:
        if self.encoder != FROZEN_ENCODER:
            raise ValueError("only the approved frozen encoder configuration is allowed")
        _require_non_empty(self.dataset_id, "dataset_id")
        if (
            isinstance(self.dataset_version, bool)
            or not isinstance(self.dataset_version, int)
            or self.dataset_version < 1
        ):
            raise ValueError("dataset_version must be a positive integer")
        _require_non_empty(self.dataset_fingerprint, "dataset_fingerprint")

        passage_ids = _validated_ids(self.passage_ids, PASSAGE_ID_PATTERN, "passage_ids")
        query_ids = _validated_ids(self.query_ids, QUERY_ID_PATTERN, "query_ids")
        passage_vectors = _validated_matrix(
            self.passage_vectors, len(passage_ids), "passage_vectors"
        )
        query_vectors = _validated_matrix(self.query_vectors, len(query_ids), "query_vectors")
        if passage_vectors.shape[1] != query_vectors.shape[1]:
            raise ValueError("query and passage vector dimensions differ")

        if not isinstance(self.passage_metadata, tuple):
            raise ValueError("passage_metadata must be a tuple")
        if len(self.passage_metadata) != len(passage_ids):
            raise ValueError("passage_metadata must align with passage_ids")
        for metadata in self.passage_metadata:
            if not isinstance(metadata, PassageMetadata):
                raise ValueError("passage_metadata entries must be PassageMetadata")

        object.__setattr__(self, "passage_ids", passage_ids)
        object.__setattr__(self, "query_ids", query_ids)
        object.__setattr__(self, "passage_vectors", passage_vectors)
        object.__setattr__(self, "query_vectors", query_vectors)
        object.__setattr__(self, "fingerprint", self._compute_fingerprint())

    @property
    def dimensions(self) -> int:
        """Return the shared embedding dimension."""
        return int(self.passage_vectors.shape[1])

    def _compute_fingerprint(self) -> str:
        payload = {
            "encoder": self.encoder.as_dict(),
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "dataset_fingerprint": self.dataset_fingerprint,
            "passage_ids": list(self.passage_ids),
            "query_ids": list(self.query_ids),
            "passage_metadata": [item.as_dict() for item in self.passage_metadata],
            "passage_vectors": np.ascontiguousarray(self.passage_vectors).tobytes().hex(),
            "query_vectors": np.ascontiguousarray(self.query_vectors).tobytes().hex(),
        }
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return "vdb-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        """Return metadata suitable for run records (vectors are excluded)."""
        return {
            "encoder": self.encoder.as_dict(),
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "dataset_fingerprint": self.dataset_fingerprint,
            "passage_count": len(self.passage_ids),
            "query_count": len(self.query_ids),
            "dimensions": self.dimensions,
            "fingerprint": self.fingerprint,
        }


def _normalized_copy(raw: Any, expected_rows: int, label: str) -> np.ndarray:
    try:
        matrix = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not an array") from exc
    if matrix.ndim != 2 or matrix.shape[0] != expected_rows or matrix.shape[1] < 1:
        raise ValueError(f"{label} must be a 2-D array with {expected_rows} rows")
    if np.iscomplexobj(matrix) or matrix.dtype.kind not in "fiu":
        raise ValueError(f"{label} must contain real numeric values")
    matrix = np.array(matrix, dtype=np.float64, copy=True, order="C")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{label} contains NaN or infinite values")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError(f"{label} contains a zero-norm vector")
    return matrix / norms


def frozen_vectors_from_model(
    dataset: EmbeddingDataset,
    model: EmbeddingModel,
    *,
    encoder: FrozenEncoder = FROZEN_ENCODER,
) -> FrozenVectorSet:
    """Encode the dataset once through an already-loaded frozen model.

    The caller is responsible for loading ``model`` with the Phase 3
    ``formatter_for(FROZEN_CANDIDATE)``. This function never loads weights,
    applies formatting, or encodes text on behalf of a backend.
    """
    if not isinstance(dataset, EmbeddingDataset):
        raise TypeError("dataset must be an EmbeddingDataset")
    if not isinstance(model, EmbeddingModel):
        raise TypeError("model must satisfy the EmbeddingModel protocol")
    if encoder != FROZEN_ENCODER:
        raise ValueError("only the approved frozen encoder configuration is allowed")

    corpus = tuple(sorted(dataset.corpus, key=lambda item: item.passage_id))
    queries = tuple(sorted(dataset.queries, key=lambda item: item.query_id))
    if not corpus or not queries:
        raise ValueError("dataset corpus and queries must not be empty")

    raw_passages = model.encode([item.text for item in corpus], role="passage")
    raw_queries = model.encode([item.text for item in queries], role="query")
    passage_vectors = _normalized_copy(raw_passages, len(corpus), "passage embeddings")
    query_vectors = _normalized_copy(raw_queries, len(queries), "query embeddings")
    if passage_vectors.shape[1] != query_vectors.shape[1]:
        raise ValueError("query and passage embedding dimensions differ")

    return FrozenVectorSet(
        encoder=encoder,
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        dataset_fingerprint=fingerprint_dataset(dataset),
        passage_ids=tuple(item.passage_id for item in corpus),
        query_ids=tuple(item.query_id for item in queries),
        passage_vectors=passage_vectors,
        query_vectors=query_vectors,
        passage_metadata=tuple(
            PassageMetadata(
                source_profile_id=item.source_profile_id,
                category=item.category,
                text=item.text,
            )
            for item in corpus
        ),
    )
