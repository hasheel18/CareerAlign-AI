"""In-memory, NumPy-exact reference adapter for retrieval interfaces.

This adapter is a deterministic reference implementation for contract and
integration testing. It is **not** a production vector database: it has no
persistence, no native index, no model loading, no network access, and no
production backend selection. All records are partitioned by
``(corpus, candidate_scope)``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.schemas.ingestion import (
    CHUNK_ID_PATTERN,
    DOCUMENT_ID_PATTERN,
    Chunk,
    ChunkMetadata,
    IndexingReceipt,
    SourceType,
)
from backend.schemas.retrieval import (
    CANDIDATE_SCOPE_PATTERN,
    MAX_TOP_K,
    CorpusNamespace,
    CorpusScope,
    EmbeddingCompatibility,
    RetrievalFilter,
    SimilarityMetric,
    VectorMatch,
)

from ..errors import (
    EmbeddingFailedError,
    EvidenceIntegrityError,
    InvalidFilterError,
    InvalidQueryError,
    InvalidScopeError,
    RetrievalError,
    RetrievalFailedError,
)
from ..ports import ChunkResolver, ChunkVectorStore
from .base import ensure_deterministic_hits, translate_store_error

NORM_TOLERANCE = 1e-6
_SCORE_TOLERANCE = 1e-9

__all__ = ["NORM_TOLERANCE", "InMemoryChunkVectorStore"]


@dataclass(frozen=True)
class _StoredRecord:
    """One scope-partitioned chunk, payload metadata, and read-only vector."""

    chunk: Chunk
    metadata: ChunkMetadata
    vector: np.ndarray


def _require_scope(scope: Any) -> tuple[CorpusScope, str]:
    if (
        not isinstance(scope, CorpusNamespace)
        or not scope.is_implemented
        or not isinstance(scope.candidate_scope, str)
        or not CANDIDATE_SCOPE_PATTERN.fullmatch(scope.candidate_scope)
    ):
        raise InvalidScopeError()
    return (scope.corpus, scope.candidate_scope)


def _require_top_k(top_k: Any) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
        raise InvalidQueryError()
    return top_k


def _require_filters(filters: Any) -> RetrievalFilter | None:
    if filters is not None and not isinstance(filters, RetrievalFilter):
        raise InvalidFilterError()
    return filters


def _copy_read_only(raw: np.ndarray, dimension: int) -> np.ndarray:
    """Validate a real, finite 2-D float64 matrix with exactly ``dimension`` columns."""
    if not isinstance(raw, np.ndarray) or raw.ndim != 2 or raw.shape[1] != dimension:
        raise EmbeddingFailedError()
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise EmbeddingFailedError()
    matrix = np.array(raw, dtype=np.float64, copy=True, order="C")
    if not np.all(np.isfinite(matrix)):
        raise EmbeddingFailedError()
    matrix.setflags(write=False)
    return matrix


def _query_vector(raw: np.ndarray, dimension: int) -> np.ndarray:
    """Validate and return a read-only 1-D float64 query vector."""
    if not isinstance(raw, np.ndarray):
        raise EmbeddingFailedError()
    if raw.ndim == 2:
        if raw.shape[0] != 1 or raw.shape[1] != dimension:
            raise EmbeddingFailedError()
        vector = raw[0]
    elif raw.ndim == 1:
        if raw.shape[0] != dimension:
            raise EmbeddingFailedError()
        vector = raw
    else:
        raise EmbeddingFailedError()
    if np.iscomplexobj(vector) or not np.issubdtype(vector.dtype, np.number):
        raise EmbeddingFailedError()
    result = np.array(vector, dtype=np.float64, copy=True, order="C")
    if not np.all(np.isfinite(result)):
        raise EmbeddingFailedError()
    result.setflags(write=False)
    return result


def _non_zero(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise EmbeddingFailedError()
    return norms


def _is_normalized(matrix: np.ndarray) -> bool:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return bool(
        np.all(np.isfinite(norms))
        and np.all(norms > 0)
        and np.all(np.isclose(norms, 1.0, atol=NORM_TOLERANCE, rtol=0.0))
    )


def _normalized(matrix: np.ndarray, norms: np.ndarray) -> np.ndarray:
    result = matrix / norms
    if not np.all(np.isfinite(result)):
        raise EmbeddingFailedError()
    return result


class InMemoryChunkVectorStore:
    """Namespace-partitioned exact vector store and chunk resolver."""

    def __init__(self, compatibility: EmbeddingCompatibility) -> None:
        if not isinstance(compatibility, EmbeddingCompatibility) or not (
            compatibility.is_complete
        ):
            raise ValueError("compatibility must be a complete EmbeddingCompatibility")
        self._compatibility = compatibility
        self._records: dict[
            tuple[CorpusScope, str], dict[str, _StoredRecord]
        ] = {}

    @property
    def compatibility(self) -> EmbeddingCompatibility:
        """Return the complete embedding descriptor declared for this store."""
        return self._compatibility

    def upsert(
        self,
        scope: CorpusNamespace,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        metadata: Sequence[ChunkMetadata],
    ) -> IndexingReceipt:
        """Validate the entire batch before modifying the scoped partition."""
        try:
            key = _require_scope(scope)
            if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
                raise EvidenceIntegrityError()
            if isinstance(metadata, (str, bytes)) or not isinstance(metadata, Sequence):
                raise EvidenceIntegrityError()
            if not chunks or len(chunks) != len(metadata):
                raise EvidenceIntegrityError()

            dimension = self._compatibility.embedding.dimension
            matrix = _copy_read_only(vectors, dimension)
            if matrix.shape[0] != len(chunks):
                raise EvidenceIntegrityError()
            _non_zero(matrix)
            if (
                self._compatibility.metric == SimilarityMetric.DOT_NORMALIZED
                and not _is_normalized(matrix)
            ):
                raise EmbeddingFailedError()

            document_id = chunks[0].document_id
            if not DOCUMENT_ID_PATTERN.fullmatch(document_id):
                raise EvidenceIntegrityError()

            prepared: list[_StoredRecord] = []
            seen: set[str] = set()
            for position, (chunk, meta) in enumerate(zip(chunks, metadata)):
                if not isinstance(chunk, Chunk) or not isinstance(meta, ChunkMetadata):
                    raise EvidenceIntegrityError()
                if chunk.document_id != document_id or meta.document_id != document_id:
                    raise EvidenceIntegrityError()
                if (
                    chunk.chunk_id != meta.chunk_id
                    or chunk.chunk_index != position
                    or meta.chunk_index != position
                    or chunk.source_type.value != meta.source_type
                    or meta.source_type != SourceType.CV.value
                    or meta.source_blocks != ",".join(chunk.source_blocks)
                ):
                    raise EvidenceIntegrityError()
                if not CHUNK_ID_PATTERN.fullmatch(chunk.chunk_id) or chunk.chunk_id in seen:
                    raise EvidenceIntegrityError()
                seen.add(chunk.chunk_id)
                actual_sha256 = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
                if chunk.content_sha256 != actual_sha256 or meta.content_sha256 != actual_sha256:
                    raise EvidenceIntegrityError()
                prepared.append(
                    _StoredRecord(chunk=chunk, metadata=meta, vector=matrix[position])
                )

            # All validation passed; only now mutate storage.
            partition = self._records.setdefault(key, {})
            for record in prepared:
                partition[record.chunk.chunk_id] = record
            return IndexingReceipt(
                document_id=document_id,
                indexed_chunk_ids=tuple(record.chunk.chunk_id for record in prepared),
                embedding=self._compatibility.embedding,
            )
        except RetrievalError:
            raise
        except Exception as exc:
            raise translate_store_error(exc) from exc

    def delete(self, scope: CorpusNamespace, document_id: str) -> None:
        """Remove all records for ``document_id`` within ``scope``."""
        try:
            key = _require_scope(scope)
            if (
                not isinstance(document_id, str)
                or not DOCUMENT_ID_PATTERN.fullmatch(document_id)
            ):
                raise InvalidQueryError()
            partition = self._records.get(key)
            if partition is None:
                return
            for chunk_id in [
                item_id
                for item_id, record in partition.items()
                if record.chunk.document_id == document_id
            ]:
                del partition[chunk_id]
            if not partition:
                del self._records[key]
        except RetrievalError:
            raise
        except Exception as exc:
            raise translate_store_error(exc) from exc

    def search(
        self,
        vector: np.ndarray,
        *,
        scope: CorpusNamespace,
        top_k: int,
        filters: RetrievalFilter | None = None,
    ) -> tuple[VectorMatch, ...]:
        """Return deterministic top-k hits for a precomputed vector within ``scope``."""
        try:
            key = _require_scope(scope)
            limit = _require_top_k(top_k)
            condition = _require_filters(filters)
            query = _query_vector(vector, self._compatibility.embedding.dimension)
            query_norms = _non_zero(query.reshape(1, -1))
            metric = self._compatibility.metric
            if metric == SimilarityMetric.DOT_NORMALIZED and not _is_normalized(
                query.reshape(1, -1)
            ):
                raise EmbeddingFailedError()

            eligible = [
                record
                for record in self._records.get(key, {}).values()
                if condition is None or condition.matches(record.metadata)
            ]
            if not eligible:
                return ()

            ids = tuple(record.chunk.chunk_id for record in eligible)
            matrix = np.vstack([record.vector for record in eligible])
            stored_norms = _non_zero(matrix)
            if metric == SimilarityMetric.DOT_NORMALIZED:
                if not _is_normalized(matrix):
                    raise EmbeddingFailedError()
                scores = matrix @ query
            else:
                scores = (
                    _normalized(matrix, stored_norms)
                    @ _normalized(query.reshape(1, -1), query_norms)[0]
                )
            clipped = np.clip(scores, -1.0 - _SCORE_TOLERANCE, 1.0 + _SCORE_TOLERANCE)
            clipped = np.clip(clipped, -1.0, 1.0)
            if not np.all(np.isfinite(clipped)):
                raise RetrievalFailedError()

            order = sorted(
                range(len(eligible)),
                key=lambda index: (-float(clipped[index]), ids[index]),
            )
            hits = tuple(
                VectorMatch(
                    chunk_id=ids[index],
                    metadata=eligible[index].metadata,
                    score=float(clipped[index]),
                    rank=position,
                )
                for position, index in enumerate(order[:limit], start=1)
            )
            return ensure_deterministic_hits(hits, top_k=limit)
        except RetrievalError:
            raise
        except Exception as exc:
            raise translate_store_error(exc) from exc

    def resolve(
        self,
        chunk_ids: Sequence[str],
        *,
        scope: CorpusNamespace,
    ) -> tuple[Chunk, ...]:
        """Resolve requested chunks inside ``scope``, failing closed on any gap."""
        try:
            key = _require_scope(scope)
            if isinstance(chunk_ids, (str, bytes)) or not isinstance(chunk_ids, Sequence):
                raise EvidenceIntegrityError()
            values = tuple(chunk_ids)
            if len(set(values)) != len(values):
                raise EvidenceIntegrityError()
            partition = self._records.get(key, {})
            chunks: list[Chunk] = []
            for chunk_id in values:
                if (
                    not isinstance(chunk_id, str)
                    or not CHUNK_ID_PATTERN.fullmatch(chunk_id)
                    or chunk_id not in partition
                ):
                    raise RetrievalFailedError()
                chunks.append(partition[chunk_id].chunk)
            return tuple(chunks)
        except RetrievalError:
            raise
        except Exception as exc:
            raise translate_store_error(exc) from exc

    def stored_vector(self, chunk_id: str, *, scope: CorpusNamespace) -> np.ndarray:
        """Return a defensive read-only copy of a stored vector within ``scope``."""
        try:
            key = _require_scope(scope)
            if (
                not isinstance(chunk_id, str)
                or not CHUNK_ID_PATTERN.fullmatch(chunk_id)
                or chunk_id not in self._records.get(key, {})
            ):
                raise RetrievalFailedError()
            result = np.array(
                self._records[key][chunk_id].vector, dtype=np.float64, copy=True
            )
            result.setflags(write=False)
            return result
        except RetrievalError:
            raise
        except Exception as exc:
            raise translate_store_error(exc) from exc
