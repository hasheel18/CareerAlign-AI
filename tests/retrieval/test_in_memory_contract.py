"""Bind the reusable conformance suite to the in-memory reference adapter."""

from __future__ import annotations

import numpy as np
import pytest

from backend.rag.adapters.in_memory import InMemoryChunkVectorStore
from backend.rag.errors import InvalidScopeError, RetrievalError
from backend.schemas.ingestion import Chunk, ParserIdentity, SourceType
from backend.schemas.retrieval import CorpusNamespace, CorpusScope, EmbeddingCompatibility

from store_contract import CONFORMANCE_CHECKS, StoreFactory, _COSINE, _SCOPE_A, _SCOPE_B


def _factory(compatibility: EmbeddingCompatibility) -> InMemoryChunkVectorStore:
    return InMemoryChunkVectorStore(compatibility)


@pytest.mark.parametrize(
    "check",
    [check for _, check in CONFORMANCE_CHECKS],
    ids=[name for name, _ in CONFORMANCE_CHECKS],
)
def test_in_memory_store_conformance(check: StoreFactory) -> None:
    check(_factory)


def test_in_memory_stored_vector_inspection_is_read_only_and_scoped() -> None:
    """Adapter-specific inspection hook; not part of the ChunkVectorStore protocol."""
    document_id = "doc-" + "a" * 32
    chunk = Chunk(
        document_id=document_id,
        source_type=SourceType.CV,
        chunk_index=0,
        text="Adapter-specific vector inspection.",
        source_blocks=(f"{document_id}:b0000",),
    )
    metadata = chunk.to_metadata(ParserIdentity("inspection-parser", "1.0.0"))
    vector = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    store = _factory(_COSINE)
    store.upsert(_SCOPE_A, (chunk,), vector, (metadata,))

    exposed = store.stored_vector(chunk.chunk_id, scope=_SCOPE_A)
    assert not exposed.flags.writeable
    with pytest.raises(ValueError):
        exposed[0] = 99.0
    assert np.allclose(store.stored_vector(chunk.chunk_id, scope=_SCOPE_A), vector[0])
    with pytest.raises(RetrievalError):
        store.stored_vector(chunk.chunk_id, scope=_SCOPE_B)
    tampered = CorpusNamespace(CorpusScope.CV, "scope-" + "c" * 32)
    object.__setattr__(tampered, "candidate_scope", None)
    with pytest.raises(InvalidScopeError):
        store.stored_vector(chunk.chunk_id, scope=tampered)
