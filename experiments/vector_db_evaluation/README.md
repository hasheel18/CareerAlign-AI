# Phase 4A: Vector database evaluation contract

## Purpose and scope

This directory establishes the shared contract for comparing local vector
backends on the unchanged Phase 3 retrieval dataset. Candidates are Qdrant
local persistent mode, ChromaDB `PersistentClient`, FAISS CPU, and the NumPy
exact retrieval control. This milestone implements the contract, frozen-vector
handling, the NumPy baseline, filtering, and metric integration only.

Actual backend adapters, benchmark execution, dependency changes, model
downloads, and production selection belong to later PRs. No Phase 3 file is
modified, and no Phase 3 metric formula is redefined here.

## Frozen vectors: generation versus injection

`frozen_vectors_from_model()` performs the **one-time generation** step. The
caller supplies an embedding model already loaded through Phase 3 `load_model`
with `formatter_for(FROZEN_CANDIDATE)`. The approved configuration is
`sentence-transformers/all-MiniLM-L6-v2`, revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, empty query/passage prefixes, and
256 maximum tokens. Text is encoded once, normalized once, and returned as an
immutable `FrozenVectorSet` with a content fingerprint.

Every backend then receives that identical set through `VectorStore.build()`.
Adapters must not load a model, encode text, format inputs, or generate
embeddings. Queries are addressed by ID; their vectors come from the frozen
set. This separation prevents accidental re-evaluation of embedding models.

## Common interface

`store.VectorStore` has exactly two operations:

- `build(vectors)` — initialize the index/collection and insert precomputed
  vectors;
- `query(query_id, k, filters=None)` — return deterministic `VectorHit`
  results with sequential ranks.

Persistence location, index parameters, payload indexes, and client lifecycle
are backend-specific constructor concerns, not protocol methods. PR 3 will
measure `build` as combined index/upsert time.

## Frozen-vector validation

`FrozenVectorSet` enforces: approved encoder identity, real 2-D numeric arrays,
matching query/passage dimensions, row/ID count alignment, finite values,
L2-normalized non-zero vectors, unique IDs matching Phase 3 ID patterns in
sorted order, metadata aligned by passage ID using only existing Phase 3 fields
(`source_profile_id`, `category`, `text`), and a canonical content fingerprint.
Arrays are copied and read-only; the dataclass is frozen.

## Metadata filtering

`MetadataFilter` is a conjunction of equality conditions on `category` or
`source_profile_id` only; `text` is retained as payload metadata but is not
filterable. No judgment or dataset field is invented.

`filtered_dataset_view()` builds a new in-memory `EmbeddingDataset` containing
only eligible passages and their original judgments by using
`dataclasses.replace()`. The original dataset is never mutated. Every filtered
result records the fingerprint of that view, never the full-corpus fingerprint.

## Metrics and top-k padding

Phase 3 metrics are reused unchanged. Backend hits are validated for eligible
IDs, uniqueness, sequential ranks, and finite scores. Their real order, IDs,
and ranks are preserved.

Phase 3 derives denominators from all grades present in a `QueryRanking`. To
make filtered denominators reflect the complete eligible corpus, unreturned
eligible passages are appended after the real hits in ascending passage-ID
order with placeholder scores. Padding is allowed only when the backend
already returned at least 10 hits, so appended passages remain outside the
nDCG@10 / Recall@10 / MRR@10 cutoffs and are never counted as retrieved. When
every eligible passage was returned, evaluation is valid even with fewer than
10 passages. Filtered results are reported separately from full-corpus results.

## Backends (PR 2)

`backends/` provides three interchangeable adapters plus shared helpers:

- `qdrant_local.py` — `QdrantClient(path=...)` embedded persistent mode only.
  Local mode performs exhaustive in-process search and exact search is
  requested where the API supports it. It is not server-representative; its
  filtering is not evidence of server-side indexed-filter performance. No
  Docker, server, cloud, or network setup is used.
- `chroma.py` — `chromadb.PersistentClient` with `hnsw:space=cosine` and no
  embedding function. ChromaDB HNSW search is **approximate**; candidates are
  re-ranked deterministically and any approximation loss is reported as a
  measured delta rather than assumed away.
- `faiss_cpu.py` — CPU-only `IndexFlatIP` exact inner-product search, subject to
  float32 precision. Metadata lives in a canonical sidecar; filtering is
  applied around the full index search.

All adapters receive precomputed vectors through `build()`, look up query
vectors by `query_id`, request the complete eligible candidate set, and return
`VectorHit` results ordered by descending score with ascending `passage_id`
tie-breaking. Adapters never encode text, load models, or normalize vectors.
Persistence/reopen is exposed through adapter-specific `open()`/`close()` (and
`save()` for FAISS), not through the common protocol.

Dependencies are added through `uv add` with exact pins:
`qdrant-client==1.20.1`, `chromadb==1.5.9`, `faiss-cpu==1.16.1`. ChromaDB brings
the largest transitive footprint (including onnxruntime and uvicorn); this is
recorded as an evaluation cost, not a production recommendation.

## Files

| File | Responsibility |
|---|---|
| `store.py` | `VectorHit`, minimal `VectorStore` protocol |
| `vectors.py` | Frozen encoder identity, immutable vectors, one-time generation |
| `filters.py` | Field conditions, eligible-set derivation |
| `baseline.py` | NumPy exact control wrapping Phase 3 `run_retrieval` |
| `metrics.py` | Filtered views, validated padding, Phase 3 metric delegation |
| `backends/base.py` | Shared vector lookup, metadata, filtering, deterministic ranking helpers |
| `backends/qdrant_local.py` | Qdrant local persistent adapter |
| `backends/chroma.py` | ChromaDB PersistentClient adapter |
| `backends/faiss_cpu.py` | FAISS CPU IndexFlatIP adapter |
| `README.md` | This contract |

## Tests

```bash
uv run pytest -q tests/vector_db_evaluation
```

All tests are offline and use in-memory fixtures and fake embedding models.
No real backend, model weight, network call, or benchmark run is involved.
