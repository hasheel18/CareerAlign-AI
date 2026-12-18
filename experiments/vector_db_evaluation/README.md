# Phase 4: Vector database evaluation

## Purpose and scope

This directory implements the harness for comparing local vector backends on
the unchanged Phase 3 retrieval dataset. Candidates are Qdrant local persistent
mode, ChromaDB `PersistentClient`, FAISS CPU, and the NumPy exact retrieval
control. The harness provides the shared contract, frozen-vector handling, the
NumPy baseline, filtering, metric integration, three backend adapters, a
fresh-process runner, and timing, memory, storage, and persistence measurement.

No Phase 3 file is modified, and no Phase 3 metric formula is redefined here.
The harness can prepare a frozen vector artifact and validate its configuration,
but **no benchmark has been executed, no result artifacts are committed, and no
production backend has been selected**. Benchmark modes require explicit
authorization, and their generated files stay under the ignored `runtime/`
directory.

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
are backend-specific constructor concerns, not protocol methods. The runner
measures `build` as combined client creation, index creation, and vector
insertion time.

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

## Backends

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

Dependencies are declared in `pyproject.toml` with exact pins:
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
| `measurement.py` | Timing, RSS/high-water memory, storage footprint, and cleanup helpers |
| `results.py` | Result schemas, fingerprints, persistence, and per-backend aggregation |
| `runner.py` | CLI, fresh-process orchestration, correctness and performance modes |
| `backends/__init__.py` | Lazy backend factory and approved backend names |
| `backends/base.py` | Shared vector lookup, metadata, filtering, deterministic ranking helpers |
| `backends/qdrant_local.py` | Qdrant local persistent adapter |
| `backends/chroma.py` | ChromaDB PersistentClient adapter |
| `backends/faiss_cpu.py` | FAISS CPU IndexFlatIP adapter |
| `README.md` | This documentation |

## Tests

```bash
uv run pytest -q tests/vector_db_evaluation
```

All tests are offline. They use synthetic in-memory datasets and frozen vectors
built from one-hot fixtures, with temporary on-disk stores where an adapter
requires them. No model weights, network calls, benchmark execution, or committed
result artifacts are involved. The suites cover frozen vectors, filters, the
NumPy baseline, metric integration, measurement, result schemas and aggregation,
the runner, and all three adapters including cross-backend parity.

## Runner and measurement

`measurement.py`, `results.py`, and `runner.py` implement the runner and
measurement layer described below. They change no Phase 3 file and no contract
defined above. The runner never selects a production vector database and never
ranks backends.

### Execution flow

1. **`--prepare-frozen`** performs the one-time vector generation through the
   Phase 3 model loader with the approved frozen encoder and writes a canonical
   artifact under `runtime/vector_db_evaluation/frozen/vectors.json`. This step
   is explicit and uses `HF_HUB_OFFLINE=1` (local cache only). Children load the
   artifact and never load a model or generate embeddings.
2. **Correctness mode** (`--mode correctness`) builds the NumPy control and one
   factory candidate in a fresh process, queries the full corpus and every
   requested filter slice, evaluates both with the unchanged Phase 3 metrics,
   and writes `parity/<run_id>.json` plus `parity/index.json`. No timing,
   memory, or persistence measurement occurs in this mode.
3. **Performance mode** (default) runs every (backend × repetition) in its own
   process, writes `runs/<run_id>.json`, and aggregates per backend into
   `summaries/<backend>.json`. Failures are preserved as explicit records.

Correctness and performance modes require `--frozen-path PATH` pointing to the
artifact produced by `--prepare-frozen`; the runner rejects those modes when the
path is missing or does not exist. `--list-backends` and `--validate-only` are
read-only checks: they print JSON and perform no benchmark. `--prepare-frozen`
only writes the frozen vector artifact.

The NumPy exact control is `baseline.NumpyExactBaseline(dataset)` and is used
only in correctness mode. It is **not** registered in `build_adapter()` and is
never a performance candidate. Only `qdrant_local`, `chroma`, and `faiss_cpu`
are constructed through the lazy `build_adapter()` factory.

### Reproducibility controls

- Identical frozen vectors are loaded from one artifact by every run.
- Each child receives `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, and
  `VECLIB_MAXIMUM_THREADS` in its environment at process creation, before any
  numerical library is imported; a child-side assertion rejects mismatches.
  `HF_HUB_OFFLINE=1` is also set.
- Warm-up (default 3 full query sweeps) is excluded from measured latency.
  Default measurement is 3 timed sweeps at k=10 with 25 ms RSS sampling.
- Cleanup runs in `finally` for both success and failure.
- Each result records five fingerprints: dataset, vector, backend, dependency,
  and environment, plus the frozen encoder identity and the effective config.

### Measurements

- `build.elapsed_seconds`: client creation, index creation, and insertion.
- `query.p50_seconds`, `query.p95_seconds`, `query.queries_per_second`: warm
  latency over full query sweeps; `sweeps_per_second` is also retained.
- `memory`: pre-build/pre-query/post-measurement RSS and high-water bytes with
  explicit monotonicity and interpretation limitations. High-water is
  process-level and is not attributed exactly to build or query.
- `storage`: recursive logical byte footprint after close and before reopen.
- `persistence`: `save_duration_seconds` (only where an explicit `save()`
  exists; otherwise `implicit_in_build` and `null`), `close_duration_seconds`,
  `reopen_duration_seconds`, and post-reopen `roundtrip` verification of IDs,
  ranks, and scores (tolerance 1e-5). These are excluded from query latency.
- Retrieval quality uses `metrics.evaluate_backend()`; parity uses
  `metrics.parity_deltas()` against the NumPy control.

### Result files

```
runtime/vector_db_evaluation/
├── frozen/vectors.json
├── runs/<run_id>.json           # performance, one per backend × repetition
├── summaries/<backend>.json      # aggregate, no ranking
├── parity/<run_id>.json          # correctness, one per backend
└── parity/index.json
```

All of these are generated under the ignored `runtime/` tree; no result
artifacts are committed to the repository.

### Commands

Read-only inspection (no benchmark, no writes):

```bash
uv run python -m experiments.vector_db_evaluation.runner --list-backends
uv run python -m experiments.vector_db_evaluation.runner --validate-only
```

Prepare the frozen artifact once from the local model cache (no download), then
pass its path to either benchmark mode:

```bash
uv run python -m experiments.vector_db_evaluation.runner --prepare-frozen
uv run python -m experiments.vector_db_evaluation.runner --mode correctness --all --frozen-path runtime/vector_db_evaluation/frozen/vectors.json
uv run python -m experiments.vector_db_evaluation.runner --mode performance --all --frozen-path runtime/vector_db_evaluation/frozen/vectors.json
```

`--frozen-path` is mandatory for correctness and performance; the default
artifact location shown above can be replaced with any valid frozen artifact
path. Do not execute `--prepare-frozen` or the benchmark commands without
explicit authorization.

### CLI options and defaults

| Option | Default | Meaning |
|---|---|---|
| `--mode correctness\|performance` | `performance` | Correctness compares each candidate with the NumPy control; performance measures each backend × repetition. |
| `--backend NAME` | none | Repeatable; approved names are `qdrant_local`, `chroma`, and `faiss_cpu`. |
| `--all` | off | Run all three approved candidates; takes precedence over `--backend`. |
| `--frozen-path PATH` | none | Required for correctness and performance; path to the artifact from `--prepare-frozen`. |
| `--prepare-frozen` | off | Generate the frozen vector artifact once from the local model cache. |
| `--list-backends` | off | Print approved candidates and the NumPy control as JSON; read-only. |
| `--validate-only` | off | Validate the configuration and print it as JSON; read-only. |
| `--repetitions N` | `3` | Performance repetitions per backend; correctness always uses one. |
| `--threads N` | `1` | Native thread limit applied to every child process. |
| `--k N` | `10` | Number of hits requested per query. |
| `--warmup-calls N` | `3` | Full query sweeps excluded from measured latency. |
| `--measured-repetitions N` | `3` | Timed query sweeps. |
| `--sampling-interval-ms N` | `25` | RSS sampling interval in milliseconds. |
| `--filter FIELD=VALUE` | none | Repeatable metadata filter; `FIELD` is `category` or `source_profile_id`. |
| `--roundtrip-tolerance N` | `1e-5` | Score tolerance for post-reopen verification. |
| `--root PATH` | `runtime/vector_db_evaluation` | Output root for the frozen artifact and generated results. |

### Limitations

- Qdrant local mode is exhaustive and not server-representative; its filtering
  is not evidence of indexed server-side filter performance.
- ChromaDB HNSW is approximate; parity deltas quantify the measured loss.
- FAISS uses float32 and a metadata sidecar; reopen scores are compared with
  tolerance rather than assumed exact.
- Thread limits and package versions must match for cross-run comparison.
- Storage footprint counts logical file sizes, not allocated blocks.

## Status

The contracts, adapters, runner, measurement layer, and offline tests are
implemented. No benchmark has been executed, no result artifacts are committed,
and no backend winner has been selected. Benchmark commands require explicit
authorization before use.
