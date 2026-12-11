# Phase 3A: embedding evaluation dataset

## Purpose and scope

This directory defines the dataset foundation for comparing **local embedding
models** on CV evidence retrieval. The benchmark asks: given a job-related
query, which CV evidence passages should be retrieved?

Milestone 3A is limited to dataset creation, validation, fingerprinting, tests,
and documentation. It intentionally contains **no** model adapters, embedding
calls, vector database, retriever, benchmark runner, or scoring code. It makes
no network calls and downloads no models.

The dataset is independent of Phase 2. It does not read or modify Phase 2
datasets, metrics, results, or runtime records.

## Files

| File | Purpose |
|---|---|
| `evaluation/datasets/embedding_evaluation_cases.json` | The complete synthetic retrieval benchmark |
| `experiments/embedding_evaluation/dataset.py` | Loader, validator, and fingerprint implementation |
| `tests/test_embedding_evaluation_dataset.py` | Offline validation and fingerprint tests |

## Dataset schema

The top-level object has exactly these fields:

| Field | Type | Rule |
|---|---|---|
| `schema_version` | integer | `1` |
| `dataset_id` | string | `embedding-retrieval-v1` |
| `version` | integer | `1` |
| `language` | string | `en` (English only) |
| `corpus` | array | Exactly 120 passage objects |
| `queries` | array | Exactly 40 query objects |
| `relevance_judgments` | array | Explicit query-passage labels |

### Corpus passage

```json
{
  "passage_id": "EMB-P-001",
  "source_profile_id": "EMB-CV-001",
  "category": "technical_skills",
  "text": "Built REST services in Python using FastAPI and PostgreSQL for internal customer lookup."
}
```

- `passage_id` matches `^EMB-P-\d{3}$` and is unique.
- `source_profile_id` matches `^EMB-CV-\d{3}$`. There are 12 profiles, each
  with exactly 10 passages.
- `category` is one of the six categories listed below.
- `text` is non-empty English/ASCII prose. **Passage text contains no IDs,
  labels, or metadata.** The future benchmark must embed `text` only.

### Query

```json
{
  "query_id": "EMB-Q-001",
  "category": "technical_skills",
  "text": "Find someone comfortable designing HTTP APIs with a Python web framework and relational storage."
}
```

- `query_id` matches `^EMB-Q-\d{3}$` and is unique.
- `category` and `text` follow the same rules as passage categories/text.

### Relevance judgment

```json
{
  "query_id": "EMB-Q-001",
  "passage_id": "EMB-P-001",
  "relevance": 2
}
```

Each pair is unique and references an existing query and passage. The only
allowed grades are `0`, `1`, and `2`.

## Query categories

| Category | Queries |
|---|---:|
| `technical_skills` | 7 |
| `work_experience` | 7 |
| `frameworks_technologies` | 7 |
| `projects_achievements` | 7 |
| `role_requirements` | 6 |
| `semantic_matching` | 6 |

Passages use the same six category values but have no fixed per-category count.
Queries favor paraphrases and role-level descriptions rather than copying exact
passage wording, so keyword-only matching is not sufficient.

## Relevance labels

| Grade | Meaning |
|---:|---|
| `0` | Not relevant; included explicitly for hard negatives with plausible keyword overlap |
| `1` | Partially relevant; related evidence but an incomplete or indirect match |
| `2` | Strongly relevant; directly answers the query |

Every query has at least one grade-1 judgment and at least one grade-2 judgment.
The dataset contains 185 explicit judgments: 90 strong, 55 partial, and 40
negative examples.

## Closed-world relevance assumption

Only the listed query-passage pairs have explicit grades. **Any pair not listed
in `relevance_judgments` has relevance 0 by definition.** This keeps the JSON
compact while preserving a complete relevance matrix. Explicit grade-0 pairs are
included only to highlight challenging negatives; they do not change the
closed-world rule for unlisted pairs.

## Planned Phase 3B peak-memory measurement protocol (design only)

> **Scope:** All measurement functionality described here is **planned for
> Phase 3B** and is **not implemented in Phase 3A**. This section is a design
> contract only: no runner, sampler, adapter, scoring code, or measurement
> utility exists in this milestone.

### Checkpoints recorded in the same full process

| Symbol | Measurement | When it is taken | Meaning |
|---|---|---|---|
| `B_preload` | **Current RSS** | Immediately before model loading, after interpreter startup and library imports | Baseline excluding model weights |
| `H_preload` | **High-water mark**, if supported | At the same pre-load checkpoint | Lifetime high-water up to that point; may be unavailable or equal to `B_preload` |
| `B_preinf` | **Current RSS** | Immediately after model load and fixed warm-up, at the inference boundary | Baseline describing the live process state before inference |
| `H_preinf` | **High-water mark** | At that same inference boundary | Lifetime high-water up to the boundary, necessarily including load and warm-up |
| `H_full` | **High-water mark** | After all inference encoding completes | Lifetime high-water at end of the full process |

All inference-attributable reasoning uses `H_preinf` and `H_full` **from the same
process**. `H_preload` is informational only.

Because the high-water mark is monotonic and non-resettable within a process,
`H_full >= H_preinf` always holds.

### Interpretation rules

- **`H_full > H_preinf`:** the process high-water mark rose during inference.
  Report `H_full` as the **observed absolute process high-water mark reached
  after inference began**. This is a process-level figure, not a model-only
  memory figure.
- **`H_full == H_preinf`:** the high-water metric **cannot recover an
  inference-only peak**; inference RSS never exceeded the pre-inference high-water
  mark. Report the bound `inference RSS <= H_preinf` together with the sampled RSS
  estimate below.
- **`H_full - B_preinf`:** may be reported only as a
  **lifetime-high-water-minus-baseline difference**. It **must not** be
  presented as an exact inference-attributable incremental peak, because
  `H_full` may have been established during load or warm-up and `B_preinf` is a
  current-RSS checkpoint, not a high-water mark. The same naming restriction
  applies to any other high-water-minus-current-baseline difference, for
  example `H_preinf - B_preload`.
- **`H_preload`**, when available, is reported as a pre-load checkpoint. It must
  never be used to derive an exact inference peak. If the platform does not
  support reading it, omit it rather than substituting another value.

### Isolation and optional diagnostic run

- One candidate model per fresh OS process; no state is shared across models.
- The full process records the checkpoints above and performs inference.
- A **separate load-only process** may be retained as an **optional diagnostic /
  reproducibility run** (imports, load, warm-up, exit, recording its own
  checkpoints). It **must not** be compared with the full process's high-water
  mark to claim an exact inference peak: identical code paths do not guarantee
  identical process memory behavior.

### Fixed warm-up procedure

- A fixed number of encode calls on a fixed ASCII warm-up string, identical for
  all models and batch sizes.
- Warm-up occurs before `B_preinf` / `H_preinf`, is excluded from latency
  statistics, and is included in the pre-inference high-water mark.

### Periodic current-RSS sampling (estimate)

- A dedicated sampler thread reads **current RSS** during inference at a **fixed
  interval Δ, to be set and recorded in Phase 3B** (design example: 25 ms; the
  same Δ for every model).
- `P_sample` is the maximum sampled current RSS during inference.
- `P_sample` is an **estimate**, not a guaranteed peak. **Short-lived peaks
  between samples can be missed.** Sampling adds small overhead, and its thread
  can be delayed by native code holding the GIL; the interval and these
  limitations must accompany every reported value.
- `P_sample` is reported alongside the high-water result and is the primary
  inference number only in the `H_full == H_preinf` bound case.

### Optional tracemalloc measurement

- If used, start tracing at the inference boundary (fresh start or
  `reset_peak()`), which can isolate inference-phase **Python** allocations.
- Limitations: it excludes native/C++/CUDA allocations and model weights, its
  overhead distorts latency, and it is a diagnostic complement, never a
  substitute for RSS.

### OS-specific measurement APIs

- The protocol defines metrics and checkpoints, not a mandated API. Candidate
  APIs (for example POSIX `resource.getrusage().ru_maxrss`, `/proc/self/status`
  `VmRSS` / `VmHWM`, or Windows `GetProcessMemoryInfo` peak working set) are
  **optional until platform support is validated** in Phase 3B. Validate
  availability, units, and high-water semantics before adoption; make no
  cross-platform claim without validation.

### Co-reporting

Report memory in the same results table as latency (p50/p95, throughput) and
graded retrieval metrics (nDCG@10, Recall@5/10, MRR@10) under the closed-world
rule. Columns: model/revision, `B_preload`, `H_preload` (if supported),
`B_preinf`, `H_preinf`, `H_full`, interpretation outcome, observed absolute
high-water or bound, `P_sample` with Δ, optional tracemalloc peak, latency,
throughput, retrieval metrics, fingerprint, and environment. Results remain
under the ignored `runtime/` directory.

**Scope reminder:** all functionality in this section is **planned for Phase 3B**
and **not implemented in Phase 3A**.

## Synthetic-data limitations

- All 12 CV profiles and all text are authored for evaluation only.
- The dataset contains no real candidate data, personal details, credentials,
  email addresses, URLs, phone numbers, or provider/model identifiers.
- Relevance labels are author judgments, not verified facts about real people.
- 40 queries and one sentence per query-passage pair are a small, controlled
  benchmark. They are not sufficient for production model selection.
- English-only/ASCII validation is a deliberate scope limit, not a claim that
  non-English retrieval is unimportant.

## Fingerprint contract

`fingerprint_dataset()` returns `emb-<sha256>` from canonical JSON.

Included in the fingerprint:

- `schema_version`, `dataset_id`, `version`, `language`
- every corpus entry: `passage_id`, `source_profile_id`, `category`, `text`
- every query: `query_id`, `category`, `text`
- every judgment: `query_id`, `passage_id`, `relevance`

Excluded from the fingerprint:

- JSON key order, indentation, whitespace, and file formatting
- array order: corpus, queries, and judgments are sorted by ID before hashing

There are no other dataset fields: the validator rejects unknown top-level or
entry fields. Changing any passage text, query text, category, metadata value,
or relevance grade changes the fingerprint. This function is Phase 3-only; the
Phase 2 `ds-` fingerprint contract is untouched.

Current fingerprint for the committed dataset:
`emb-0f9ea5242a8a65554aca4c8168989a00654024898d06abf68a12c4969dade9c2`.

## Validation and tests

From the repository root:

```bash
uv run pytest -q tests/test_embedding_evaluation_dataset.py
```

The tests are deterministic and offline. They verify loading, counts, category
and profile distribution, ID validity and uniqueness, English-only text,
reference integrity, duplicate judgments, grade validity, coverage of relevant
and strongly relevant passages, and fingerprint determinism/sensitivity.
Invalid-dataset cases use in-memory copies of the document.
