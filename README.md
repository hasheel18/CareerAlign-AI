# CareerAlign AI

> Agentic RAG for evidence-grounded CV adaptation.

**Status:** Under active development. Phase 1 is completed; Phase 2 — LLM Evaluation is completed; Phase 3 — Retrieval Evaluation is completed; Phase 4 — Vector Database Evaluation has an implemented harness with executed correctness and performance benchmarks (raw artifacts ignored, not committed) but no backend selection; Phase 5 — LangGraph fundamentals is completed; Phase 6 — Data Processing and Ingestion has a production ingestion foundation; Phase 7 — RAG pipeline implementation is completed; Groups 1–7 are implemented and merged into `main` through PR #30 (provider-neutral CV evidence retrieval foundation with shared CV scope validation, scope-bound document deletion, and vector-store conformance tests); Phases 8–15 are pending. No production LLM, embedding model, or vector database has been selected.

Phase 1 project initialization is complete, including the repository scaffolding and configuration. The AI capabilities described below remain target design, except for the Phase 2 evaluation subsystem, the Phase 3 retrieval evaluation harness, the Phase 4 vector database evaluation harness, the Phase 6 production ingestion foundation, the Phase 6.1 ingestion verification API, and the completed Phase 7 Groups 1–7 provider-neutral CV evidence retrieval foundation, merged into `main` through PR #30. The Phase 2 API access and dependency configuration milestone is completed and reviewed; the synthetic dataset, provider-neutral harness, execution storage, automated runner, metrics layer, and first live evaluation are complete. The Phase 3A retrieval evaluation dataset and Phase 3B comparative retrieval evaluation are complete and documented. The Phase 4 vector database evaluation contracts, backend adapters, runner, and measurement layer are implemented and covered by offline tests; correctness and performance benchmarks have been run, raw result artifacts remain ignored and uncommitted, and no backend has been selected. Application code outside the evaluation subsystems consists of the Phase 6 ingestion foundation, the Phase 6.1 ingestion verification API, and the Phase 7 Groups 1–7 retrieval foundation.

## Project overview

CareerAlign AI is an AI engineering research project exploring an Agentic Retrieval-Augmented Generation system that researches employer websites, analyzes job descriptions, adapts CV content using only a candidate's existing experience, and verifies generated claims against original CV evidence.

The primary focus is agent orchestration, retrieval quality, grounding, and evaluation rather than building a large full-stack application. Any API and UI work will remain minimal and serve the experiments.

## Problem statement

Manual CV tailoring is slow, inconsistent, and often misses role-specific signals. Generic generative output can make this worse by inventing skills or experience that are not supported by the candidate's original CV.

A reliable CV adaptation system therefore needs to:

- identify relevant employer and job context,
- retrieve the right evidence from a candidate's CV,
- generate targeted wording without adding unsupported claims, and
- verify every generated claim against source evidence before export.

## Proposed solution

CareerAlign AI will use a multi-agent RAG pipeline to:

1. gather public employer and job-description context,
2. index and retrieve evidence from the original CV,
3. generate tailored CV content grounded in that evidence, and
4. verify generated claims and correct unsupported text.

Evaluation will compare **LLM-only**, **traditional RAG**, and **Agentic RAG** approaches in a later phase. Phase 2 candidate-model answer-quality results are documented in [`evaluation/metrics/README.md`](evaluation/metrics/README.md); no weighted benchmark report, production ranking, or final model selection exists.

## Planned core features

- Employer website research with scoped, source-aware tools.
- Collection, processing, embedding, indexing, and retrieval of employer website content through a dedicated RAG pipeline.
- Separate CV evidence retrieval used for adaptation and verification.
- Job-description analysis for requirements, keywords, and role signals.
- Evidence-grounded adaptation of summaries, skills, and experience bullets.
- Claim verification against the original CV.
- Bounded correction loop for revise-and-verify cycles.
- Verified CV export only after successful verification.
- Experiment harnesses for LLM selection, comparative retrieval evaluation of embedding components, and vector database selection.
- Evaluation with Ragas and Pytest.
- Minimal FastAPI backend and React/Vite/Tailwind interface for future demos.

## Proposed AI architecture

The architecture below is the target design; the agents, employer RAG, adaptation, verification, and orchestration components are not implemented yet. A provider-neutral CV evidence retrieval foundation (Phase 7 Groups 1–7) is implemented in `backend/rag/` and `backend/schemas/retrieval.py` using injected encoders, a shared CV scope guard, scope-bound document deletion, and a non-persistent in-memory reference adapter; no production embedding model or vector database is selected. The Phase 2 provider-neutral evaluation harness is implemented in `experiments/llm_evaluation/`, the Phase 3 retrieval evaluation harness in `experiments/embedding_evaluation/`, and the Phase 4 vector database evaluation harness in `experiments/vector_db_evaluation/`; none performs CV adaptation or claim verification on real candidates.

### Research Agent

The Research Agent will use employer-focused retrieval tools to identify relevant company context. Employer website content will be collected, processed, embedded, indexed, and retrieved through the employer RAG pipeline.

### RAG responsibilities

Two retrieval responsibilities are planned:

- **Employer RAG** handles public employer and job-description content collected from websites. This content will be processed, embedded, indexed, and retrieved to provide role and company context.
- **CV evidence retrieval** is a separate responsibility that queries the candidate's original CV. A provider-neutral foundation is implemented (Phase 7 Groups 1–7) for candidate-scoped ingestion, indexing, query embedding, vector search, evidence hydration, and scope-bound document deletion; it is intended to support the future Adaptation Agent and Verification Agent by supplying source evidence for grounding and claim checks.

### Adaptation Agent

The Adaptation Agent will combine the job description with retrieved CV evidence to propose tailored CV content. It will be constrained to reuse only experience supported by the candidate's source CV.

### Verification Agent

The Verification Agent will check each generated claim against original CV evidence, flag unsupported statements, and return specific correction guidance.

### LangGraph orchestration and bounded correction loop

LangGraph will coordinate the agents as a stateful workflow. When verification finds unsupported claims, the graph will route the draft back to the Adaptation Agent for a maximum of **two correction attempts**.

Successful verification permits CV export. Unresolved unsupported claims require manual review. Unverified CVs must not be exported as verified results.

## Technology stack

### Selected for the planned implementation

- Language: **Python**
- Agent and LLM orchestration: **LangChain**, **LangGraph**
- Backend: **FastAPI**
- Frontend: **React**, **Vite**, **Tailwind CSS**
- Evaluation: **Ragas**, **Pytest**

These choices are selected as the project's working stack. Project dependencies are managed using `uv` through `pyproject.toml` and `uv.lock`. Application code outside the evaluation subsystems is limited to the Phase 6 ingestion foundation.

### Under evaluation

- **LLM provider and model** — Google Gemini and Groq are evaluation candidates only; see [Phase 2 API configuration](#phase-2-api-configuration) for approved model IDs and project-specific rate-limit observations.
- **Embedding model** — to be selected; comparative retrieval evaluation is complete, but no production model has been chosen.
- **Vector database** — to be selected; the Phase 4 comparison harness is implemented and benchmarked, but no backend has been selected.

These selections will be justified through the LLM evaluation, retrieval evaluation, and vector database evaluation experiments in `experiments/llm_evaluation/`, `experiments/embedding_evaluation/`, and `experiments/vector_db_evaluation/`. No final model or database has been chosen.

### Hosting

**To be determined.**

## Phase 2 API configuration

The Phase 2 API access and dependency configuration milestone is completed and reviewed. This work verifies provider access only. The subsequent Phase 2 milestones — synthetic dataset, harness, storage, runner, metrics, and first live evaluation — are complete. No final production LLM has been selected.

### Approved evaluation candidates

| Candidate | Provider | Model ID | Observed RPM | Observed TPM | Observed RPD |
|---|---|---|---:|---:|---:|
| Gemini 3.5 Flash-Lite | Google | `gemini-3.5-flash-lite` | 15 | 250000 | 500 |
| GPT-OSS 120B | Groq | `openai/gpt-oss-120b` | 30 | 8000 | 1000 |
| GPT-OSS 20B | Groq | `openai/gpt-oss-20b` | 30 | 8000 | 1000 |

The values above are **project-specific observations** for this project's free-tier setup, not permanent provider guarantees. Verify current provider documentation and project quotas before changing test volume.

### Initial connectivity results

| Candidate | Result | Latency | Token usage |
|---|---|---:|---:|
| Gemini 3.5 Flash-Lite | OK | 1.515 s | 7 total tokens |
| GPT-OSS 120B | OK | 0.727 s | 137 total tokens |
| GPT-OSS 20B | OK | 0.382 s | 117 total tokens |

These are **initial API connectivity checks**, not formal benchmark results. They confirm basic request/response access only and do not justify final model selection.

### Gemini 3.8 Flash deferral

`gemini-3.8-flash` is temporarily deferred. Four programmatic connectivity attempts failed with HTTP 503 or 504, while manual AI Studio tests succeeded and the project's free-tier quota appeared available. The exact root cause remains unresolved. Detailed findings are recorded in `docs/investigations/gemini_connectivity_investigation.md`.

### Preserved evaluation methodology

Phase 2 LLM evaluation is a candidate-model comparison only. The approved criteria and weights are:

| Criterion | Weight |
|---|---:|
| Reasoning | 15% |
| Instruction following | 10% |
| Structured output | 10% |
| Tool calling | 20% |
| Grounding | 20% |
| Claim verification | 15% |
| Latency | 5% |
| Reliability | 5% |

The design remains: 60 synthetic test cases per model; 10 cases for each of the six quality evaluation categories; three repetitions per test case; 180 test executions per model; and 540 planned test executions across the three approved candidates. Actual API request counts may be higher because of tool interactions and retries. Consistent test inputs and scoring methodology must be used, provider-specific sampling and reasoning settings must be documented, and free-tier eligibility is mandatory. Candidate-model answer-quality results and reliability observations are documented in [`evaluation/metrics/README.md`](evaluation/metrics/README.md); no weighted benchmark report or production ranking has been produced, and no final production LLM has been selected.

Comparison of **LLM-only**, **traditional RAG**, and **Agentic RAG** approaches belongs to the later Agentic RAG evaluation phase, not this Phase 2 LLM evaluation.

## Software engineering practices

`AGENTS.md` defines project-specific development guidelines for AI coding assistants. These guidelines are established now and cover the supervised development workflow, architecture boundaries, AI safety, security, and code review expectations.

The following practices will guide implementation as code is introduced in later phases:

- SOLID principles applied pragmatically.
- DRY, KISS, and YAGNI to avoid unnecessary complexity.
- Modular architecture, separation of concerns, high cohesion, and low coupling.
- Clean code, consistent coding standards, and maintainable tests.
- Automated testing and quality assurance with Pytest.
- Architecture Decision Records for significant technology and architecture decisions when authorized.
- Supervised AI-assisted development with plans, explanations, and developer approval before implementation.

Pytest is installed; the offline suite under `tests/` covers Phase 2 dataset, harness, storage, runner, metrics, and configuration behavior; the Phase 3A and Phase 3B test suites cover the retrieval evaluation dataset, formatting, retrieval, metrics, measurement, results, and runner; the Phase 4 test suites under `tests/vector_db_evaluation/` cover frozen vectors, filtering, the NumPy baseline, metric integration, measurement, result schemas and aggregation, the runner, and all three backend adapters; the Phase 6 suite under `tests/ingestion/` covers contracts, validation, PDF/DOCX parsers, deterministic chunking, provider-neutral embedding integration, declarative embedding profiles, and orchestration; the Phase 6.1 suite under `tests/api/` covers the ingestion verification API; and the Phase 7 Groups 1–7 suite under `tests/retrieval/` covers retrieval contracts, filters, errors, ports, compatibility validation, the in-memory reference adapter and its reusable conformance suite, `ChunkRetriever`, the shared CV scope guard, index-time namespace binding, scope-bound deletion, lifecycle integration/end-to-end workflows, and candidate isolation. Ruff, mypy, ESLint, Prettier, and GitHub Actions remain planned and have not been installed or configured for the project yet.

## Collaborative development workflow

Development follows GitHub Flow on dedicated task branches; changes are not committed or pushed directly to `main`. Branch protection is configured for `main`, so completed work must be submitted through a Pull Request with mandatory review before merging.

Use these branch prefixes:

- `feature/` for new functionality.
- `experiment/` for evaluation and benchmarking work.
- `fix/` for bug fixes.
- `docs/` for documentation changes.
- `chore/` for maintenance tasks.

Mentor review is required before merging. The developer reviews and approves changes before submission; the mentor reviews the Pull Request, and feedback must be addressed with renewed approval when required. All review conversations must be resolved before a squash merge. Branch protection rules must not be bypassed.

## Current repository structure

Structure shown after this README is added; `.git`, `.venv`, `runtime/`, and `__pycache__` directories are excluded.

```text
.
├── .env.example
├── .gitignore
├── AGENTS.md
├── README.md
├── pyproject.toml
├── uv.lock
├── backend/
│   ├── agents/.gitkeep
│   ├── api/
│   │   ├── __init__.py
│   │   ├── errors.py
│   │   ├── main.py
│   │   └── schemas.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── chunking.py
│   │   ├── config.py
│   │   ├── embeddings.py
│   │   ├── errors.py
│   │   ├── parsers/
│   │   │   ├── __init__.py
│   │   │   ├── docx.py
│   │   │   └── pdf.py
│   │   ├── pipeline.py
│   │   ├── ports.py
│   │   └── validation.py
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── adapters/
│   │   │   ├── __init__.py
│   │   │   ├── base.py
│   │   │   └── in_memory.py
│   │   ├── compatibility.py
│   │   ├── errors.py
│   │   ├── indexing.py
│   │   ├── lifecycle.py
│   │   ├── ports.py
│   │   ├── retriever.py
│   │   └── scope.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── ingestion.py
│   │   └── retrieval.py
│   ├── services/.gitkeep
│   ├── tools/.gitkeep
│   └── workflows/.gitkeep
├── docs/
│   ├── .gitkeep
│   └── investigations/
│       └── gemini_connectivity_investigation.md
├── evaluation/
│   ├── datasets/
│   │   ├── .gitkeep
│   │   ├── README.md
│   │   ├── embedding_evaluation_cases.json
│   │   ├── llm_evaluation_cases.json
│   │   └── synthetic_fixtures.json
│   ├── metrics/
│   │   ├── .gitkeep
│   │   ├── README.md
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   ├── analysis.py
│   │   ├── deterministic.py
│   │   ├── results.py
│   │   └── semantic.py
│   └── results/
│       ├── .gitkeep
│       └── README.md
├── experiments/
│   ├── __init__.py
│   ├── langgraph_fundamentals/
│   │   ├── __init__.py
│   │   ├── basic_graph.py
│   │   ├── conditional_graph.py
│   │   ├── reducer_graph.py
│   │   ├── parallel_graph.py
│   │   ├── retry_graph.py
│   │   ├── checkpoint_graph.py
│   │   ├── human_review_graph.py
│   │   ├── streaming_graph.py
│   │   └── llm_streaming_graph.py
│   ├── embedding_evaluation/
│   │   ├── .gitkeep
│   │   ├── README.md
│   │   ├── dataset.py
│   │   ├── formatting.py
│   │   ├── measurement.py
│   │   ├── metrics.py
│   │   ├── models.py
│   │   ├── results.py
│   │   ├── retrieval.py
│   │   └── runner.py
│   ├── llm_evaluation/
│   │   ├── .gitkeep
│   │   ├── README.md
│   │   ├── check_connectivity.py
│   │   ├── runner.py
│   │   └── harness/
│   │       ├── __init__.py
│   │       ├── adapters/
│   │       │   ├── __init__.py
│   │       │   ├── base.py
│   │       │   ├── google.py
│   │       │   └── groq.py
│   │       ├── cases.py
│   │       ├── config.py
│   │       ├── errors.py
│   │       ├── factory.py
│   │       ├── invocation.py
│   │       ├── manifest.py
│   │       ├── records.py
│   │       ├── response.py
│   │       ├── retry.py
│   │       ├── serialization.py
│   │       ├── storage.py
│   │       └── structured.py
│   └── vector_db_evaluation/
│       ├── .gitkeep
│       ├── README.md
│       ├── backends/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── chroma.py
│       │   ├── faiss_cpu.py
│       │   └── qdrant_local.py
│       ├── baseline.py
│       ├── filters.py
│       ├── measurement.py
│       ├── metrics.py
│       ├── results.py
│       ├── runner.py
│       ├── store.py
│       └── vectors.py
├── frontend/.gitkeep
└── tests/
    ├── langgraph_fundamentals/
    │   └── test_graphs.py
    ├── .gitkeep
    ├── embedding_evaluation/
    │   ├── __init__.py
    │   ├── test_formatting.py
    │   ├── test_measurement.py
    │   ├── test_metrics.py
    │   ├── test_models.py
    │   ├── test_results.py
    │   ├── test_retrieval.py
    │   └── test_runner.py
    ├── api/
    │   ├── conftest.py
    │   ├── test_api_errors.py
    │   ├── test_health.py
    │   ├── test_ingestion.py
    │   └── test_middleware.py
    ├── ingestion/
    │   ├── conftest.py
    │   ├── test_chunking.py
    │   ├── test_contracts.py
    │   ├── test_embeddings.py
    │   ├── test_embedding_profiles.py
    │   ├── test_parsers.py
    │   ├── test_pipeline.py
    │   └── test_validation.py
    ├── retrieval/
    │   ├── conftest.py
    │   ├── store_contract.py
    │   ├── test_in_memory_contract.py
    │   ├── test_indexing_isolation.py
    │   ├── test_lifecycle.py
    │   ├── test_lifecycle_e2e.py
    │   ├── test_lifecycle_integration.py
    │   ├── test_retrieval_adapters.py
    │   ├── test_retrieval_contracts.py
    │   ├── test_retrieval_errors.py
    │   ├── test_retrieval_filters.py
    │   ├── test_retrieval_interfaces_integration.py
    │   ├── test_retrieval_ports.py
    │   ├── test_retriever.py
    │   ├── test_retriever_integration.py
    │   └── test_scope_guard.py
    ├── test_embedding_evaluation_dataset.py
    ├── test_llm_evaluation_dataset.py
    ├── llm_evaluation/
        ├── test_adapter_contract.py
        ├── test_cases.py
        ├── test_check_connectivity.py
        ├── test_config.py
        ├── test_errors.py
        ├── test_factory.py
        ├── test_google_adapter.py
        ├── test_groq_adapter.py
        ├── test_integration_matrix.py
        ├── test_invocation.py
        ├── test_manifest.py
        ├── test_metrics.py
        ├── test_records.py
        ├── test_response.py
        ├── test_retry.py
        ├── test_runner.py
        ├── test_serialization.py
        ├── test_storage.py
        ├── test_storage_recovery.py
        └── test_structured.py
    └── vector_db_evaluation/
        ├── __init__.py
        ├── backends/
        │   ├── __init__.py
        │   ├── conftest.py
        │   ├── test_base.py
        │   ├── test_chroma.py
        │   ├── test_cross_backend_parity.py
        │   ├── test_faiss_cpu.py
        │   └── test_qdrant_local.py
        ├── conftest.py
        ├── test_baseline_and_metrics.py
        ├── test_filters.py
        ├── test_measurement.py
        ├── test_results.py
        ├── test_runner.py
        └── test_vectors.py
```

## Development roadmap

Phase 1 is completed. Phase 2 — LLM Evaluation implementation and the first live evaluation are complete, with no production model selected; Phase 3A (Retrieval Evaluation Dataset) and Phase 3B (Comparative Retrieval Evaluation Using Local Embedding Models) are completed and documented; Phase 4 — Vector Database Evaluation has an implemented harness with executed correctness and performance benchmarks (raw artifacts ignored, not committed) but no backend selection. Phase 5 — LangGraph fundamentals is completed through practical exercises and automated tests covering graph construction, state management, conditional routing, parallel execution, retries, checkpointing, human-in-the-loop workflows, and streaming. Phase 6 — Data Processing and Ingestion has an implemented production ingestion foundation (PDF/DOCX parsing, validation, deterministic chunking, provider-neutral embedding integration, and replaceable storage ports) with no production embedding model or vector database selected. Phase 7 — RAG pipeline implementation is completed; Groups 1–7 are implemented and merged into `main` through PR #30: provider-neutral retrieval contracts, declarative embedding profiles, vector-store ports and an in-memory reference adapter, the `ChunkRetriever` query service, a shared CV scope guard, index-time candidate namespace enforcement, `delete_cv_document`, and a reusable vector-store conformance suite. No production embedding model, vector database, authentication, persistence, or HTTP retrieval endpoint has been selected or implemented. Phases 8–15 remain pending.

| Phase | Name | Status |
|---:|---|---|
| 1 | Project initialization | Completed |
| 2 | LLM evaluation | Completed: implementation and first live evaluation; no production selection |
| 3 | Retrieval evaluation | Completed |
| 4 | Vector database evaluation | Completed: correctness and performance benchmarks executed; raw artifacts ignored, no backend selected |
| 5 | LangGraph fundamentals | Completed: practical exercises and automated tests covering core graph concepts, checkpointing, human-in-the-loop workflows, and LLM streaming |
| 6 | Data processing and ingestion | Implemented: production ingestion foundation on integration branch; no embedding model or vector database selected |
| 7 | RAG pipeline implementation | Completed: Groups 1–7 merged into `main` through PR #30; provider-neutral CV evidence retrieval foundation; no production model, vector database, authentication, persistence, or HTTP retrieval endpoint selected or implemented |
| 8 | Agent tool development | Pending |
| 9 | Individual agent development | Pending |
| 10 | Multi-agent orchestration | Pending |
| 11 | Agentic RAG evaluation | Pending |
| 12 | FastAPI backend | Pending |
| 13 | React frontend | Pending |
| 14 | System testing and security | Pending |
| 15 | Documentation and deployment | Pending |

## Phase 3B: Comparative Retrieval Evaluation Using Local Embedding Models

Phase 3B compared retrieval effectiveness using three alternative local,
CPU-only embedding models:
`sentence-transformers/all-MiniLM-L6-v2`, `intfloat/e5-small-v2`, and
`BAAI/bge-small-en-v1.5`. The benchmark used the Phase 3A synthetic dataset
(120 passages, 40 queries, 185 graded judgments) with closed-world relevance.
Exact cosine similarity over L2-normalized vectors was ranked deterministically
and scored with graded nDCG@10 (primary), Recall@5/10, and MRR@10 at two
relevance thresholds. The comparison therefore measures retrieval effectiveness
using different embedding models, not an intrinsic ranking of embedding model
quality. Each model ran in three fresh processes with one BLAS thread and 25 ms
RSS sampling.

Headline results across three runs (40 queries per run):

| Model | nDCG@10 | Mean p50 | Calls/sec |
|---|---:|---:|---:|
| all-MiniLM-L6-v2 | 0.5263 | 0.6616 s | 1.507 |
| intfloat/e5-small-v2 | 0.4985 | 1.4314 s | 0.697 |
| BAAI/bge-small-en-v1.5 | 0.5275 | 1.4603 s | 0.689 |

These are measurements on a small synthetic English benchmark, not a production
model selection or evidence of real-world retrieval quality. See
[the detailed Phase 3B documentation](experiments/embedding_evaluation/README.md)
for methodology, full metrics, memory results, limitations, and reproducibility.

## Phase 4: Vector database evaluation

Phase 4 compares local vector database backends on the unchanged Phase 3 retrieval
dataset: Qdrant local persistent mode, ChromaDB `PersistentClient`, FAISS CPU, and
the NumPy exact retrieval control. One frozen embedding configuration
(`sentence-transformers/all-MiniLM-L6-v2` at the approved revision) is generated
once from the local model cache and injected into every backend, so backends
never encode text or load a model. The shared `VectorStore` contract, frozen-vector
validation, metadata filtering, and reuse of the unchanged Phase 3 metrics are
implemented in `experiments/vector_db_evaluation/`.

The harness also implements three interchangeable adapters behind a lazy factory;
a fresh-process runner with correctness (parity against the NumPy control) and
performance modes; timing, memory, storage, and persistence measurement; and strict
per-backend result schemas with recorded dataset, vector, backend, dependency, and
environment fingerprints. Generated artifacts stay under the ignored
`runtime/vector_db_evaluation/` directory, and aggregates are reported per backend
without ranking them.

Correctness and performance benchmarks **have been executed** under the frozen
configuration: nine correctness runs (three backends × unfiltered,
`category=technical_skills`, and `source_profile_id=EMB-CV-001`) completed with
zero reported metric deltas, and nine performance runs completed with 9/9
persistence round-trips verified. These are same-environment observations, not
a production selection: **no vector database winner has been selected.** Raw
artifacts are generated under the ignored `runtime/` tree and are not committed.
Offline tests under `tests/vector_db_evaluation/` cover the contracts, adapters,
runner, and measurement; they do not execute a benchmark or download a model.
See [the detailed Phase 4 documentation](experiments/vector_db_evaluation/README.md)
for the contract, CLI options, defaults, full results, and limitations.

## Getting started

The `.venv` directory exists in the current local workspace but is excluded from GitHub. It is created and managed by `uv`; do not create it manually or install packages with `pip`.

Python 3.13.5 has passed local compatibility checks for the Phase 2 environment. `pyproject.toml` declares the direct dependencies and requires Python 3.13 (`>=3.13,<3.14`); Python 3.14 is not yet supported or validated. `uv.lock` records the exact resolved versions.

Clone the repository:

### Windows PowerShell

```powershell
git clone https://github.com/hasheel18/CareerAlign-AI.git
cd CareerAlign-AI
```

### macOS/Linux

```bash
git clone https://github.com/hasheel18/CareerAlign-AI.git
cd CareerAlign-AI
```

### Dependencies

Install the environment from the committed lockfile:

```bash
uv sync --locked
```

The same command works on Windows PowerShell and macOS/Linux; `uv` selects a compatible Python 3.13 interpreter and creates `.venv` if needed. Direct dependencies are declared in `pyproject.toml`; resolved versions are recorded in `uv.lock`. Do not add, remove, or upgrade dependencies without explicit approval. Use `uv add` and `uv remove` for dependency changes and commit the updated lockfile with `pyproject.toml`.

### Local environment variables

Copy the template only into a private local file:

```powershell
Copy-Item .env.example .env
```

```bash
cp .env.example .env
```

The `.env` file is ignored by Git. Leave placeholder values empty until a provider is actually used for benchmarking, and never commit real credentials.

Before running the connectivity check, populate both required API key variables in the private `.env` file: `GOOGLE_API_KEY` for Google and `GROQ_API_KEY` for Groq. The script validates only whether these variables are present; it does not display credential values or raw provider exceptions.

### LLM connectivity check

Run the connectivity check from the repository root through the uv-managed environment:

```bash
uv run python experiments/llm_evaluation/check_connectivity.py
```

The script checks each configured model once and prints JSON results. Missing credentials cause an early failure, and any failed connectivity check results in exit code `1`.

Running this script makes external LLM API requests. Use it only with explicit approval, and do not treat its output as a formal benchmark result.

### Offline tests

The offline suite can be run from the repository root:

```bash
uv run pytest -q
```

This command is documented for reproducibility; test outcomes must be reported only after an actual execution.

## Privacy and security considerations

- Development and evaluation will use synthetic or anonymized CVs.
- Private CVs must never be committed to the repository.
- API credentials must never be committed; `.env.example` contains empty placeholders only.
- `.gitignore` excludes `.env`, `runtime/`, private CV upload paths, generated CV exports, and local caches.
- Real candidate data should not be sent to external services without explicit consent.
- Research should be limited to public employer and job-description pages, with sources retained for traceability.

## Current project status

### Completed

- Git repository initialized.
- Python virtual environment created locally.
- Initial project directory structure created.
- `.gitignore` configured.
- `.env.example` created.
- `AGENTS.md` created with project-specific development guidelines for AI coding assistants.
- This README created.
- Initial Git commit `ec9a786` created and pushed to GitHub.
- Successful GitHub publication verified.
- During Phase 1, the published repository structure was verified; the working tree was clean and `main` was synchronized with `origin/main` at that time.

### Completed milestone: API access and dependency configuration

- Phase 2 API access and dependency configuration implemented and reviewed for the three approved evaluation candidates.
- Direct dependencies declared in `pyproject.toml`; exact resolved versions recorded in `uv.lock`.
- Secure local API-key configuration documented through `.env` and `.env.example`.
- Initial connectivity results recorded for Gemini 3.5 Flash-Lite, GPT-OSS 120B, and GPT-OSS 20B; these are not benchmark results.
- Gemini 3.8 Flash temporarily deferred pending further investigation.

### Completed milestone: Synthetic evaluation dataset

- `evaluation/datasets/llm_evaluation_cases.json` defines 60 synthetic cases: 10 each for Reasoning, Instruction following, Structured output, Tool calling, Grounding, and Claim verification.
- `evaluation/datasets/synthetic_fixtures.json` supplies synthetic CV and job-description fixtures, and `evaluation/datasets/README.md` documents the schema and constraints.
- `tests/test_llm_evaluation_dataset.py` validates dataset integrity offline.

### Completed milestone: Provider-neutral evaluation harness

- `experiments/llm_evaluation/harness/` provides case normalization, provider adapters, invocation, structured-output parsing, response models, records, retry, error handling, and factory logic.
- The harness is provider-neutral; no credentials are read by the harness itself.

### Completed milestone: Evaluation storage and persistence

- Append-only JSONL execution record storage and atomic run manifests implemented in `experiments/llm_evaluation/harness/storage.py`.
- Deterministic unique run IDs, execution-ID idempotency, trailing-write crash recovery, and best-effort file permissions included.
- Storage format and policies documented in `evaluation/results/README.md`; generated runs are written under the ignored `runtime/` directory.
- Offline storage tests added in `tests/llm_evaluation/test_storage.py` and `tests/llm_evaluation/test_storage_recovery.py`.

### Completed milestone: Automated evaluation runner

- `experiments/llm_evaluation/runner.py` executes selected cases through existing adapters and persists records through `RunStore`.
- Supports full or filtered datasets, configured repetitions, and sanitized completion/provider/preparation records without reading credentials.
- Usage and offline examples are documented in `experiments/llm_evaluation/README.md`.

### Completed milestone: Evaluation metrics and rubrics

- `evaluation/metrics/` provides deterministic metrics for structured output, tool calling, and instruction formats plus rubric-based metrics for reasoning, grounding, and claim verification.
- Optional versioned rubric labels were added to the dataset without changing its fingerprint or version; the original 540-record run remains readable.
- Offline analysis and usage are documented in [`evaluation/metrics/README.md`](evaluation/metrics/README.md).

### Phase 2 evaluation results summary

The first live evaluation produced 540 attempted executions, 520 completed responses, and 20 provider failures, all rate limited. Provider failures are excluded from answer-quality scoring. The following counts are documented in [`evaluation/metrics/README.md`](evaluation/metrics/README.md):

| Model | Scorable | Passed | Failed | Pass rate | Provider failures |
|---|---:|---:|---:|---:|---:|
| Gemini Flash-Lite | 173 | 165 | 8 | 0.9538 | 7 |
| GPT-OSS 120B | 176 | 173 | 3 | 0.9830 | 4 |
| GPT-OSS 20B | 171 | 165 | 6 | 0.9649 | 9 |

Overall, 503 of 520 scorable completions passed (0.9673) and 17 failed. Per-category tables, failure examples, rubric identity, and limitations remain in [`evaluation/metrics/README.md`](evaluation/metrics/README.md). These are candidate-model, rubric-based observations; they are not a weighted benchmark, production ranking, or model-selection decision.

### Completed milestone: Phase 3A retrieval evaluation dataset

- `evaluation/datasets/embedding_evaluation_cases.json` defines 120 passages, 40 queries, and 185 graded relevance judgments for CV evidence retrieval.
- `experiments/embedding_evaluation/dataset.py` provides loading, validation, and fingerprinting; the approved fingerprint is `emb-0f9ea5242a8a65554aca4c8168989a00654024898d06abf68a12c4969dade9c2`.
- `tests/test_embedding_evaluation_dataset.py` validates the dataset offline.
- Methodology, limitations, and the Phase 3B design contract are documented in [`experiments/embedding_evaluation/README.md`](experiments/embedding_evaluation/README.md).

### Completed milestone: Phase 3B comparative retrieval evaluation

- `experiments/embedding_evaluation/` implements model formatting, retrieval, graded metrics, timing/memory measurement, result persistence, and a fresh-process benchmark runner.
- Three approved embedding components were compared under CPU-only execution with one thread and 25 ms RSS sampling; the results are summarized above and detailed in [`experiments/embedding_evaluation/README.md`](experiments/embedding_evaluation/README.md).
- Offline tests covering Phase 3 behavior live in `tests/embedding_evaluation/`.

### Completed milestone: Phase 4 vector database evaluation

- `experiments/vector_db_evaluation/` implements the shared store contract,
  frozen vectors, NumPy control, three backend adapters, a fresh-process runner,
  and timing/memory/storage/persistence measurement.
- One frozen encoder configuration (`all-MiniLM-L6-v2` at the approved revision)
  was generated once and injected into every backend; the dataset fingerprint
  `emb-0f9ea5…` and vector fingerprint `vdb-2c3201…` are recorded in the results.
- Correctness parity against the NumPy control covered unfiltered,
  category-filtered, and profile-filtered slices: all nine runs completed with
  zero reported metric deltas.
- All nine performance runs completed with verified persistence round-trips.
  FAISS was fastest in this environment for latency, process-level high-water
  memory, and storage; Chroma had the fastest reopen. These are
  same-environment measurements, not a universal ranking, and **no production
  backend has been selected**.
- Offline tests live in `tests/vector_db_evaluation/`; detailed results,
  configuration, and limitations are in
  [`experiments/vector_db_evaluation/README.md`](experiments/vector_db_evaluation/README.md).

### Completed milestone: Phase 6 ingestion foundation

- `backend/schemas/ingestion.py` defines immutable production contracts independent of `experiments/`: `DocumentRequest`, `DocumentInput`, `DocumentBlock`, `ParsedDocument`, `Chunk`, `ChunkMetadata`, `EmbeddedDocument`, `EmbeddingIdentity`, `IndexingReceipt`, `IngestionResult`, and their enums.
- `backend/ingestion/` provides lazy PDF (`pypdf==7.4.2`) and DOCX (`python-docx==1.2.0`) parsers, input and OOXML archive-safety validation, sanitized errors, deterministic section-aware chunking, and `DocumentIngestor`.
- Embedding generation is provider-neutral through `EmbeddingGenerator` and `build_embedding_generator(identity, encoder, ...)`, with batching, role formatting, and vector validation. `ingest_embedded()` explicitly returns an in-memory `EmbeddedDocument` owning a defensive, read-only copy of its vectors; `ingest()` preserves optional indexing when both an embedder and a sink are injected.
- No uploaded bytes or extracted text are persisted; document IDs are server-generated and candidate IDs are opaque. Offline synthetic tests live in `tests/ingestion/`.

### Completed milestone: Phase 7 Groups 1–5 — provider-neutral CV evidence retrieval foundation

Implemented on the integration branch (final Group 5 commit `344d364`) and promoted to `main` through PR #30 (merge commit `2668236`); provider-neutral, with injected encoders and a non-persistent NumPy in-memory reference adapter. No production embedding model or vector database has been selected.

- **Group 1 — Retrieval contracts:** `backend/schemas/retrieval.py` defines immutable `CorpusScope`, `CorpusNamespace`, `RetrievalQuery`, `RetrievalResult`, `RetrievedEvidence`, `VectorMatch`, `FilterField`, `MetadataCondition`, `RetrievalFilter`, `EmbeddingFormatSpec`, `SimilarityMetric`, `EmbeddingCompatibility`, `EmbeddingProfile`, and `validate_embedding_compatibility` (eight individual fields: model ID, revision, dimension, query prefix, document prefix, max tokens, normalization, similarity metric). `backend/rag/errors.py` provides a sanitized error taxonomy.
- **Group 2 — Embedding profile integration:** `EmbeddingProfileConfig` and `InjectedEmbeddingGenerator.profile` (`backend/ingestion/embeddings.py`) expose declarative role prefixes, optional L2 normalization, and similarity metric from the same configuration used by `embed()`, with an additive `EmbeddingProfileProvider` protocol in `backend/rag/ports.py`. `max_tokens` is declarative only; no tokenization or truncation is performed.
- **Group 3 — Retrieval interfaces and adapter contracts:** `ChunkVectorStore` and `ChunkResolver` protocols (`backend/rag/ports.py`), `validate_store_compatibility`, `ensure_deterministic_hits`, and `translate_store_error`, plus `InMemoryChunkVectorStore` (`backend/rag/adapters/`), a namespace-partitioned NumPy exact reference implementation that supports `COSINE` and `DOT_NORMALIZED`, allow-listed metadata filters, deterministic ranking, and atomic batch validation.
- **Group 4 — Query-side retrieval service:** `ChunkRetriever.retrieve` (`backend/rag/retriever.py`) validates complete embedding compatibility before embedding, embeds with `role="query"`, validates query vectors via Phase 6 `validate_embedding_vectors`, calls `store.search`, resolves chunks with the same scope, matches by `chunk_id` without reordering or omitting evidence, and constructs `RetrievedEvidence`/`RetrievalResult` with sanitized error translation.
- **Group 5 — Index-time namespace enforcement:** `index_cv_document` (`backend/rag/indexing.py`) validates scope and embedding compatibility before embedding or indexing, binds a caller-supplied server-owned `CorpusNamespace` to `DocumentIngestor.ingest_embedded()` output, passes the exact scope to `ChunkVectorStore.upsert`, and verifies the `IndexingReceipt`. Adapter `_require_scope` now delegates opaque scope-format enforcement to the shared guard without `assert`.
- **Candidate namespace enforcement boundary:** `CorpusNamespace` requires an opaque `scope-<32 lowercase hex>` token for `CorpusScope.CV`; `EMPLOYER` and `JOB_DESCRIPTION` are reserved placeholders with no implemented pipelines. The in-memory adapter partitions upsert, search, resolve, and delete by `(corpus, candidate_scope)` and fails closed on missing or malformed scopes; the shared `require_cv_scope()` guard is used by indexing, retrieval, deletion, and the adapter, which propagate the exact scope. **This is contract and interface enforcement only with a caller-supplied server-owned token: authentication, trusted scope issuance, any `candidate_id` mapping, and runtime candidate isolation are not implemented.**
- Offline tests live in `tests/retrieval/` and `tests/ingestion/test_embedding_profiles.py`, using deterministic injected encoders; no real candidate data, model weights, network calls, or committed runtime artifacts are involved.

### Completed milestone: Phase 7 Group 7 — CV evidence lifecycle and vector-store conformance

Implemented on the integration branch and promoted to `main` through PR #30 (merge commit `2668236`); provider-neutral, with no production embedding model, vector database, persistence, authentication, or HTTP retrieval endpoint.

- **Shared CV scope guard:** `require_cv_scope()` in `backend/rag/scope.py` enforces the opaque CV scope format with `fullmatch` and raises the sanitized `InvalidScopeError` without `assert` or token exposure. Indexing, retrieval, deletion, and the in-memory reference adapter all delegate to this guard; `ChunkRetriever.retrieve` now rejects invalid or tampered scopes before compatibility checks, embedding, or store calls.
- **Scope-bound deletion:** `delete_cv_document()` in `backend/rag/lifecycle.py` validates scope, `DOCUMENT_ID_PATTERN`, and `ChunkVectorStore` capability in that order, passes the exact original `CorpusNamespace` to `store.delete`, performs no embedding, and translates storage errors into sanitized retrieval errors while preserving internal exception chaining.
- **Vector-store conformance:** `tests/retrieval/store_contract.py` defines a reusable, parametrizable protocol conformance suite depending only on `ChunkVectorStore`/`ChunkResolver` behavior: complete compatibility requirements, atomic batch upsert validation against pre-existing records, scope partitioning, allow-listed filters (including filter-before-top-k), both similarity metrics, deterministic tie ordering, top-k behavior, scoped deletion, and fail-closed resolution. `tests/retrieval/test_in_memory_contract.py` runs that reusable suite against `InMemoryChunkVectorStore` and separately tests the adapter-specific `stored_vector()` read-only inspection hook, which is not part of the retrieval protocols.
- **Lifecycle coverage:** `tests/retrieval/test_scope_guard.py`, `test_lifecycle.py`, `test_lifecycle_integration.py`, and `test_lifecycle_e2e.py` verify scope rejection and validation precedence, exact scope propagation, wrong-scope deletion safety, index → retrieve → delete → re-index workflows across two candidate scopes with PDF/DOCX inputs, provenance and redaction expectations, and failure cases where deletion succeeds but re-indexing fails during embedding or storage upsert. **Delete-then-index remains non-transactional:** atomic replacement and rollback are not guaranteed.

### Not yet implemented / out of scope

- Production embedding model selection/loader and concrete persistent vector database adapters remain unselected; Phase 3B and Phase 4 evaluated candidates but selected no winner.
- Authentication, trusted candidate-scope issuance, `candidate_id` mapping, and runtime candidate isolation beyond interface-level namespace propagation.
- HTTP retrieval or indexing endpoints; the Phase 6.1 FastAPI application remains an ingestion-only verification surface.
- Employer RAG and job-description pipelines, Research Agent, Adaptation Agent, Verification Agent, and LangGraph orchestration functionality.
- Ragas-based LLM-only, traditional RAG, and Agentic RAG comparison.
- Weighted benchmark reports and production model selection; the metrics layer reports categories separately and does not rank models.
- Final LLM, embedding model, and vector database selection; Phase 4 has executed benchmarks but no winner.
- Committing raw Phase 4 result artifacts; they remain under ignored `runtime/`.
- Remaining planned quality tooling; Pytest and the Phase 2/Phase 3/Phase 4/Phase 6/Phase 7 Groups 1–7 test suites are in place.
- Atomic/transactional CV document replacement and rollback; delete-then-index is non-transactional and a failed re-index leaves the deleted document unavailable.
- Source-level digest propagation into retrieved evidence; `EmbeddedDocument.source_sha256` is currently not propagated through indexing into `RetrievedEvidence.source_sha256` (which remains `None`). Chunk-level SHA-256 digests and source references remain available and intact; source-level digest propagation is deferred to a future approved task.
- Token-limit enforcement or auditing (`EmbeddingFormatSpec.max_tokens` is declarative only) and verified CV export.
- Full application backend and React frontend.
- Deployment.

CareerAlign AI remains under active development. Phase 1 is completed; Phase 2 implementation and the first live evaluation are complete; Phase 3 — Retrieval Evaluation is completed; Phase 4 — Vector Database Evaluation has an implemented harness with executed correctness and performance benchmarks and no backend selection; Phase 6 has an implemented production ingestion foundation with provider-neutral embedding integration; Phase 7 Groups 1–7 provide a completed provider-neutral CV evidence retrieval foundation, merged into `main` through PR #30 with namespace-partitioned in-memory indexing, `ChunkRetriever`, `index_cv_document`, a shared CV scope guard, and `delete_cv_document` (non-transactional delete-then-index); no production LLM, embedding model, vector database, authentication, persistence, HTTP retrieval endpoint, or agent functionality is available yet.
