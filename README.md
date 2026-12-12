# CareerAlign AI

> Agentic RAG for evidence-grounded CV adaptation.

**Status:** Under active development. Phase 1 is completed; Phase 2 — LLM Evaluation implementation and the first live evaluation are complete; Phases 3–15 are pending. No production LLM has been selected.

Phase 1 project initialization is complete, including the repository scaffolding and configuration. The AI capabilities described below remain target design, except for the Phase 2 evaluation subsystem. The Phase 2 API access and dependency configuration milestone is completed and reviewed; the synthetic dataset, provider-neutral harness, execution storage, automated runner, metrics layer, and first live evaluation are complete. Application code outside the evaluation subsystem has not been implemented yet.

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
- Experiment harnesses for LLM, embedding model, and vector database selection.
- Evaluation with Ragas and Pytest.
- Minimal FastAPI backend and React/Vite/Tailwind interface for future demos.

## Proposed AI architecture

The architecture below is the target design; the agents, retrieval pipeline, adaptation, and verification components are not implemented yet. The Phase 2 provider-neutral evaluation harness is implemented in `experiments/llm_evaluation/`; it does not perform CV adaptation or claim verification on real candidates.

### Research Agent

The Research Agent will use employer-focused retrieval tools to identify relevant company context. Employer website content will be collected, processed, embedded, indexed, and retrieved through the employer RAG pipeline.

### RAG responsibilities

Two retrieval responsibilities are planned:

- **Employer RAG** handles public employer and job-description content collected from websites. This content will be processed, embedded, indexed, and retrieved to provide role and company context.
- **CV evidence retrieval** is a separate responsibility that queries the candidate's original CV. It supports the Adaptation Agent and Verification Agent by supplying source evidence for grounding and claim checks.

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

These choices are selected as the project's working stack. Project dependencies are managed using `uv` through `pyproject.toml` and `uv.lock`. Application code outside the evaluation subsystem has not been implemented yet.

### Under evaluation

- **LLM provider and model** — Google Gemini and Groq are evaluation candidates only; see [Phase 2 API configuration](#phase-2-api-configuration) for approved model IDs and project-specific rate-limit observations.
- **Embedding model** — to be selected after embedding evaluation.
- **Vector database** — to be selected after vector database evaluation.

These selections will be justified through the experiments in `experiments/llm_evaluation/`, `experiments/embedding_evaluation/`, and `experiments/vector_db_evaluation/`. No final model or database has been chosen.

### Hosting

**To be determined.**

## Phase 2 API configuration

The Phase 2 API access and dependency configuration milestone is completed and reviewed. This work verifies provider access only. The subsequent Phase 2 milestones — synthetic dataset, harness, storage, runner, metrics, and first live evaluation — are complete. No final production LLM has been selected.

### Approved evaluation candidates

| Candidate | Provider | Model ID | Observed RPM | Observed TPM | Observed RPD |
|---|---|---:|---:|---:|---:|
| Gemini 3.5 Flash-Lite | Google | `gemini-3.5-flash-lite` | 15 | 250000 | 500 |
| GPT-OSS 120B | Groq | `openai/gpt-oss-120b` | 30 | 8000 | 1000 |
| GPT-OSS 20B | Groq | `openai/gpt-oss-20b` | 30 | 8000 | 1000 |

The values above are **project-specific observations** for this project's free-tier setup, not permanent provider guarantees. Verify current provider documentation and project quotas before changing test volume.

### Initial connectivity results

| Candidate | Result | Latency | Token usage |
|---|---:|---:|---:|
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

Pytest is installed in the pinned Phase 2 environment, and an offline test suite exists under `tests/` covering dataset, harness, storage, runner, metrics, and configuration behavior. Ruff, mypy, ESLint, Prettier, and GitHub Actions remain planned and have not been installed or configured for the project yet.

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
│   ├── api/.gitkeep
│   ├── rag/.gitkeep
│   ├── schemas/.gitkeep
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
│   ├── embedding_evaluation/.gitkeep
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
│   └── vector_db_evaluation/.gitkeep
├── frontend/.gitkeep
└── tests/
    ├── .gitkeep
    ├── test_llm_evaluation_dataset.py
    └── llm_evaluation/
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
```

## Development roadmap

Phase 1 is completed. Phase 2 — LLM Evaluation implementation and the first live evaluation are complete, with no production model selected; Phases 3–15 are pending.

| Phase | Name | Status |
|---:|---|---|
| 1 | Project initialization | Completed |
| 2 | LLM evaluation | Completed: implementation and first live evaluation; no production selection |
| 3 | Embedding model evaluation | Pending |
| 4 | Vector database evaluation | Pending |
| 5 | LangGraph fundamentals | Pending |
| 6 | Data processing and ingestion | Pending |
| 7 | RAG pipeline implementation | Pending |
| 8 | Agent tool development | Pending |
| 9 | Individual agent development | Pending |
| 10 | Multi-agent orchestration | Pending |
| 11 | Agentic RAG evaluation | Pending |
| 12 | FastAPI backend | Pending |
| 13 | React frontend | Pending |
| 14 | System testing and security | Pending |
| 15 | Documentation and deployment | Pending |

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

### Not yet implemented / out of scope

- Research Agent, retrieval pipeline, Adaptation Agent, Verification Agent, and LangGraph orchestration functionality.
- Ragas-based LLM-only, traditional RAG, and Agentic RAG comparison.
- Weighted benchmark reports and production model selection; the metrics layer reports categories separately and does not rank models.
- Final LLM, embedding model, and vector database selection.
- Verified CV export.
- FastAPI backend and React frontend.
- Deployment.

CareerAlign AI remains under active development. Phase 1 is completed; Phase 2 implementation and the first live evaluation are complete; no AI application functionality should be assumed available yet, and no production LLM has been selected.
