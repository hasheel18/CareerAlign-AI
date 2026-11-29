# CareerAlign AI

> Agentic RAG for evidence-grounded CV adaptation.

**Status:** Under active development. Phase 1 is completed; Phase 2 — LLM Evaluation is in progress; Phases 3–15 are pending.

Phase 1 project initialization is complete, including the repository scaffolding and configuration. The AI capabilities described below are the target design and are not implemented yet.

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

Evaluation will compare **LLM-only**, **traditional RAG**, and **Agentic RAG** approaches. No benchmark results are available yet.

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

The architecture below is the target design; the agents, retrieval pipeline, and evaluation harness are not implemented yet.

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

These choices are selected as the project's working stack, but dependency manifests are not present yet and no application code has been implemented.

### Under evaluation

- **LLM provider and model** — Google Gemini and Groq are provisional benchmarking candidates only.
- **Embedding model** — to be selected after embedding evaluation.
- **Vector database** — to be selected after vector database evaluation.

These selections will be justified through the experiments in `experiments/llm_evaluation/`, `experiments/embedding_evaluation/`, and `experiments/vector_db_evaluation/`. No final model or database has been chosen.

### Hosting

**To be determined.**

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

Quality tooling, including Pytest, Ruff, mypy, ESLint, Prettier, and GitHub Actions, will be introduced incrementally during the appropriate development phases. None of these tools have been installed or configured for the project yet.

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

Structure shown after this README is added; `.git` and `.venv` are excluded.

```text
.
├── .env.example
├── .gitignore
├── AGENTS.md
├── README.md
├── backend/
│   ├── agents/.gitkeep
│   ├── api/.gitkeep
│   ├── rag/.gitkeep
│   ├── schemas/.gitkeep
│   ├── services/.gitkeep
│   ├── tools/.gitkeep
│   └── workflows/.gitkeep
├── docs/.gitkeep
├── evaluation/
│   ├── datasets/.gitkeep
│   ├── metrics/.gitkeep
│   └── results/.gitkeep
├── experiments/
│   ├── embedding_evaluation/.gitkeep
│   ├── llm_evaluation/.gitkeep
│   └── vector_db_evaluation/.gitkeep
├── frontend/.gitkeep
└── tests/.gitkeep
```

## Development roadmap

Phase 1 is completed. Phase 2 — LLM Evaluation is in progress; Phases 3–15 are pending.

| Phase | Name | Status |
|---:|---|---|
| 1 | Project initialization | Completed |
| 2 | LLM evaluation | In progress |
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

The `.venv` directory exists in the current local workspace but is excluded from GitHub. After cloning the repository, create your own virtual environment.

Python 3.13.5 is currently used for local development, but final dependency compatibility has not yet been validated. Dependency installation instructions will be added incrementally as dependencies are selected and introduced during subsequent development phases.

### Windows PowerShell

```powershell
git clone https://github.com/hasheel18/CareerAlign-AI.git
cd CareerAlign-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

If multiple Python versions are installed and the Python launcher is available, use `py -3.13 -m venv .venv` to select Python 3.13 explicitly.

### macOS/Linux

```bash
git clone https://github.com/hasheel18/CareerAlign-AI.git
cd CareerAlign-AI
python3 -m venv .venv
source .venv/bin/activate
python --version
```

Use `python3.13 -m venv .venv` if Python 3.13 is installed under that command name.

### Local environment variables

Copy the template only into a private local file:

```powershell
Copy-Item .env.example .env
```

```bash
cp .env.example .env
```

The `.env` file is ignored by Git. Leave placeholder values empty until a provider is actually used for benchmarking, and never commit real credentials.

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
- Published repository structure verified; local working tree clean and `main` synchronized with `origin/main`.

### Not yet implemented

- All research, retrieval, adaptation, verification, and agent orchestration functionality.
- LLM, embedding model, and vector database selection.
- Benchmark results and evaluation reports.
- Verified CV export.
- FastAPI backend and React frontend.
- Deployment.

CareerAlign AI remains under active development. Phase 1 is completed, Phase 2 — LLM Evaluation is in progress, and no AI functionality should be assumed available yet.
