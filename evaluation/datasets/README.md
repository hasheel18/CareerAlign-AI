# Phase 2 synthetic evaluation dataset

This directory contains the provider-neutral synthetic cases used for the Phase 2 candidate-model comparison. It defines data only: no evaluation runner, scoring engine, model ranking, tool execution, or RAG comparison is implemented here.

## Files

- `llm_evaluation_cases.json` — dataset metadata and 60 cases.
- `synthetic_fixtures.json` — 4 synthetic CV fixtures and 6 synthetic job-description fixtures.
- `README.md` — this schema and policy document.

Validation lives in `tests/test_llm_evaluation_dataset.py`.

## Dataset schema

Top-level object with exactly these fields:

| Field | Type | Rule |
|---|---|---|
| `dataset_id` | string | Stable identifier, `phase2-llm-cases-v1` |
| `version` | integer | `1` |
| `description` | string | Human-readable purpose |
| `repetitions_per_case` | integer | `3`; the future harness repeats each case three times |
| `cases` | array | Exactly 60 case objects |

### Common case fields

Every case has these six required fields; category-specific optional fields are documented below:

| Field | Type | Rule |
|---|---|---|
| `id` | string | Unique; matches `^P2-[A-Z-]+-\d{3}$` |
| `category` | string | One of the six categories below |
| `prompt` | string | Non-empty, provider-neutral, self-contained |
| `expected_behavior` | string | Non-empty rubric-oriented description, not a score |
| `fixture_ids` | array of strings | Each ID resolves in `synthetic_fixtures.json`; may be empty |
| `provenance` | string | Constant `synthetic` |

### Optional category-specific fields

`Tool calling` cases may add these two fields:

| Field | Type | Rule |
|---|---|---|
| `tool_definitions` | array | One or more provider-neutral tool definitions |
| `expected_tool_calls` | array | Empty means no tool call should occur; otherwise entries reference defined tools |

`Structured output` cases add `response_schema` and may add `semantic_constraints`:

| Field | Type | Rule |
|---|---|---|
| `response_schema` | object | Required on every Structured output case; provider-neutral JSON Schema using the subset below |
| `semantic_constraints` | object | Optional; task rules that are not JSON Schema keywords |

A tool definition has exactly `name` (string), `description` (string), and `parameters`. `parameters` has exactly `type: "object"`, `properties` mapping argument names to objects containing only `type`, `required` as an array of property names, and `additionalProperties: false`. Supported argument types are `string`, `integer`, `number`, and `boolean`.

An expected tool call has exactly `tool` (a name from `tool_definitions`) and `arguments` (an object whose keys are declared properties, containing every required argument with a value of the declared type). Booleans, integers, and numbers are distinct types.

### Structured output response schemas

`response_schema` describes the required output shape only. It uses exactly this supported JSON Schema subset, including inside nested objects and arrays:

- `type`: `object`, `array`, `string`, `integer`, `number`, `boolean`
- `properties`
- `required`
- `additionalProperties`: `false` where the prompt requires exclusivity
- `items`
- `enum` (used for closed sets and integer ranges)
- `minItems`
- `maxItems`
- `uniqueItems`

`minItems` and `maxItems` together express an exact array length; `uniqueItems: true` requires distinct array elements. Schemas do not contain expected answer values.

`semantic_constraints` records task rules that the supported JSON Schema subset cannot express. The only currently defined key is `array_order`; its supported value is `ascending_lexicographic`. This is a **semantic constraint, not a JSON Schema keyword**: the schema checks structure, while ordering is checked separately by the future harness.

Provider-neutral local JSON parsing and validation will be implemented in the harness separately. This dataset defines data only; no validator exists here.

### Optional evaluation rubric field

Cases in the Reasoning, Instruction following, Grounding, and Claim
verification categories may include an optional `evaluation` object. It is
versioned with `rubric_version` and declares a `method` plus explicit,
machine-readable criteria derived from the case prompt, `expected_behavior`,
and referenced fixtures. The field is intentionally excluded from
`fingerprint_dataset()`, so adding or refining rubrics does not change the
dataset fingerprint, dataset version, or the meaning of earlier runs.

Grounding cases with `supported_facts` also declare `evidence_phrases` whose
alternatives appear in the referenced CV fixture; these prevent question or
claim restatement from counting as evidence. Claim-verification evidence
phrases follow the same rule and must be anchored to the CV source.

Supported methods are `reasoning`, `instruction`, `grounding`, and
`claim_verification`. Their implementations and limits are documented in
`evaluation/metrics/README.md`. Unlabeled or ambiguous criteria are recorded in
rubric `notes` rather than fabricated. For example, `P2-REASON-003` records that
the manual-review element in its `expected_behavior` is not stated in the prompt
and needs clarification before it can be scored.

## Categories and mapping

The dataset contains exactly 10 cases for each of these six quality categories:

1. Reasoning
2. Instruction following
3. Structured output
4. Tool calling
5. Grounding
6. Claim verification

Latency and Reliability are evaluation criteria in the README methodology, but they are measured by the future harness across executions; they are not dataset categories and receive no cases here.

### Tool calling scenarios

The 10 tool-calling cases cover:

- valid tool selection from among multiple available tools,
- correct argument names and types, including boolean, integer, and number arguments,
- multi-step calls with more than one expected call,
- no-call cases where `expected_tool_calls` is empty because the prompt says to answer directly.

Tool definitions and expected calls are data descriptions only. No tool is executed, and no provider adapter is implemented.

## Fixtures and provenance

`synthetic_fixtures.json` contains `cv-001`–`cv-004` (type `cv`) and `jd-001`–`jd-006` (type `job_description`). Each fixture has `id`, `type`, `provenance: "synthetic"`, and structured `content`. CVs provide `summary`, `skills`, and `experience` evidence entries; job descriptions provide `title` and `requirements`.

Every Grounding and Claim verification case references at least one CV fixture. Job descriptions are context only and must never be used as evidence of candidate experience.

All names, roles, skills, and text are authored for evaluation only. No real candidate data, personal information, credentials, email addresses, URLs, phone numbers, or long identifier-like digit strings are permitted. Cases must not mention provider-specific model identifiers.

## Repetition policy

`repetitions_per_case` is metadata for the future harness. The dataset stores 60 unique cases, not 180 rows. Three repetitions per case produce 180 executions per model and 540 executions across the three approved candidates.

## Validation

Run from the repository root:

```bash
uv run pytest -q tests/test_llm_evaluation_dataset.py
```

The tests are deterministic and offline: they read only these JSON files, use standard-library JSON parsing, and make no network or API calls.

## Out of scope

Evaluation runner, weighted metrics, scoring engine, model ranking, provider adapters, tool execution, external API calls, and LLM-only versus RAG versus Agentic RAG comparisons.
