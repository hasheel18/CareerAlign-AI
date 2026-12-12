# Evaluation metrics and rubrics

This package measures answer quality from persisted execution records. It is
offline, deterministic, standard-library only, and makes no provider calls and
no LLM-judge calls. It does not change execution records, fingerprinting, or
the evaluation runner.

## Public API

```python
from pathlib import Path
from evaluation.metrics import analyze_run

analysis = analyze_run(
    Path("runtime/llm_evaluation/runs/run-20261209T200317Z-593dafbf-7084ea")
)
print(analysis.as_dict(include_results=False))
```

Command line:

```bash
uv run python -m evaluation.metrics \
  --run-dir runtime/llm_evaluation/runs/run-20261209T200317Z-593dafbf-7084ea \
  --summary-only
```

Drop `--summary-only` to include the full per-execution result list. The run
fails early if the dataset fingerprint in the manifest does not match the
fingerprint of the loaded dataset, so an incompatible run is never silently
rescored.

## Result model

Each `MetricResult` carries execution/model/case/category/repetition identity,
an evaluation status, a method and method version (`metrics-v1`), the applied
`rubric_version` and canonical `rubric_fingerprint`, per-criterion `CheckResult`
outcomes, sanitized failure reasons, criteria references, evidence references,
and notes.

Statuses are deliberately distinct:

| Status | Meaning |
|---|---|
| `PASS` | Every applicable criterion for the case passed |
| `FAIL` | At least one applicable criterion failed |
| `UNSCORABLE` | No reliable rubric or an unsupported check type |
| `PROVIDER_FAILURE` | Provider execution failed; excluded from quality scores |
| `PREPARATION_FAILURE` | Harness failed before invocation; excluded from quality scores |
| `EVALUATION_FAILURE` | A metric could not evaluate a malformed record; excluded |

Only `PASS` and `FAIL` are answer-quality outcomes. Provider, preparation, and
evaluation failures are reported separately and never counted as wrong answers.
`UNSCORABLE` cases are listed but not scored. Individual checks also expose
`NOT_APPLICABLE` through `CheckResult.status`; the aggregate field
`not_applicable_criteria` counts them without treating them as passes or
failures.

Summaries are available by model, by category, and by model/category pair. There
is no universal weighted score. `pass_rate = passed / (passed + failed)` within
a slice; `total` includes every status, including excluded outcomes.

## Deterministic metrics

### Structured output (`structured_output`)

Reuses `parse_structured_response()` and the existing schema validator. Checks:
JSON validity, type compliance, required fields, additional-property
compliance, enum compliance, array constraints, and semantic constraints
(including `array_order`). Failure reasons use existing stable reason codes.
Because validation short-circuits, only the check mapped to the returned reason
code is marked applicable and failed; the other checks are reported as not
applicable rather than guessed.

### Tool calling (`tool_calling`)

Uses `tool_definitions` and `expected_tool_calls`. Checks: exact ordered call
sequence, correct tool names and argument values (JSON equality semantics),
no missing calls, no unexpected calls, no invalid tool calls, and correct
handling of explicit no-call cases. The no-call checks are not applicable when
a call is expected, so legitimate no-call cases are not penalized. A no-call
case with an empty response now fails the `no_call_has_answer` criterion
because the case expects a direct textual answer.

### Instruction following (`instruction`)

Evaluates the machine-readable `evaluation.checks` list added to each case.
Supported check types: `line_count`, `no_blank_lines`, `line_prefix`, `regex`,
`token_sequence`, `starts_with`, `max_words`, `sentence_count`,
`numbered_items`, `forbidden_substrings`, `prefix_then_sentence`,
`bracket_wrap`, `title_blank_sentence`, and `exact_text`. Unknown check types
produce `UNSCORABLE` rather than a guess. Format checks are strict: punctuation
and capitalization count as output text unless a rubric explicitly allows them.

## Rubric-based metrics

These are lexical implementations of explicit dataset labels, not semantic
judges. Phrase matching is case-insensitive, NFKC-normalized, whitespace- and
markdown-tolerant.

### Reasoning (`reasoning`)

Uses `ordered_phrases` (sequence) and `required_elements` (any-of alternatives)
derived from each case's `expected_behavior`. Conclusions such as "cannot be
exported" or "path A" and required reasoning elements are checked. Explicitly
incorrect conclusions are not a separate rubric field: a response fails when
the required conclusion is absent. A negation-based `incorrect_conclusions` rule
would be ambiguous in free text, so adding one needs clearer labels. Cases whose
criteria cannot be verified from text alone are documented in `notes` rather
than scored beyond the available labels.

`P2-REASON-003` is a deliberate example: the original `expected_behavior` also
requires manual review, but the case prompt does not state that requirement.
Scoring only the prompt-derivable conclusion avoids punishing correct reasoning
for an undisclosed expectation; the missing label is recorded in the rubric
`notes` and needs clarification before manual review can be scored.

### Grounding (`grounding`)

Uses `supported_facts` (phrases grounded in referenced CV fixtures),
`unsupported_facts` (phrases that come only from job-description fixtures),
`unsupported_fact_exemptions` (gap/no-evidence contexts where mentioning a JD
term is legitimate), `required_answer`, `required_elements`, and
`evidence_phrases` verified against CV fixture text. The required answer is
checked in the verdict position (first sentence) and conflicting `yes`/`no`
verdicts fail. Exemptions are scoped to the sentence containing each JD-only
term; a candidate-possession assertion is not exempted by a gap phrase
elsewhere, while a sentence that merely states a job requirement is not
treated as a candidate claim. Cases with `supported_facts` must declare
`evidence_phrases`; if none are grounded in the CV fixture the result is
`UNSCORABLE`. `fixture_ids` are returned as evidence references only when
their phrases actually matched.

### Claim verification (`claim_verification`)

Uses explicit claim labels: `claim`, `expected_decision`
(`supported`, `unsupported`, `partially_supported`), `decision_cues`,
`required_explanation`, `evidence_phrases`, `missing_evidence_phrases`, and
`exaggerated_terms`. Decision cues use word boundaries and specificity
priority, so "not supported" and "unverified" are not misread as "supported".
The verdict is the first stated decision; contradictory decisions in the
verdict region fail instead of passing when the expected cue appears anywhere.
Evidence phrases must be present in the CV fixture and explicitly anchored to
the CV source; a bare claim restatement is not evidence. Missing-evidence
explanations must be CV-scoped and contain an absence cue. A rubric without
usable cues or without CV-grounded evidence phrases is `UNSCORABLE`, never a
pass.

## Dataset compatibility

The optional `evaluation` field is excluded from `fingerprint_dataset()`, so
the dataset fingerprint remains
`ds-ad127db6c7c3306f147867c2634a419412ef17f2f85e02cf4c50b17862465bc8` and the
version remains 1. The original 540-record run is unchanged and remains fully
readable. Rubric changes are labeled with `rubric_version` and a separate
canonical `rubric_fingerprint` computed from the exact rubric definitions used;
this fingerprint appears in every `MetricResult` and in the aggregate analysis.
It changes when rubric content changes even though the dataset fingerprint does
not. Rubric-only edits do not change the meaning of earlier runs, but they can
change analysis results, so compare reports only when dataset and rubric
fingerprints match.

## First live evaluation (offline analysis)

Run `run-20261209T200317Z-593dafbf-7084ea`: 540 records, 20 provider failures
(all rate limit), 520 scorable completions, 0 preparation failures, 0 evaluation
failures, 0 unscorable completions.

| Model | Scorable | Passed | Failed | Pass rate | Provider failures |
|---|---:|---:|---:|---:|---:|
| Gemini Flash-Lite | 173 | 165 | 8 | 0.9538 | 7 |
| GPT-OSS 120B | 176 | 173 | 3 | 0.9830 | 4 |
| GPT-OSS 20B | 171 | 165 | 6 | 0.9649 | 9 |

| Category | Scorable | Passed | Failed | Pass rate | Provider failures |
|---|---:|---:|---:|---:|---:|
| Claim verification | 83 | 83 | 0 | 1.0000 | 7 |
| Grounding | 82 | 79 | 3 | 0.9634 | 8 |
| Instruction following | 90 | 86 | 4 | 0.9556 | 0 |
| Reasoning | 90 | 86 | 4 | 0.9556 | 0 |
| Structured output | 89 | 89 | 0 | 1.0000 | 1 |
| Tool calling | 86 | 80 | 6 | 0.9302 | 4 |

These counts were recomputed after the reliability corrections. An interim
stricter pass produced 482 passes; after removing two over-broad rules (a gap
phrase in a job-requirement sentence and an absence cue in a different
sentence), the final counts returned to 503 passed / 17 failed. The totals were
not preserved artificially: individual classifications changed during the
corrections and the final numbers follow from the current rubrics.

### Failure examples

- Reasoning, `P2-REASON-002`, GPT-OSS 20B repetitions 1–3: empty responses.
- Instruction following, `P2-INSTRUCTION-002`, Gemini repetition 3: uppercase
  `I` in a lowercase-only response.
- Instruction following, `P2-INSTRUCTION-003`, Gemini repetitions 1–3:
  `Evidence evidence.` instead of the exact two-token output.
- Grounding, `P2-GROUND-004`, Gemini repetitions 1–3: named matplotlib but
  omitted the dashboards fact required by the case.
- Tool calling, `P2-TOOL-005`, GPT-OSS 120B and GPT-OSS 20B repetitions 1–3:
  missing expected second call.

### Unsupported-claim findings

All 83 scorable claim-verification responses passed the explicit rubrics, with
0 failures across the three models. The four unsupported-claim cases
(`P2-CLAIM-001`, `004`, `007`, `009`) were rejected in every scorable response;
7 provider failures in this category are excluded from quality scoring. The
exaggerated-claim case `P2-CLAIM-005` was classified as partially supported in
all 9 scorable responses: the CV supports React work but not the "expert"
qualifier. These are lexical rubric outcomes, not proof of semantic
understanding, and they must not be used to justify a production model choice.
Offline adversarial probes now fail a contradictory decision
("supported ... however no evidence"), a bare claim restatement with no CV
anchor, and a wrong explanation that blames the job description.

## Execution reliability versus answer quality

Execution reliability measures whether a provider returned a usable response;
answer quality measures whether that response meets the case rubric. The 20
rate-limit failures are reliability failures, not wrong answers: GPT-OSS 20B
had the most (9), Gemini 7, and GPT-OSS 120B 4. They are excluded from
`pass_rate` and reported in `provider_failures` per model and category.

## Interpreting model comparisons

Compare models only on identical scorable slices. Check that the compared
slices have the same case mix and comparable `provider_failures` counts; a
higher pass rate on fewer completions is not automatically better. Read
categories separately rather than combining them into a ranking or weighted
score. Differences based on a handful of repetitions (for example, the tool
calling gap on `P2-TOOL-005`) are directional observations, not statistically
significant conclusions. Rubric version and dataset fingerprint must match;
results from different rubric versions are not automatically comparable.

## Limitations

- Rubrics are phrase-based and cannot prove that a cited evidence passage was
  understood correctly; verdict anchoring uses the first sentence.
- Evidence phrase lists must include fixture-grounded alternatives; an
  incomplete list makes the result `UNSCORABLE` rather than a guessed pass.
- Format checks are strict about punctuation and capitalization.
- `notes` fields record criteria that cannot be verified from text alone.
- `P2-REASON-003` needs a clarified manual-review label before that element can
  be scored.
- No LLM judge, weighting, ranking, or production model selection is performed.
- Different rubric versions are not automatically comparable; rerun analysis
  when rubrics change.
