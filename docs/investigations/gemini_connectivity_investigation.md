# Gemini 3.8 Flash connectivity investigation

## Scope

This document records the investigation into programmatic connectivity failures for `gemini-3.8-flash` during Phase 2 API access work. It covers only API connectivity observations and configuration decisions. It is not a formal benchmark report, does not establish a final model choice, and does not contain credentials or raw provider error bodies.

Evidence is classified as follows:

- **Verified observation** — directly observed during an executed check or explicitly reported from the developer's manual test.
- **Hypothesis** — a possible explanation that has not been confirmed.
- **Engineering decision** — an action taken based on the available observations and project constraints.

## Original model selection and rationale

- **Verified observation:** `gemini-3.8-flash` was the original Gemini model ID configured in `TEST_MODELS` in `experiments/llm_evaluation/check_connectivity.py`.
- **Engineering decision:** a Gemini 3.x Flash model was included as Google's representative in the initial connectivity set to preserve provider coverage while the project evaluated current, free-tier-compatible LLM options. This was not a benchmark-based preference and did not imply final model selection.

## Programmatic failures

All four programmatic attempts used minimal `Reply with exactly: OK` connectivity prompts and sanitized error reporting. No credential values or raw exception messages were recorded.

| Attempt | Diagnostic path | Sanitized result |
|---:|---|---|
| 1 | Initial `check_connectivity.py` run | HTTP 503, `GoogleAPIError`, 14.454 s |
| 2 | Additional Gemini-only LangChain invocation | HTTP 504, `GoogleAPIError`, 26.98 s |
| 3 | Native `google-genai` SDK diagnostic | HTTP 503, `ServerError`, 2.751 s |
| 4 | Final controlled LangChain Gemini invocation | HTTP 504, `GoogleAPIError`, 28.681 s |

- **Verified observation:** both LangChain and the native SDK produced server-side HTTP errors, alternating between 503 and 504.
- **Verified observation:** the failures were reproducible across four attempts and two integration paths.
- **Verified observation:** the initial multi-model connectivity run exited with code `1` because of the Gemini failure while the two Groq candidates succeeded.

## LangChain and native SDK diagnostic results

- **Verified observation:** LangChain calls reported `GoogleAPIError` with HTTP 503 or 504 depending on the attempt.
- **Verified observation:** the native `google-genai` diagnostic reported `ServerError` with HTTP 503.
- **Verified observation:** the script's sanitized error reporter captured only exception type, status code, and error category; no authorization headers, key material, or raw response bodies were displayed.

## Manual AI Studio tests

- **Verified observation:** the developer manually tested `gemini-3.8-flash` in Google AI Studio.
- **Verified observation:** the successful AI Studio configuration used Medium thinking with tools and grounding disabled.
- **Verified observation:** the expected response `OK` was produced in AI Studio.

This confirms that the model was usable through the manual AI Studio path under the tested settings. It does not establish that the same model was reliably available through the programmatic API path at the same time.

## Project-specific free-tier quota observations

- **Verified observation:** the project was operating under a free-tier setup at the time of testing.
- **Verified observation:** the observed project-specific limits for `gemini-3.8-flash` were RPM 5, TPM 250000, and RPD 20.
- **Verified observation:** no visible quota exhaustion was reported in the project dashboard.

These values are **project-specific observations at the time of testing**, not permanent provider guarantees. Provider limits can vary by account, project, region, model, and time.

## Unresolved root cause

- **Verified observation:** the exact cause of the four programmatic HTTP 503/504 failures has not been established.
- **Hypothesis:** the failures may have been caused by transient provider-side availability or serving instability for this specific model.
- **Hypothesis:** API traffic and AI Studio traffic may have followed different serving paths, routing, or model configurations.
- **Hypothesis:** request characteristics from LangChain and the native SDK may have interacted differently with the model endpoint.
- **Hypothesis:** free-tier serving capacity may have differed from the displayed quota allocation.

None of these hypotheses has been confirmed.

## Engineering decision to defer Gemini 3.8 Flash

- **Engineering decision:** `gemini-3.8-flash` was temporarily deferred from the connectivity script.
- **Rationale:** four programmatic failures across two integration paths made it an unreliable candidate for the API configuration milestone, despite successful manual AI Studio tests and available free-tier quota.
- **Rationale:** deferral avoids blocking Phase 2 API configuration while the exact cause remains unresolved.
- **Engineering decision:** detailed findings were recorded here rather than expanded in `README.md`, keeping the top-level documentation concise.

Deferral is temporary and is not a claim that the model is permanently unusable.

## Gemini 3.5 Flash-Lite connectivity result

- **Verified observation:** `gemini-3.5-flash-lite` completed a connectivity invocation successfully.
- **Verified observation:** the result was `OK` in 1.515 seconds with 7 total tokens.
- **Engineering decision:** `gemini-3.5-flash-lite` replaced `gemini-3.8-flash` in `TEST_MODELS`.

This result is an initial connectivity check only. It is not a formal benchmark result and does not select the final production LLM.

## Observed sampling configuration limitation

- **Verified observation:** the installed LangChain Gemini integration warned that `gemini-3.5-flash-lite` uses fixed sampling defaults and that the `temperature` parameter would be ignored.
- **Engineering decision:** `temperature=0` was removed from Google model initialization only; Groq initialization continues to pass `temperature=0`.

This change avoids a misleading configuration and warning noise for a parameter the Gemini model does not use. It does not change timeout, retry, credential handling, response normalization, sanitized error reporting, JSON output, or exit-code behavior.

## Relevant official documentation references

- Gemini 3.5 Flash-Lite model documentation: https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite
- Gemini API pricing and free-tier information: https://ai.google.dev/gemini-api/docs/pricing
- Gemini API error documentation: https://aistudio.google.com/docs/api-errors
- Gemini API troubleshooting documentation: https://aistudio.google.com/docs/troubleshooting
- Google Cloud status dashboard: https://status.cloud.google.com/

These references were consulted for model ID validation, free-tier eligibility, and interpretation of observed API errors. They do not by themselves explain the exact cause of the `gemini-3.8-flash` failures.

## Potential future investigation steps

1. Recheck the Google Cloud status dashboard and Gemini API release notes around each new attempt.
2. Repeat a minimal native SDK request and a minimal LangChain request with timestamps, sanitized status codes, library versions, and region/project metadata only.
3. Compare AI Studio settings with programmatic request settings, especially thinking configuration, tools, grounding, and sampling parameters.
4. Verify current project quotas immediately before testing and avoid consuming enough requests to confound results with rate limiting.
5. If the failure persists, collect provider-supported diagnostic identifiers and escalate with sanitized evidence only.
6. Revisit `gemini-3.8-flash` only after reproducible programmatic access is restored.
7. Keep this investigation separate from formal benchmarks until the evaluation harness is implemented and run under consistent conditions.
