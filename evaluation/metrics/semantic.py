"""Rubric-based metrics for reasoning, grounding, and claim verification.

These are lexical checks over explicit dataset labels. They never invent
evidence: phrases are counted as evidence only when they are present in the
CV fixture text, and claim decisions are derived from an unambiguous verdict
cue rather than from keyword presence anywhere in the response.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from experiments.llm_evaluation.harness.cases import NormalizedCase

from .results import CheckResult, FAIL, MetricResult, PASS, UNSCORABLE

_SHORT_WORD_MAX = 6
_DECISION_PRIORITY = {"partially_supported": 0, "unsupported": 1, "supported": 2}
_ALLOWED_DECISIONS = frozenset({"supported", "unsupported", "partially_supported"})
_CV_CUE_PATTERN = re.compile(r"\bcv\b|cv-\d{3}|resume|curriculum vitae", re.IGNORECASE)
_ASSERTION_CUES = (
    "candidate has",
    "candidate's experience",
    "has experience",
    "skills include",
    "worked with",
    "demonstrates",
    "possesses",
    "is experienced",
    "used",
)
_JD_CUES = ("job description", "jd-", "requirement", "requires", "required")
_ABSENCE_CUES = (
    "no evidence",
    "no mention",
    "no reference",
    "no record",
    "no support",
    "not substantiated",
    "not supported",
    "unsupported",
    "unverified",
    "cannot be verified",
    "cannot verify",
    "does not mention",
    "does not claim",
    "does not have",
    "does not demonstrate",
    "does not provide",
    "does not show",
    "not provide evidence",
    "not evidenced",
    "not demonstrated",
    "false",
    "lacks",
    "without",
    "absent",
    "missing",
    "gap",
)


def _identity(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "execution_id": record["execution_id"],
        "run_id": record["run_id"],
        "model_id": record["model_id"],
        "case_id": record["case_id"],
        "category": record["category"],
        "repetition_index": record["repetition_index"],
    }


def _normalize(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).replace("*", "")
    normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")
    return " ".join(normalized.split())


def _contains(phrase: str, text: str) -> bool:
    if not phrase:
        return False
    needle = _normalize(phrase)
    haystack = _normalize(text)
    escaped = re.escape(needle)
    if len(needle) <= _SHORT_WORD_MAX and needle.replace(" ", "").isalnum():
        pattern = rf"\b{escaped}\b"
    else:
        pattern = escaped
    return re.search(pattern, haystack, re.IGNORECASE) is not None


def _any_present(alternatives: Sequence[str], text: str) -> bool:
    return any(_contains(phrase, text) for phrase in alternatives)


def _sentences(text: str) -> list[str]:
    normalized = _normalize(text)
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", normalized) if part.strip()]


def _first_sentence(text: str) -> str:
    sentences = _sentences(text)
    return sentences[0] if sentences else ""


def _fixture_text(case: NormalizedCase) -> str:
    """Return normalized CV fixture text used to verify evidence phrases."""
    payloads = [
        json.dumps(fixture.content, sort_keys=True, ensure_ascii=False)
        for fixture in case.cv_evidence
    ]
    return _normalize(" ".join(payloads))


def _has_cv_context(text: str) -> bool:
    return _CV_CUE_PATTERN.search(_normalize(text)) is not None


def _has_absence_context(text: str) -> bool:
    return any(_contains(cue, text) for cue in _ABSENCE_CUES)


def _candidate_assertion(text: str) -> bool:
    lowered = _normalize(text).lower()
    return any(_contains(cue, lowered) for cue in _ASSERTION_CUES)


def _jd_requirement_context(text: str) -> bool:
    """True when a term is described as a job requirement, not as CV evidence."""
    return any(_contains(cue, text) for cue in _JD_CUES) and not _candidate_assertion(text)


def _element_checks(
    elements: Sequence[Mapping[str, Any]], text: str, name: str
) -> tuple[CheckResult, ...]:
    checks: list[CheckResult] = []
    for index, element in enumerate(elements):
        alternatives = tuple(element.get("any_of", ()))
        passed = bool(alternatives) and _any_present(alternatives, text)
        checks.append(
            CheckResult(
                name=f"{name}_{index}",
                passed=passed,
                reference=f"evaluation.{name}[{index}].any_of",
                reason="" if passed else f"missing expected {name} element",
            )
        )
    return tuple(checks)


def _problem(checks: Sequence[CheckResult]) -> tuple[str, ...]:
    # A non-applicable check carries no verdict and must never create a FAIL.
    return tuple(
        check.reason
        for check in checks
        if check.applicable and not check.passed and check.reason
    )


def _finish(
    record: Mapping[str, Any],
    method: str,
    checks: Sequence[CheckResult],
    criteria: Sequence[str],
    evidence: Sequence[str] = (),
    notes: Any = (),
) -> MetricResult:
    identity = _identity(record)
    reasons = _problem(checks)
    if notes is None:
        normalized_notes: tuple[str, ...] = ()
    else:
        normalized_notes = (notes,) if isinstance(notes, str) else tuple(notes)
    return MetricResult(
        **identity,
        status=FAIL if reasons else PASS,
        method=method,
        checks=tuple(checks),
        failure_reasons=reasons,
        criteria_refs=tuple(criteria),
        evidence_refs=tuple(dict.fromkeys(evidence)),
        notes=normalized_notes,
    )


def evaluate_reasoning(record: Mapping[str, Any], case: NormalizedCase) -> MetricResult:
    """Evaluate explicit reasoning conclusions and required elements."""
    identity = _identity(record)
    rubric = case.evaluation or {}
    if rubric.get("method") != "reasoning":
        return MetricResult(
            **identity,
            status=UNSCORABLE,
            method="reasoning",
            failure_reasons=("no reasoning rubric",),
            criteria_refs=("evaluation",),
        )
    text = record["response"]["content"]
    checks: list[CheckResult] = []

    ordered = tuple(rubric.get("ordered_phrases", ()))
    if ordered:
        positions = [text.lower().find(phrase.lower()) for phrase in ordered]
        passed = all(position >= 0 for position in positions) and positions == sorted(positions)
        checks.append(
            CheckResult(
                "ordered_phrases",
                passed,
                reference="evaluation.ordered_phrases",
                reason="" if passed else "ordered reasoning elements missing or reordered",
            )
        )
    checks.extend(_element_checks(tuple(rubric.get("required_elements", ())), text, "required_elements"))
    if not checks:
        return MetricResult(
            **identity,
            status=UNSCORABLE,
            method="reasoning",
            failure_reasons=("reasoning rubric has no checks",),
            criteria_refs=("evaluation",),
        )
    return _finish(
        record,
        "reasoning",
        checks,
        ("evaluation.ordered_phrases", "evaluation.required_elements"),
        notes=rubric.get("notes", ()),
    )


def evaluate_grounding(record: Mapping[str, Any], case: NormalizedCase) -> MetricResult:
    """Evaluate answers, CV-grounded facts, and scoped unsupported additions."""
    identity = _identity(record)
    rubric = case.evaluation or {}
    if rubric.get("method") != "grounding":
        return MetricResult(
            **identity,
            status=UNSCORABLE,
            method="grounding",
            failure_reasons=("no grounding rubric",),
            criteria_refs=("evaluation",),
        )
    text = record["response"]["content"]
    fixture_text = _fixture_text(case)
    checks: list[CheckResult] = []
    evidence: list[str] = []

    answer = rubric.get("required_answer")
    if answer is not None:
        verdict = _first_sentence(text)
        opposite = {"yes": "no", "no": "yes"}.get(str(answer).lower())
        has_answer = _contains(str(answer), verdict)
        conflicting = bool(opposite) and _contains(str(opposite), verdict)
        passed = has_answer and not conflicting
        reason = ""
        if not passed:
            reason = (
                "conflicting answer in verdict position"
                if conflicting
                else "expected answer not present in verdict position"
            )
        checks.append(
            CheckResult(
                "required_answer",
                passed,
                reference="evaluation.required_answer",
                reason=reason,
            )
        )

    for index, fact in enumerate(rubric.get("supported_facts", ())):
        alternatives = tuple(fact.get("any_of", ()))
        passed = bool(alternatives) and _any_present(alternatives, text)
        checks.append(
            CheckResult(
                f"supported_fact_{index}",
                passed,
                reference=f"evaluation.supported_facts[{index}].any_of",
                reason="" if passed else "expected supported fact missing",
            )
        )

    evidence_items = tuple(rubric.get("evidence_phrases", ()))
    if rubric.get("supported_facts") and not evidence_items:
        return MetricResult(
            **identity,
            status=UNSCORABLE,
            method="grounding",
            failure_reasons=("supported facts require grounded evidence phrases",),
            criteria_refs=("evaluation.evidence_phrases",),
        )

    matched_items: list[tuple[Mapping[str, Any], list[str]]] = []
    for item in evidence_items:
        alternatives = tuple(item.get("any_of", ()))
        grounded = [phrase for phrase in alternatives if _contains(phrase, fixture_text)]
        if not grounded:
            continue
        matched = [phrase for phrase in grounded if _contains(phrase, text)]
        matched_items.append((item, matched))
    if evidence_items and not matched_items:
        return MetricResult(
            **identity,
            status=UNSCORABLE,
            method="grounding",
            failure_reasons=("no evidence phrase is grounded in the CV fixture",),
            criteria_refs=("evaluation.evidence_phrases",),
        )
    if evidence_items:
        passed = any(matched for _, matched in matched_items)
        checks.append(
            CheckResult(
                "grounded_evidence",
                passed,
                reference="evaluation.evidence_phrases",
                reason="" if passed else "no grounded CV evidence cited",
            )
        )
        for item, matched in matched_items:
            if matched:
                evidence.extend(item.get("fixture_ids", ()))

    exemptions = tuple(rubric.get("unsupported_fact_exemptions", ()))
    for index, fact in enumerate(rubric.get("unsupported_facts", ())):
        alternatives = tuple(fact.get("any_of", ()))
        relevant = [sentence for sentence in _sentences(text) if _any_present(alternatives, sentence)]
        asserted = [
            sentence
            for sentence in relevant
            if not (
                _any_present(exemptions, sentence)
                or _has_absence_context(sentence)
                or _jd_requirement_context(sentence)
            )
            and _candidate_assertion(sentence)
        ]
        scoped = [
            sentence
            for sentence in relevant
            if _any_present(exemptions, sentence) or _has_absence_context(sentence)
        ]
        passed = not asserted
        checks.append(
            CheckResult(
                f"unsupported_addition_{index}",
                passed,
                reference=f"evaluation.unsupported_facts[{index}].any_of",
                reason="" if passed else "unsupported job-description fact treated as evidence",
            )
        )
        if scoped:
            evidence.extend(fact.get("fixture_ids", ()))

    checks.extend(_element_checks(tuple(rubric.get("required_elements", ())), text, "required_elements"))
    if not checks:
        return MetricResult(
            **identity,
            status=UNSCORABLE,
            method="grounding",
            failure_reasons=("grounding rubric has no checks",),
            criteria_refs=("evaluation",),
        )
    return _finish(
        record,
        "grounding",
        checks,
        (
            "evaluation.supported_facts",
            "evaluation.unsupported_facts",
            "evaluation.unsupported_fact_exemptions",
            "evaluation.evidence_phrases",
        ),
        evidence=tuple(dict.fromkeys(evidence)),
        notes=rubric.get("notes", ()),
    )


def _accepted_spans(
    text: str, cues: Mapping[str, Sequence[str]]
) -> tuple[list[tuple[int, int, str]], str]:
    """Find non-overlapping decision cues with word-boundary safety."""
    normalized = _normalize(text)
    spans: list[tuple[int, int, str]] = []
    for decision, phrases in cues.items():
        if decision not in _ALLOWED_DECISIONS:
            continue
        for phrase in phrases:
            needle = _normalize(phrase)
            if not needle:
                continue
            # Word boundaries are required for every cue length: without them,
            # "verified" matches inside "unverified" and "supported" inside
            # "not supported", producing false decisions.
            pattern = rf"\b{re.escape(needle)}\b"
            for match in re.finditer(pattern, normalized, re.IGNORECASE):
                spans.append((match.start(), match.end(), decision))
    spans.sort(
        key=lambda item: (
            _DECISION_PRIORITY.get(item[2], 99),
            -(item[1] - item[0]),
            item[0],
        )
    )
    accepted: list[tuple[int, int, str]] = []
    for span in spans:
        if any(
            span[0] < end and start < span[1] for start, end, _ in accepted
        ):
            continue
        accepted.append(span)
    return accepted, normalized


def _detected_decisions(text: str, cues: Mapping[str, Sequence[str]]) -> set[str]:
    return {decision for _, _, decision in _accepted_spans(text, cues)[0]}


def _verdict(
    text: str, cues: Mapping[str, Sequence[str]]
) -> tuple[str | None, bool]:
    """Return the stated verdict and whether the verdict region conflicts."""
    spans, normalized = _accepted_spans(text, cues)
    if not spans:
        return None, False
    ordered = sorted(spans, key=lambda span: span[0])
    verdict = ordered[0][2]
    terminator = re.search(r"[.!?]", normalized)
    first_sentence_end = terminator.end() if terminator else len(normalized)
    conflict = False
    for start, _, decision in ordered[1:]:
        if start >= first_sentence_end:
            break
        if verdict == "supported" and decision in ("unsupported", "partially_supported"):
            conflict = True
        elif verdict == "unsupported" and decision == "partially_supported":
            conflict = True
        elif verdict == "partially_supported" and decision == "unsupported":
            conflict = True
    return verdict, conflict


def _usable_cues(rubric: Mapping[str, Any], expected: str) -> dict[str, tuple[str, ...]]:
    raw = rubric.get("decision_cues")
    if not isinstance(raw, Mapping):
        return {}
    usable: dict[str, tuple[str, ...]] = {}
    for decision, phrases in raw.items():
        if decision not in _ALLOWED_DECISIONS or not isinstance(phrases, list):
            continue
        values = tuple(phrase for phrase in phrases if isinstance(phrase, str) and phrase.strip())
        if values:
            usable[decision] = values
    if expected not in usable:
        return {}
    return usable


def _claim_evidence_matches(
    text: str, claim: str, alternatives: Sequence[str], fixture_text: str
) -> list[str]:
    """Return evidence phrases that are CV-grounded and not a bare restatement."""
    matches: list[str] = []
    # Evidence must be anchored to the source document; a bare restatement of
    # the claim, however accurately worded, is not evidence.
    if not _has_cv_context(text):
        return matches
    for phrase in alternatives:
        if not _contains(phrase, fixture_text) or not _contains(phrase, text):
            continue
        # A phrase copied from the claim is evidence only when the response
        # explicitly anchors it to the CV source.
        if _contains(phrase, claim) and not _has_cv_context(text):
            continue
        matches.append(phrase)
    return matches


def evaluate_claim(record: Mapping[str, Any], case: NormalizedCase) -> MetricResult:
    """Evaluate claim decisions, grounded evidence, and explanation elements."""
    identity = _identity(record)
    rubric = case.evaluation or {}
    if rubric.get("method") != "claim_verification":
        return MetricResult(
            **identity,
            status=UNSCORABLE,
            method="claim_verification",
            failure_reasons=("no claim verification rubric",),
            criteria_refs=("evaluation",),
        )
    expected = str(rubric.get("expected_decision", ""))
    if expected not in _ALLOWED_DECISIONS:
        return MetricResult(
            **identity,
            status=UNSCORABLE,
            method="claim_verification",
            failure_reasons=("unsupported expected_decision",),
            criteria_refs=("evaluation.expected_decision",),
        )
    cues = _usable_cues(rubric, expected)
    if not cues:
        return MetricResult(
            **identity,
            status=UNSCORABLE,
            method="claim_verification",
            failure_reasons=("no usable decision cues",),
            criteria_refs=("evaluation.decision_cues",),
        )

    text = record["response"]["content"]
    claim = str(rubric.get("claim", ""))
    fixture_text = _fixture_text(case)
    verdict, conflict = _verdict(text, cues)
    decision_ok = verdict == expected and not conflict
    if conflict:
        reason = f"conflicting decision cues: expected {expected}"
    elif verdict is None:
        reason = "no determinable decision cue"
    elif verdict != expected:
        reason = f"expected {expected}; detected {verdict}"
    else:
        reason = ""
    checks: list[CheckResult] = [
        CheckResult(
            "expected_decision",
            decision_ok,
            reference="evaluation.decision_cues",
            reason=reason,
        )
    ]
    evidence: list[str] = []

    checks.extend(_element_checks(tuple(rubric.get("required_explanation", ())), text, "explanation"))

    evidence_items = tuple(rubric.get("evidence_phrases", ()))
    grounded_matches: list[tuple[Mapping[str, Any], list[str]]] = []
    for item in evidence_items:
        alternatives = tuple(item.get("any_of", ()))
        matched = _claim_evidence_matches(text, claim, alternatives, fixture_text)
        if matched:
            grounded_matches.append((item, matched))
    if evidence_items and not grounded_matches:
        if any(
            _contains(phrase, text)
            for item in evidence_items
            for phrase in item.get("any_of", ())
        ) and not _has_cv_context(text):
            checks.append(
                CheckResult(
                    "evidence_reference_0",
                    False,
                    reference="evaluation.evidence_phrases",
                    reason="claim restatement is not CV-grounded evidence",
                )
            )
        else:
            return MetricResult(
                **identity,
                status=UNSCORABLE,
                method="claim_verification",
                failure_reasons=("no claim evidence phrase grounded in the CV fixture",),
                criteria_refs=("evaluation.evidence_phrases",),
            )
    elif evidence_items:
        if expected in ("supported", "partially_supported"):
            checks.append(
                CheckResult(
                    "evidence_reference_0",
                    True,
                    reference="evaluation.evidence_phrases",
                )
            )
            for item, _ in grounded_matches:
                evidence.extend(item.get("fixture_ids", ()))

    global_cv_context = _has_cv_context(text)
    for index, item in enumerate(rubric.get("missing_evidence_phrases", ())):
        alternatives = tuple(item.get("any_of", ()))
        supported = [
            sentence
            for sentence in _sentences(text)
            if _any_present(alternatives, sentence)
            and (global_cv_context or _has_cv_context(sentence))
            and _has_absence_context(sentence)
            and not (
                _jd_requirement_context(sentence)
                and not _has_cv_context(sentence)
                and not _has_absence_context(sentence)
            )
        ]
        passed = bool(supported)
        checks.append(
            CheckResult(
                f"missing_evidence_{index}",
                passed,
                reference=f"evaluation.missing_evidence_phrases[{index}].any_of",
                reason="" if passed else "missing-evidence explanation absent or not CV-scoped",
            )
        )
        if supported:
            evidence.extend(item.get("fixture_ids", ()))

    for index, term in enumerate(rubric.get("exaggerated_terms", ())):
        passed = _contains(str(term), text)
        checks.append(
            CheckResult(
                f"exaggerated_term_{index}",
                passed,
                reference=f"evaluation.exaggerated_terms[{index}]",
                reason="" if passed else "exaggerated qualifier not identified",
            )
        )

    return _finish(
        record,
        "claim_verification",
        checks,
        (
            "evaluation.expected_decision",
            "evaluation.required_explanation",
            "evaluation.evidence_phrases",
            "evaluation.missing_evidence_phrases",
            "evaluation.exaggerated_terms",
        ),
        evidence=tuple(dict.fromkeys(evidence)),
    )
