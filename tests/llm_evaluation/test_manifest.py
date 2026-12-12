"""Offline tests for deterministic dataset and run configuration fingerprints."""

from __future__ import annotations

import json
import re
import sys
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness.cases import (  # noqa: E402
    CASES_PATH,
    FIXTURES_PATH,
    EvaluationDataset,
    FixtureContent,
    NormalizedCase,
    load_dataset,
)
from experiments.llm_evaluation.harness import manifest as manifest_module  # noqa: E402
from experiments.llm_evaluation.harness import retry as retry_module  # noqa: E402
from experiments.llm_evaluation.harness.config import (  # noqa: E402
    CANDIDATE_MODELS,
    ModelConfig,
    Provider,
)
from experiments.llm_evaluation.harness.manifest import (  # noqa: E402
    fingerprint_dataset,
    fingerprint_run,
)
from experiments.llm_evaluation.harness.records import (  # noqa: E402
    HARNESS_VERSION,
    RECORD_SCHEMA_VERSION,
    EffectiveModelConfig,
    config_fingerprint,
    make_execution_id,
)
from experiments.llm_evaluation.harness.retry import (  # noqa: E402
    run_with_retries_detailed,
)


class HostileObject:
    def __repr__(self) -> str:
        raise AssertionError("repr called")

    def __str__(self) -> str:
        raise AssertionError("str called")


@dataclass(frozen=True)
class _DatasetWithUnusedFixtures(EvaluationDataset):
    """Test-only subclass: EvaluationDataset cannot hold unreferenced fixtures."""

    unused_fixtures: tuple[FixtureContent, ...] = ()


@pytest.fixture(scope="module")
def dataset() -> Any:
    return load_dataset()


def _case_at(dataset: Any, case_id: str) -> NormalizedCase:
    return next(case for case in dataset.cases if case.case_id == case_id)


def _fixture_at(dataset: Any, fixture_id: str) -> FixtureContent:
    for case in dataset.cases:
        for fixture in case.cv_evidence + case.jd_context:
            if fixture.fixture_id == fixture_id:
                return fixture
    raise AssertionError("fixture not found")


def _with_case(dataset: Any, case_id: str, **changes: Any) -> Any:
    cases = tuple(
        replace(case, **changes) if case.case_id == case_id else case
        for case in dataset.cases
    )
    return replace(dataset, cases=cases)


_CONTENT_FIELDS = frozenset({"summary", "skills", "experience", "title", "requirements"})


def _with_fixture(dataset: Any, fixture_id: str, **changes: Any) -> Any:
    def update(fixture: FixtureContent) -> FixtureContent:
        if fixture.fixture_id != fixture_id:
            return fixture
        content_changes = {
            name: value for name, value in changes.items() if name in _CONTENT_FIELDS
        }
        field_changes = {
            name: value
            for name, value in changes.items()
            if name not in _CONTENT_FIELDS
        }
        if "content" in field_changes:
            return replace(fixture, **field_changes)
        content = dict(fixture.content)
        content.update(content_changes)
        return replace(fixture, content=content, **field_changes)

    cases = tuple(
        replace(
            case,
            cv_evidence=tuple(update(f) for f in case.cv_evidence),
            jd_context=tuple(update(f) for f in case.jd_context),
        )
        for case in dataset.cases
    )
    return replace(dataset, cases=cases)


def _with_unused(dataset: Any, fixtures: tuple[FixtureContent, ...]) -> Any:
    return _DatasetWithUnusedFixtures(
        dataset_id=dataset.dataset_id,
        version=dataset.version,
        description=dataset.description,
        repetitions_per_case=dataset.repetitions_per_case,
        cases=dataset.cases,
        unused_fixtures=fixtures,
    )


def test_fingerprint_is_deterministic_across_calls(dataset: Any) -> None:
    assert fingerprint_dataset(dataset) == fingerprint_dataset(dataset)


def test_independent_dataset_loads_produce_identical_fingerprints() -> None:
    assert fingerprint_dataset(load_dataset()) == fingerprint_dataset(load_dataset())


def test_fingerprint_format(dataset: Any) -> None:
    value = fingerprint_dataset(dataset)

    assert re.fullmatch(r"ds-[0-9a-f]{64}", value)


def test_mapping_insertion_order_does_not_affect_fingerprint(dataset: Any) -> None:
    structured = _case_at(dataset, "P2-STRUCTURED-001")
    schema = structured.response_schema
    reversed_schema = {
        "properties": {
            name: schema["properties"][name]
            for name in reversed(list(schema["properties"]))
        },
        "required": schema["required"],
        "type": schema["type"],
        "additionalProperties": schema["additionalProperties"],
    }

    tool_case = _case_at(dataset, "P2-TOOL-001")
    definition = tool_case.tool_definitions[0]
    parameters = definition["parameters"]
    reversed_parameters = {name: parameters[name] for name in reversed(list(parameters))}

    first = _with_case(
        dataset,
        "P2-STRUCTURED-001",
        response_schema=schema,
    )
    second = _with_case(
        first,
        "P2-TOOL-001",
        tool_definitions=({**definition, "parameters": parameters},),
    )
    reordered = _with_case(
        _with_case(
            dataset,
            "P2-STRUCTURED-001",
            response_schema=reversed_schema,
        ),
        "P2-TOOL-001",
        tool_definitions=({**definition, "parameters": reversed_parameters},),
    )

    assert fingerprint_dataset(second) == fingerprint_dataset(reordered)


@pytest.mark.parametrize(
    ("case_id", "field", "value"),
    [
        ("P2-REASON-001", "prompt", "A changed prompt."),
        ("P2-REASON-001", "expected_behavior", "A changed expectation."),
        ("P2-REASON-001", "category", "Instruction following"),
        ("P2-TOOL-001", "tool_definitions", ()),
        ("P2-TOOL-001", "expected_tool_calls", ()),
        ("P2-STRUCTURED-001", "response_schema", {"type": "object"}),
        (
            "P2-STRUCTURED-009",
            "semantic_constraints",
            {"array_order": "descending_lexicographic"},
        ),
    ],
)
def test_meaningful_case_changes_alter_fingerprint(
    dataset: Any, case_id: str, field: str, value: Any
) -> None:
    baseline = fingerprint_dataset(dataset)

    assert fingerprint_dataset(_with_case(dataset, case_id, **{field: value})) != baseline


@pytest.mark.parametrize(
    ("fixture_id", "field", "value"),
    [
        ("cv-001", "summary", "A changed summary."),
        ("cv-001", "skills", ["Python"]),
        ("cv-001", "experience", ()),
        ("jd-001", "title", "A changed title."),
        ("jd-001", "requirements", ["Python"]),
    ],
)
def test_meaningful_fixture_changes_alter_fingerprint(
    dataset: Any, fixture_id: str, field: str, value: Any
) -> None:
    baseline = fingerprint_dataset(dataset)

    assert (
        fingerprint_dataset(_with_fixture(dataset, fixture_id, **{field: value}))
        != baseline
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dataset_id", "phase2-llm-cases-v2"),
        ("version", 2),
        ("repetitions_per_case", 5),
    ],
)
def test_identity_fields_alter_fingerprint(
    dataset: Any, field: str, value: Any
) -> None:
    baseline = fingerprint_dataset(dataset)

    assert fingerprint_dataset(replace(dataset, **{field: value})) != baseline


def test_description_change_does_not_alter_fingerprint(dataset: Any) -> None:
    assert fingerprint_dataset(replace(dataset, description="A different description.")) == (
        fingerprint_dataset(dataset)
    )


def test_case_reordering_does_not_alter_fingerprint(dataset: Any) -> None:
    reordered = replace(dataset, cases=tuple(reversed(dataset.cases)))

    assert fingerprint_dataset(reordered) == fingerprint_dataset(dataset)


def test_fixture_reference_order_alters_fingerprint(dataset: Any) -> None:
    case = _case_at(dataset, "P2-GROUND-001")
    changed = _with_case(
        dataset, case.case_id, fixture_ids=tuple(reversed(case.fixture_ids))
    )

    assert fingerprint_dataset(changed) != fingerprint_dataset(dataset)


def test_expected_tool_call_order_alters_fingerprint(dataset: Any) -> None:
    case = _case_at(dataset, "P2-TOOL-005")
    changed = _with_case(
        dataset,
        case.case_id,
        expected_tool_calls=tuple(reversed(case.expected_tool_calls)),
    )

    assert fingerprint_dataset(changed) != fingerprint_dataset(dataset)


def test_tool_definition_order_alters_fingerprint(dataset: Any) -> None:
    case = _case_at(dataset, "P2-TOOL-005")
    changed = _with_case(
        dataset,
        case.case_id,
        tool_definitions=tuple(reversed(case.tool_definitions)),
    )

    assert fingerprint_dataset(changed) != fingerprint_dataset(dataset)


def test_fingerprint_does_not_mutate_dataset(dataset: Any) -> None:
    original = deepcopy(dataset)

    fingerprint_dataset(dataset)

    assert dataset == original


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_values_are_rejected_safely(dataset: Any, bad: float) -> None:
    content = {"summary": "S", "skills": [], "experience": [], "bad": bad}
    changed = _with_fixture(dataset, "cv-001", content=content)

    with pytest.raises(ValueError, match="non-finite number") as exc_info:
        fingerprint_dataset(changed)

    assert str(bad) not in str(exc_info.value)


def test_non_string_mapping_key_is_rejected_safely(dataset: Any) -> None:
    changed = _with_case(dataset, "P2-STRUCTURED-001", response_schema={1: "bad"})

    with pytest.raises(ValueError, match="non-string mapping key") as exc_info:
        fingerprint_dataset(changed)

    assert "bad" not in str(exc_info.value)


def test_unsupported_object_is_rejected_without_repr(dataset: Any) -> None:
    changed = _with_case(
        dataset, "P2-STRUCTURED-001", response_schema={"x": HostileObject()}
    )

    with pytest.raises(ValueError, match="unsupported object type"):
        fingerprint_dataset(changed)


@pytest.mark.parametrize("bad_input", [None, "not-a-dataset", {}, 123, []])
def test_wrong_input_type_is_rejected(bad_input: Any) -> None:
    with pytest.raises(ValueError, match="dataset must be an EvaluationDataset"):
        fingerprint_dataset(bad_input)


def test_reordered_source_json_produces_identical_fingerprint(
    dataset: Any, tmp_path: Path
) -> None:
    def reverse_keys(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: reverse_keys(item) for key, item in reversed(list(value.items()))}
        if isinstance(value, list):
            return [reverse_keys(item) for item in value]
        return value

    cases_path = tmp_path / "cases.json"
    fixtures_path = tmp_path / "fixtures.json"
    cases_path.write_text(
        json.dumps(reverse_keys(json.loads(CASES_PATH.read_text(encoding="utf-8")))),
        encoding="utf-8",
    )
    fixtures_path.write_text(
        json.dumps(
            reverse_keys(json.loads(FIXTURES_PATH.read_text(encoding="utf-8")))
        ),
        encoding="utf-8",
    )

    reloaded = load_dataset(cases_path=cases_path, fixtures_path=fixtures_path)

    assert fingerprint_dataset(reloaded) == fingerprint_dataset(dataset)


def test_duplicate_case_ids_are_rejected(dataset: Any) -> None:
    case = dataset.cases[0]
    changed = replace(
        dataset,
        cases=(case, replace(case, prompt="Different prompt.")) + dataset.cases[2:],
    )

    with pytest.raises(ValueError, match="duplicate case id") as exc_info:
        fingerprint_dataset(changed)

    assert "Different prompt." not in str(exc_info.value)


def test_identical_duplicate_case_ids_are_rejected(dataset: Any) -> None:
    case = dataset.cases[0]
    changed = replace(dataset, cases=(case, case) + dataset.cases[2:])

    with pytest.raises(ValueError, match="duplicate case id"):
        fingerprint_dataset(changed)


def test_missing_embedded_fixture_is_rejected(dataset: Any) -> None:
    changed = _with_case(dataset, "P2-TOOL-001", cv_evidence=())

    with pytest.raises(ValueError, match="fixture references do not match"):
        fingerprint_dataset(changed)


def test_unreferenced_embedded_fixture_is_rejected(dataset: Any) -> None:
    changed = _with_case(
        dataset, "P2-REASON-001", cv_evidence=(_fixture_at(dataset, "cv-001"),)
    )

    with pytest.raises(ValueError, match="fixture references do not match"):
        fingerprint_dataset(changed)


def test_duplicate_fixture_reference_is_rejected(dataset: Any) -> None:
    changed = _with_case(dataset, "P2-GROUND-001", fixture_ids=("cv-001", "cv-001"))

    with pytest.raises(ValueError, match="duplicate fixture reference"):
        fingerprint_dataset(changed)


def test_duplicate_fixture_identity_is_rejected(dataset: Any) -> None:
    fixture = _fixture_at(dataset, "cv-001")
    changed = _with_case(dataset, "P2-TOOL-001", cv_evidence=(fixture, fixture))

    with pytest.raises(ValueError, match="duplicate fixture identity"):
        fingerprint_dataset(changed)


def test_fixture_type_mismatch_is_rejected(dataset: Any) -> None:
    changed = _with_case(
        dataset,
        "P2-TOOL-001",
        cv_evidence=(),
        jd_context=(_fixture_at(dataset, "cv-001"),),
    )

    with pytest.raises(ValueError, match="fixture type does not match context"):
        fingerprint_dataset(changed)


def _with_case_fixture(dataset: Any, case_id: str, fixture_id: str, **changes: Any) -> Any:
    case = _case_at(dataset, case_id)

    def update(fixture: FixtureContent) -> FixtureContent:
        if fixture.fixture_id != fixture_id:
            return fixture
        content = dict(fixture.content)
        content.update(changes)
        return replace(fixture, content=content)

    return _with_case(
        dataset,
        case_id,
        cv_evidence=tuple(update(f) for f in case.cv_evidence),
        jd_context=tuple(update(f) for f in case.jd_context),
    )


def test_conflicting_fixture_content_across_cases_is_rejected(dataset: Any) -> None:
    changed = _with_case_fixture(dataset, "P2-TOOL-001", "cv-001", summary="Different")

    with pytest.raises(ValueError, match="conflicting fixture content"):
        fingerprint_dataset(changed)


def test_legitimate_fixture_reuse_is_supported(dataset: Any) -> None:
    first = _case_at(dataset, "P2-TOOL-001")
    second = _case_at(dataset, "P2-GROUND-002")
    assert first.fixture_ids == ("cv-001",)
    assert second.fixture_ids == ("cv-001",)

    copied = replace(second, cv_evidence=(deepcopy(second.cv_evidence[0]),))
    reused = replace(
        dataset,
        cases=tuple(copied if case.case_id == second.case_id else case for case in dataset.cases),
    )

    assert fingerprint_dataset(reused) == fingerprint_dataset(dataset)


@pytest.mark.parametrize("field", ["version", "repetitions_per_case"])
@pytest.mark.parametrize("bad", [0, -1, True, False, 1.5, "3", None])
def test_non_positive_integers_are_rejected(
    dataset: Any, field: str, bad: Any
) -> None:
    with pytest.raises(ValueError) as exc_info:
        fingerprint_dataset(replace(dataset, **{field: bad}))

    message = str(exc_info.value)
    if isinstance(bad, bool) or not isinstance(bad, int):
        assert "must be an integer" in message
    else:
        assert "must be a positive integer" in message


@pytest.mark.parametrize(
    ("field", "value"), [("version", 2), ("repetitions_per_case", 5)]
)
def test_valid_positive_integers_are_accepted(
    dataset: Any, field: str, value: int
) -> None:
    assert re.fullmatch(
        r"ds-[0-9a-f]{64}", fingerprint_dataset(replace(dataset, **{field: value}))
    )


def test_fixture_reference_change_alter_fingerprint(dataset: Any) -> None:
    case = _case_at(dataset, "P2-GROUND-001")
    changed = _with_case(
        dataset,
        case.case_id,
        fixture_ids=("cv-002", "jd-005"),
        cv_evidence=(_fixture_at(dataset, "cv-002"),),
    )

    assert fingerprint_dataset(changed) != fingerprint_dataset(dataset)


def test_nested_schema_array_order_alters_fingerprint(dataset: Any) -> None:
    case = _case_at(dataset, "P2-STRUCTURED-005")
    schema = dict(case.response_schema)
    score = dict(schema["properties"]["score"])
    score["enum"] = list(reversed(score["enum"]))
    schema["properties"] = {**schema["properties"], "score": score}

    assert fingerprint_dataset(
        _with_case(dataset, case.case_id, response_schema=schema)
    ) != fingerprint_dataset(dataset)


def test_schema_required_order_alters_fingerprint(dataset: Any) -> None:
    case = _case_at(dataset, "P2-STRUCTURED-001")
    schema = dict(case.response_schema)
    schema["required"] = list(reversed(schema["required"]))

    assert fingerprint_dataset(
        _with_case(dataset, case.case_id, response_schema=schema)
    ) != fingerprint_dataset(dataset)


def test_incorrect_cv_evidence_projection_order_is_rejected(dataset: Any) -> None:
    case = _case_at(dataset, "P2-GROUND-001")
    first = _fixture_at(dataset, "cv-001")
    second = _fixture_at(dataset, "cv-002")
    base = _with_case(
        dataset,
        case.case_id,
        fixture_ids=("cv-001", "cv-002"),
        cv_evidence=(first, second),
        jd_context=(),
    )
    invalid = _with_case(base, case.case_id, cv_evidence=(second, first))

    with pytest.raises(ValueError, match="cv evidence projection order"):
        fingerprint_dataset(invalid)


def test_incorrect_jd_context_projection_order_is_rejected(dataset: Any) -> None:
    case = _case_at(dataset, "P2-GROUND-001")
    first = _fixture_at(dataset, "jd-001")
    second = _fixture_at(dataset, "jd-002")
    base = _with_case(
        dataset,
        case.case_id,
        fixture_ids=("jd-001", "jd-002"),
        cv_evidence=(),
        jd_context=(first, second),
    )
    invalid = _with_case(base, case.case_id, jd_context=(second, first))

    with pytest.raises(ValueError, match="jd context projection order"):
        fingerprint_dataset(invalid)


def test_valid_cv_projection_order_change_alters_fingerprint(dataset: Any) -> None:
    case = _case_at(dataset, "P2-GROUND-001")
    first = _fixture_at(dataset, "cv-001")
    second = _fixture_at(dataset, "cv-002")
    base = _with_case(
        dataset,
        case.case_id,
        fixture_ids=("cv-001", "cv-002"),
        cv_evidence=(first, second),
        jd_context=(),
    )
    changed = _with_case(
        dataset,
        case.case_id,
        fixture_ids=("cv-002", "cv-001"),
        cv_evidence=(second, first),
        jd_context=(),
    )

    assert fingerprint_dataset(changed) != fingerprint_dataset(base)


def test_valid_jd_projection_order_change_alters_fingerprint(dataset: Any) -> None:
    case = _case_at(dataset, "P2-GROUND-001")
    first = _fixture_at(dataset, "jd-001")
    second = _fixture_at(dataset, "jd-002")
    base = _with_case(
        dataset,
        case.case_id,
        fixture_ids=("jd-001", "jd-002"),
        cv_evidence=(),
        jd_context=(first, second),
    )
    changed = _with_case(
        dataset,
        case.case_id,
        fixture_ids=("jd-002", "jd-001"),
        cv_evidence=(),
        jd_context=(second, first),
    )

    assert fingerprint_dataset(changed) != fingerprint_dataset(base)


def test_interleaved_fixture_references_are_accepted(dataset: Any) -> None:
    case = _case_at(dataset, "P2-GROUND-001")
    interleaved = _with_case(
        dataset,
        case.case_id,
        fixture_ids=("cv-001", "jd-001", "cv-002", "jd-002"),
        cv_evidence=(_fixture_at(dataset, "cv-001"), _fixture_at(dataset, "cv-002")),
        jd_context=(_fixture_at(dataset, "jd-001"), _fixture_at(dataset, "jd-002")),
    )

    assert re.fullmatch(r"ds-[0-9a-f]{64}", fingerprint_dataset(interleaved))


def test_correctly_ordered_projections_are_accepted(dataset: Any) -> None:
    case = _case_at(dataset, "P2-GROUND-001")
    ordered = _with_case(
        dataset,
        case.case_id,
        fixture_ids=("jd-001", "cv-001", "jd-002"),
        cv_evidence=(_fixture_at(dataset, "cv-001"),),
        jd_context=(_fixture_at(dataset, "jd-001"), _fixture_at(dataset, "jd-002")),
    )

    assert re.fullmatch(r"ds-[0-9a-f]{64}", fingerprint_dataset(ordered))


def test_fixture_reuse_across_cases_with_interleaving_is_accepted(dataset: Any) -> None:
    cv_001 = _fixture_at(dataset, "cv-001")
    cv_002 = _fixture_at(dataset, "cv-002")
    jd_001 = _fixture_at(dataset, "jd-001")
    jd_002 = _fixture_at(dataset, "jd-002")
    jd_003 = _fixture_at(dataset, "jd-003")

    # Both cases reuse cv-001 with identical content. Each interleaves cv and
    # job-description references, and each projection follows fixture_ids order.
    modified = _with_case(
        _with_case(
            dataset,
            "P2-GROUND-001",
            fixture_ids=("cv-001", "jd-001", "cv-002"),
            cv_evidence=(cv_001, cv_002),
            jd_context=(jd_001,),
        ),
        "P2-GROUND-002",
        fixture_ids=("jd-002", "cv-001", "jd-003"),
        cv_evidence=(cv_001,),
        jd_context=(jd_002, jd_003),
    )

    first = _case_at(modified, "P2-GROUND-001")
    second = _case_at(modified, "P2-GROUND-002")
    assert first.fixture_ids == ("cv-001", "jd-001", "cv-002")
    assert second.fixture_ids == ("jd-002", "cv-001", "jd-003")
    assert [fixture.fixture_id for fixture in first.cv_evidence] == [
        "cv-001",
        "cv-002",
    ]
    assert [fixture.fixture_id for fixture in first.jd_context] == ["jd-001"]
    assert [fixture.fixture_id for fixture in second.cv_evidence] == ["cv-001"]
    assert [fixture.fixture_id for fixture in second.jd_context] == [
        "jd-002",
        "jd-003",
    ]
    shared_first = next(f for f in first.cv_evidence if f.fixture_id == "cv-001")
    shared_second = next(f for f in second.cv_evidence if f.fixture_id == "cv-001")
    assert shared_first.content == shared_second.content

    assert re.fullmatch(r"ds-[0-9a-f]{64}", fingerprint_dataset(modified))


def test_unreachable_fixtures_cannot_affect_fingerprint(dataset: Any) -> None:
    # EvaluationDataset has no field for unreferenced fixtures, so this API
    # cannot observe their content. A test-only subclass documents the limit.
    first = _with_unused(
        dataset, (FixtureContent("cv-999", "cv", {"summary": "First"}),)
    )
    second = _with_unused(
        dataset, (FixtureContent("cv-999", "cv", {"summary": "Second"}),)
    )

    assert fingerprint_dataset(first) == fingerprint_dataset(second)


def test_run_fingerprint_is_deterministic(dataset: Any) -> None:
    assert fingerprint_run(dataset, CANDIDATE_MODELS) == fingerprint_run(
        dataset, CANDIDATE_MODELS
    )


def test_run_fingerprint_format(dataset: Any) -> None:
    assert re.fullmatch(r"run-[0-9a-f]{64}", fingerprint_run(dataset, CANDIDATE_MODELS))


def test_run_fingerprint_is_model_order_independent(dataset: Any) -> None:
    assert fingerprint_run(dataset, CANDIDATE_MODELS) == fingerprint_run(
        dataset, tuple(reversed(CANDIDATE_MODELS))
    )


def test_duplicate_model_configuration_is_rejected(dataset: Any) -> None:
    config = CANDIDATE_MODELS[0]

    with pytest.raises(ValueError, match="duplicate model configuration"):
        fingerprint_run(dataset, (config, config))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", Provider.GROQ),
        ("model_id", "other-model"),
        ("timeout_seconds", 60.0),
        ("temperature", 0.5),
        ("api_key_env", "OTHER_API_KEY"),
    ],
)
def test_model_configuration_fields_change_run_fingerprint(
    dataset: Any, field: str, value: Any
) -> None:
    baseline = fingerprint_run(dataset, (CANDIDATE_MODELS[0],))
    changed = replace(CANDIDATE_MODELS[0], **{field: value})

    assert fingerprint_run(dataset, (changed,)) != baseline


def test_dataset_fingerprint_changes_run_fingerprint(dataset: Any) -> None:
    baseline = fingerprint_run(dataset, CANDIDATE_MODELS)
    changed_case = _with_case(dataset, "P2-REASON-001", prompt="A changed prompt.")
    changed_repetitions = replace(dataset, repetitions_per_case=5)

    assert fingerprint_run(changed_case, CANDIDATE_MODELS) != baseline
    assert fingerprint_run(changed_repetitions, CANDIDATE_MODELS) != baseline


def test_rate_limit_max_retries_changes_run_fingerprint(
    dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprint_run(dataset, CANDIDATE_MODELS)

    monkeypatch.setattr(retry_module, "RATE_LIMIT_MAX_RETRIES", 3)

    assert fingerprint_run(dataset, CANDIDATE_MODELS) != baseline


def test_transient_delays_change_run_fingerprint(
    dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprint_run(dataset, CANDIDATE_MODELS)

    monkeypatch.setattr(retry_module, "TRANSIENT_DELAYS_SECONDS", (1.0, 2.0))

    assert fingerprint_run(dataset, CANDIDATE_MODELS) != baseline


def test_rate_limit_default_delay_changes_run_fingerprint(
    dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprint_run(dataset, CANDIDATE_MODELS)

    monkeypatch.setattr(retry_module, "RATE_LIMIT_DEFAULT_DELAY_SECONDS", 9.0)

    assert fingerprint_run(dataset, CANDIDATE_MODELS) != baseline


def test_bound_max_retries_default_changes_run_fingerprint(
    dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprint_run(dataset, CANDIDATE_MODELS)

    monkeypatch.setitem(run_with_retries_detailed.__kwdefaults__, "max_retries", 9)

    assert fingerprint_run(dataset, CANDIDATE_MODELS) != baseline


def test_retry_module_constant_does_not_override_bound_default(
    dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprint_run(dataset, CANDIDATE_MODELS)

    # invoke_model() relies on the bound default, not the module constant.
    monkeypatch.setattr(retry_module, "MAX_RETRIES", 9)

    assert fingerprint_run(dataset, CANDIDATE_MODELS) == baseline


@pytest.mark.parametrize(
    ("name", "value", "match"),
    [
        ("TRANSIENT_DELAYS_SECONDS", (), "transient delays must not be empty"),
        ("TRANSIENT_DELAYS_SECONDS", (0.5, -1.0), "finite non-negative number"),
        (
            "TRANSIENT_DELAYS_SECONDS",
            (0.5, float("nan")),
            "finite non-negative number",
        ),
        ("RATE_LIMIT_DEFAULT_DELAY_SECONDS", -1.0, "finite non-negative number"),
        (
            "RATE_LIMIT_DEFAULT_DELAY_SECONDS",
            float("inf"),
            "finite non-negative number",
        ),
    ],
)
def test_invalid_retry_configuration_is_rejected(
    dataset: Any,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: Any,
    match: str,
) -> None:
    monkeypatch.setattr(retry_module, name, value)

    with pytest.raises(ValueError) as exc_info:
        fingerprint_run(dataset, CANDIDATE_MODELS)

    message = str(exc_info.value)
    assert message.startswith("run fingerprint:")
    assert match in message


@pytest.mark.parametrize(
    ("name", "value"),
    [("HARNESS_VERSION", "phase2-llm-v2"), ("RECORD_SCHEMA_VERSION", 2)],
)
def test_versions_change_run_fingerprint(
    dataset: Any, monkeypatch: pytest.MonkeyPatch, name: str, value: Any
) -> None:
    baseline = fingerprint_run(dataset, CANDIDATE_MODELS)

    monkeypatch.setattr(manifest_module, name, value)

    assert fingerprint_run(dataset, CANDIDATE_MODELS) != baseline


def test_dataset_description_is_excluded_from_run_fingerprint(dataset: Any) -> None:
    changed = replace(dataset, description="A different description.")

    assert fingerprint_run(changed, CANDIDATE_MODELS) == fingerprint_run(
        dataset, CANDIDATE_MODELS
    )


@pytest.mark.parametrize("bad_dataset", [None, {}, "not-a-dataset"])
def test_run_fingerprint_rejects_invalid_dataset(bad_dataset: Any) -> None:
    with pytest.raises(ValueError, match="dataset must be an EvaluationDataset"):
        fingerprint_run(bad_dataset, CANDIDATE_MODELS)


@pytest.mark.parametrize(
    "bad_models",
    [None, [], (), "not-a-sequence", [CANDIDATE_MODELS[0], "not-a-model"], [123]],
)
def test_run_fingerprint_rejects_invalid_models(
    dataset: Any, bad_models: Any
) -> None:
    with pytest.raises(ValueError) as exc_info:
        fingerprint_run(dataset, bad_models)

    assert str(exc_info.value).startswith("run fingerprint:")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("api_key_env", "   "),
        ("timeout_seconds", 0.0),
        ("timeout_seconds", float("nan")),
        ("timeout_seconds", float("inf")),
        ("temperature", float("nan")),
        ("temperature", float("inf")),
    ],
)
def test_run_fingerprint_rejects_invalid_model_values(
    dataset: Any, field: str, value: Any
) -> None:
    bad_model = replace(CANDIDATE_MODELS[0], **{field: value})

    with pytest.raises(ValueError) as exc_info:
        fingerprint_run(dataset, (bad_model,))

    assert str(value) not in str(exc_info.value)


def test_run_fingerprint_does_not_mutate_inputs(dataset: Any) -> None:
    models = list(CANDIDATE_MODELS)
    original_dataset = deepcopy(dataset)
    original_models = deepcopy(models)

    fingerprint_run(dataset, models)

    assert dataset == original_dataset
    assert models == original_models


def test_run_fingerprint_reuses_existing_config_fingerprint(
    dataset: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fingerprint_run(dataset, (CANDIDATE_MODELS[0],))

    monkeypatch.setattr(manifest_module, "config_fingerprint", lambda *args: "cfg-stub")

    assert fingerprint_run(dataset, (CANDIDATE_MODELS[0],)) != baseline


def test_existing_make_execution_id_is_unchanged(dataset: Any) -> None:
    config = CANDIDATE_MODELS[0]
    effective = EffectiveModelConfig(
        api_key_env=config.api_key_env,
        timeout_seconds=config.timeout_seconds,
        temperature=config.temperature,
    )
    fingerprint = config_fingerprint(config.provider, config.model_id, effective)
    args = ("run-x", config.provider, config.model_id, fingerprint, "P2-REASON-001", 1)
    before = make_execution_id(*args)

    fingerprint_run(dataset, CANDIDATE_MODELS)

    assert make_execution_id(*args) == before
    assert before.startswith("exec-")
    assert HARNESS_VERSION == "phase2-llm-v1"
    assert RECORD_SCHEMA_VERSION == 1
