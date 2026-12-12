"""Offline smoke matrix across the real dataset and provider adapters."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness.adapters import google as google_adapter  # noqa: E402
from experiments.llm_evaluation.harness.adapters import groq as groq_adapter  # noqa: E402
from experiments.llm_evaluation.harness import invocation as invocation_module  # noqa: E402
from experiments.llm_evaluation.harness import structured as structured_module  # noqa: E402
from experiments.llm_evaluation.harness.cases import load_dataset, prepare_messages  # noqa: E402
from experiments.llm_evaluation.harness.config import (  # noqa: E402
    CANDIDATE_MODELS,
    Provider,
    load_credentials,
)
from experiments.llm_evaluation.harness.errors import (  # noqa: E402
    ErrorCategory,
    ModelInvocationError,
)
from experiments.llm_evaluation.harness.factory import create_adapter  # noqa: E402
from experiments.llm_evaluation.harness.invocation import to_langchain_tools  # noqa: E402
from experiments.llm_evaluation.harness.response import (  # noqa: E402
    AdapterResponse,
    ToolCallRecord,
)
from experiments.llm_evaluation.harness.structured import (  # noqa: E402
    STABLE_REASON_CODES,
    StructuredResult,
    StructuredStatus,
    build_structured_messages,
    invoke_structured,
)

FAKE_CONTENT = "integration ok"
EXPECTED_KEYS = {
    "GOOGLE_API_KEY": "synthetic-google-key",
    "GROQ_API_KEY": "synthetic-groq-key",
}
EXPECTED_USAGE = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
EXPECTED_METADATA = {"finish_reason": "stop"}
STRUCTURED_VALUES: dict[str, Any] = {
    "P2-STRUCTURED-001": {"summary": "done", "status": "ok"},
    "P2-STRUCTURED-002": [
        {"id": "a", "text": "first"},
        {"id": "b", "text": "second"},
        {"id": "c", "text": "third"},
    ],
    "P2-STRUCTURED-003": {"supported": True, "reasons": ["one"]},
    "P2-STRUCTURED-004": {
        "title": "Data Analyst",
        "requirements": ["SQL", "pandas", "dashboards"],
    },
    "P2-STRUCTURED-005": {"score": 5, "note": "complete"},
    "P2-STRUCTURED-006": {
        "evidence": {"source_id": "cv-001", "quote": "Python"}
    },
    "P2-STRUCTURED-007": {"candidate_id": "cv-001", "review_status": "ok"},
    "P2-STRUCTURED-008": {"decision": "yes", "next_step": "export"},
    "P2-STRUCTURED-009": ["alpha", "beta", "gamma"],
    "P2-STRUCTURED-010": {"passed": False, "details": "manual review"},
}


class HttpFailure(Exception):
    """Provider-style error carrying classification metadata and secret text."""

    def __init__(
        self,
        status_code: int,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__("raw api_key=SECRET_FAILURE")
        self.status_code = status_code
        self.headers = headers or {}


@pytest.fixture
def collected_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Capture retry delays without waiting in real time."""
    sleeps: list[float] = []
    monkeypatch.setattr(invocation_module.time, "sleep", sleeps.append)
    return sleeps


def _success_message(content: str = FAKE_CONTENT) -> AIMessage:
    return AIMessage(
        content=content,
        usage_metadata=EXPECTED_USAGE,
        response_metadata=EXPECTED_METADATA,
    )


class FakeBoundClient:
    """Runnable returned by ``bind_tools`` that delegates to its parent."""

    def __init__(self, parent: FakeProviderClient) -> None:
        self.parent = parent

    def invoke(self, messages: Any) -> AIMessage:
        return self.parent.invoke(messages)


class FakeProviderClient:
    """Deterministic provider client that records binding and invocation."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.bind_calls: list[Any] = []
        self.invoke_calls: list[Any] = []
        self.events: list[tuple[str, Any]] = []
        self.responder: Any = None

    def bind_tools(self, tools: Any) -> FakeBoundClient:
        self.bind_calls.append(tools)
        self.events.append(("bind", tools))
        return FakeBoundClient(self)

    def invoke(self, messages: Any) -> AIMessage:
        self.invoke_calls.append(messages)
        self.events.append(("invoke", messages))
        if self.responder is not None:
            return self.responder(len(self.invoke_calls))
        return AIMessage(
            content=FAKE_CONTENT,
            usage_metadata=EXPECTED_USAGE,
            response_metadata=EXPECTED_METADATA,
        )


@pytest.fixture(scope="module")
def dataset() -> Any:
    """Load the committed dataset once for read-only integration tests."""
    return load_dataset()


@pytest.fixture
def synthetic_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Load synthetic credentials through the production credential loader."""
    for name in EXPECTED_KEYS:
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "".join(f"{name}={value}\n" for name, value in EXPECTED_KEYS.items()),
        encoding="utf-8",
    )
    return load_credentials(env_file)


@pytest.fixture
def provider_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, list[FakeProviderClient]]:
    """Replace provider constructors with deterministic fake clients."""
    created: dict[str, list[FakeProviderClient]] = {"google": [], "groq": []}

    def google_factory(**kwargs: Any) -> FakeProviderClient:
        client = FakeProviderClient(**kwargs)
        created["google"].append(client)
        return client

    def groq_factory(**kwargs: Any) -> FakeProviderClient:
        client = FakeProviderClient(**kwargs)
        created["groq"].append(client)
        return client

    monkeypatch.setattr(google_adapter, "ChatGoogleGenerativeAI", google_factory)
    monkeypatch.setattr(groq_adapter, "ChatGroq", groq_factory)
    return created


def test_matrix_dimensions(dataset: Any) -> None:
    """The smoke matrix covers 60 cases for each of three candidates."""
    assert len(dataset.cases) == 60
    assert len(CANDIDATE_MODELS) == 3


@pytest.mark.parametrize(
    "config",
    CANDIDATE_MODELS,
    ids=[config.model_id for config in CANDIDATE_MODELS],
)
def test_matrix_smoke_for_candidate(
    config: Any,
    dataset: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
) -> None:
    """All dataset cases invoke one factory-created adapter with mocked clients."""
    assert synthetic_credentials == EXPECTED_KEYS
    expected_key = synthetic_credentials[config.api_key_env]
    if config.provider is Provider.GOOGLE:
        assert expected_key == EXPECTED_KEYS["GOOGLE_API_KEY"]
        clients = provider_clients["google"]
    else:
        assert expected_key == EXPECTED_KEYS["GROQ_API_KEY"]
        clients = provider_clients["groq"]

    adapter = create_adapter(config, expected_key)
    assert len(clients) == 1
    fake_client = clients[0]
    assert fake_client.kwargs["api_key"] == expected_key
    assert fake_client.kwargs["model"] == config.model_id

    for index, case in enumerate(dataset.cases):
        messages = prepare_messages(case)
        response = adapter.invoke(messages)

        assert isinstance(response, AdapterResponse)
        assert response.content == FAKE_CONTENT
        assert response.provider is config.provider
        assert response.model_id == config.model_id
        assert response.usage == EXPECTED_USAGE
        assert response.metadata == EXPECTED_METADATA
        assert response.latency_seconds is not None
        assert len(fake_client.invoke_calls) == index + 1
        assert fake_client.invoke_calls[-1] == messages

    assert len(fake_client.invoke_calls) == len(dataset.cases)
    assert fake_client.bind_calls == []


def _tool_cases(dataset: Any) -> list[Any]:
    return [case for case in dataset.cases if case.category == "Tool calling"]


def _expected_tool_calls(case: Any) -> tuple[ToolCallRecord, ...]:
    return tuple(
        ToolCallRecord(
            name=call["tool"],
            args=dict(call["arguments"]),
            id=f"call-{index}",
        )
        for index, call in enumerate(case.expected_tool_calls)
    )


def _tool_response(case: Any) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": call["tool"],
                "args": dict(call["arguments"]),
                "id": f"call-{index}",
            }
            for index, call in enumerate(case.expected_tool_calls)
        ],
    )


@pytest.mark.parametrize(
    "config",
    CANDIDATE_MODELS,
    ids=[config.model_id for config in CANDIDATE_MODELS],
)
def test_tool_cases_bind_dataset_tools_and_normalize_calls(
    config: Any,
    dataset: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
) -> None:
    """All 10 tool cases bind dataset tools and normalize mocked tool calls."""
    expected_key = synthetic_credentials[config.api_key_env]
    if config.provider is Provider.GOOGLE:
        clients = provider_clients["google"]
    else:
        clients = provider_clients["groq"]

    adapter = create_adapter(config, expected_key)
    fake_client = clients[0]
    cases = _tool_cases(dataset)
    assert len(cases) == 10
    assert any(len(case.expected_tool_calls) > 1 for case in cases)

    for index, case in enumerate(cases):
        fake_client.responder = lambda _attempt, case=case: _tool_response(case)
        messages = prepare_messages(case)

        response = adapter.invoke(messages, tools=case.tool_definitions)

        expected_tools = to_langchain_tools(case.tool_definitions)
        assert fake_client.bind_calls[-1] == expected_tools
        assert len(expected_tools) == len(case.tool_definitions)
        for source, translated in zip(case.tool_definitions, expected_tools):
            function = translated["function"]
            assert function["name"] == source["name"]
            assert function["description"] == source["description"]
            assert function["parameters"] == source["parameters"]

        assert len(fake_client.events) == (index + 1) * 2
        assert fake_client.events[-2][0] == "bind"
        assert fake_client.events[-1][0] == "invoke"
        assert fake_client.events[-1][1] == messages

        assert isinstance(response, AdapterResponse)
        assert response.tool_calls == _expected_tool_calls(case)
        assert response.invalid_tool_calls == ()
        assert response.provider is config.provider
        assert response.model_id == config.model_id


def test_malformed_tool_calls_are_preserved_in_integration_path(
    dataset: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
) -> None:
    """Invalid provider tool calls are not silently promoted to valid calls."""
    config = CANDIDATE_MODELS[1]
    expected_key = synthetic_credentials[config.api_key_env]
    adapter = create_adapter(config, expected_key)
    fake_client = provider_clients["groq"][0]
    case = _tool_cases(dataset)[0]
    expected = case.expected_tool_calls[0]

    fake_client.responder = lambda _attempt: AIMessage(
        content="",
        tool_calls=[
            {
                "name": expected["tool"],
                "args": dict(expected["arguments"]),
                "id": "call-valid",
            }
        ],
        invalid_tool_calls=[
            {
                "name": "broken",
                "args": "{oops",
                "id": "call-invalid",
                "error": "invalid JSON",
            }
        ],
    )

    response = adapter.invoke(
        prepare_messages(case), tools=case.tool_definitions
    )

    assert response.tool_calls == (
        ToolCallRecord(
            name=expected["tool"],
            args=dict(expected["arguments"]),
            id="call-valid",
        ),
    )
    assert response.invalid_tool_calls == (
        ToolCallRecord(
            name="broken",
            args="{oops",
            id="call-invalid",
            error="invalid JSON",
        ),
    )


def _structured_cases(dataset: Any) -> list[Any]:
    return [
        case for case in dataset.cases if case.category == "Structured output"
    ]


def _adapter_for(
    config: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
) -> tuple[Any, FakeProviderClient]:
    expected_key = synthetic_credentials[config.api_key_env]
    if config.provider is Provider.GOOGLE:
        clients = provider_clients["google"]
    else:
        clients = provider_clients["groq"]
    adapter = create_adapter(config, expected_key)
    return adapter, clients[0]


def _record_structured_responses(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Capture AdapterResponse objects passed into the structured parser."""
    seen: list[Any] = []
    original = structured_module._parse_structured_response

    def recording_parse(
        response: AdapterResponse,
        schema: Any,
        semantic_constraints: Any = None,
    ) -> StructuredResult:
        seen.append(response)
        return original(response, schema, semantic_constraints)

    monkeypatch.setattr(
        structured_module, "_parse_structured_response", recording_parse
    )
    return seen


@pytest.mark.parametrize(
    "config",
    CANDIDATE_MODELS,
    ids=[config.model_id for config in CANDIDATE_MODELS],
)
def test_structured_cases_invoke_structured_successfully(
    config: Any,
    dataset: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 10 structured cases flow through invoke_structured for each candidate."""
    seen_responses = _record_structured_responses(monkeypatch)
    adapter, fake_client = _adapter_for(
        config, synthetic_credentials, provider_clients
    )
    cases = _structured_cases(dataset)
    assert len(cases) == 10
    assert set(STRUCTURED_VALUES) == {case.case_id for case in cases}

    for index, case in enumerate(cases):
        value = STRUCTURED_VALUES[case.case_id]
        payload = json.dumps(value)
        fake_client.responder = lambda _attempt, payload=payload: AIMessage(
            content=payload,
            usage_metadata=EXPECTED_USAGE,
            response_metadata=EXPECTED_METADATA,
        )

        result = invoke_structured(
            adapter,
            case.prompt,
            case.response_schema,
            case.semantic_constraints,
        )

        assert isinstance(result, StructuredResult)
        assert result.status is StructuredStatus.VALID
        assert result.value == value
        assert result.error is None
        assert result.reason is None
        assert result.response is seen_responses[-1]
        assert result.response.content == payload
        assert result.response.provider is config.provider
        assert result.response.model_id == config.model_id
        assert result.response.usage == EXPECTED_USAGE
        assert result.response.metadata == EXPECTED_METADATA
        assert result.response.latency_seconds is not None
        assert result.response.tool_calls == ()
        assert result.response.invalid_tool_calls == ()

        assert fake_client.bind_calls == []
        assert len(fake_client.invoke_calls) == index + 1
        assert fake_client.invoke_calls[-1] == build_structured_messages(
            case.prompt, case.response_schema
        )


@pytest.mark.parametrize(
    "config",
    CANDIDATE_MODELS,
    ids=[config.model_id for config in CANDIDATE_MODELS],
)
def test_structured_integration_invalid_json_and_schema_violation(
    config: Any,
    dataset: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
) -> None:
    """Invalid JSON and schema violations produce stable structured statuses."""
    adapter, fake_client = _adapter_for(
        config, synthetic_credentials, provider_clients
    )
    case = _structured_cases(dataset)[0]

    fake_client.responder = lambda _attempt: AIMessage(content="not JSON")
    invalid_json = invoke_structured(
        adapter, case.prompt, case.response_schema, case.semantic_constraints
    )
    assert invalid_json.status is StructuredStatus.INVALID_JSON
    assert invalid_json.reason == "json_decode"
    assert invalid_json.reason in STABLE_REASON_CODES
    assert invalid_json.value is None
    assert invalid_json.error and "not JSON" not in invalid_json.error
    assert invalid_json.response.content == "not JSON"

    payload = '{"summary":5,"status":"ok"}'
    fake_client.responder = lambda _attempt: AIMessage(content=payload)
    violation = invoke_structured(
        adapter, case.prompt, case.response_schema, case.semantic_constraints
    )
    assert violation.status is StructuredStatus.SCHEMA_VIOLATION
    assert violation.reason == "type_mismatch"
    assert violation.reason in STABLE_REASON_CODES
    assert violation.value is None
    assert violation.response.content == payload


def test_structured_integration_semantic_ordering(
    dataset: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
) -> None:
    """Case 009 ordering metadata is applied only when supplied."""
    config = CANDIDATE_MODELS[0]
    adapter, fake_client = _adapter_for(
        config, synthetic_credentials, provider_clients
    )
    case = next(
        case
        for case in _structured_cases(dataset)
        if case.case_id == "P2-STRUCTURED-009"
    )
    assert case.semantic_constraints == {
        "array_order": "ascending_lexicographic"
    }

    sorted_payload = json.dumps(["alpha", "beta", "gamma"])
    fake_client.responder = lambda _attempt: AIMessage(content=sorted_payload)
    valid = invoke_structured(
        adapter, case.prompt, case.response_schema, case.semantic_constraints
    )
    assert valid.status is StructuredStatus.VALID
    assert valid.value == ["alpha", "beta", "gamma"]

    unsorted_payload = json.dumps(["beta", "alpha", "gamma"])
    fake_client.responder = lambda _attempt: AIMessage(content=unsorted_payload)
    violation = invoke_structured(
        adapter, case.prompt, case.response_schema, case.semantic_constraints
    )
    assert violation.status is StructuredStatus.SCHEMA_VIOLATION
    assert violation.reason == "array_order"
    assert violation.reason in STABLE_REASON_CODES

    unconstrained = invoke_structured(
        adapter, case.prompt, case.response_schema, None
    )
    assert unconstrained.status is StructuredStatus.VALID
    assert unconstrained.value == ["beta", "alpha", "gamma"]


def _evidence_cases(dataset: Any) -> list[Any]:
    return [
        case
        for case in dataset.cases
        if case.category in ("Grounding", "Claim verification")
    ]


@pytest.mark.parametrize(
    "config",
    CANDIDATE_MODELS,
    ids=[config.model_id for config in CANDIDATE_MODELS],
)
def test_evidence_boundaries_are_preserved_through_adapters(
    config: Any,
    dataset: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
) -> None:
    """All 20 evidence cases forward labelled CV/JD context unchanged."""
    adapter, fake_client = _adapter_for(
        config, synthetic_credentials, provider_clients
    )
    cases = _evidence_cases(dataset)
    assert len(cases) == 20
    checked_jd_tokens = 0

    for index, case in enumerate(cases):
        messages = prepare_messages(case)
        response = adapter.invoke(messages)

        assert isinstance(response, AdapterResponse)
        assert len(fake_client.invoke_calls) == index + 1
        assert fake_client.invoke_calls[-1] == messages
        assert all(isinstance(message, SystemMessage) for message in messages[:-1])
        assert isinstance(messages[-1], HumanMessage)
        assert messages[-1].content == case.prompt

        labels = "\n".join(message.content for message in messages[:-1])
        if case.cv_evidence:
            assert "Candidate CV evidence" in labels
            cv_message = messages[0]
            cv_source = json.dumps(
                [fixture.content for fixture in case.cv_evidence],
                ensure_ascii=False,
            ).lower()
            for fixture in case.jd_context:
                assert fixture.fixture_id not in cv_message.content
                for requirement in fixture.content["requirements"]:
                    if requirement.lower() not in cv_source:
                        assert requirement.lower() not in cv_message.content.lower()
                        checked_jd_tokens += 1
        if case.jd_context:
            assert "Job description context" in labels
            assert "not evidence" in labels
            assert messages[1].content.startswith("Job description context")

    assert checked_jd_tokens > 0


@pytest.mark.parametrize(
    "config",
    CANDIDATE_MODELS,
    ids=[config.model_id for config in CANDIDATE_MODELS],
)
def test_transient_retry_then_success_ordinary(
    config: Any,
    dataset: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
    collected_sleeps: list[float],
) -> None:
    """Two transient failures are retried before an ordinary success."""
    adapter, fake_client = _adapter_for(
        config, synthetic_credentials, provider_clients
    )

    def responder(attempt: int) -> AIMessage:
        if attempt < 3:
            raise ConnectionError("network")
        return _success_message()

    fake_client.responder = responder
    response = adapter.invoke(prepare_messages(dataset.cases[0]))

    assert response.content == FAKE_CONTENT
    assert len(fake_client.invoke_calls) == 3
    assert collected_sleeps == [0.5, 1.0]


@pytest.mark.parametrize(
    "config",
    CANDIDATE_MODELS,
    ids=[config.model_id for config in CANDIDATE_MODELS],
)
def test_transient_retry_then_success_structured(
    config: Any,
    dataset: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
    collected_sleeps: list[float],
) -> None:
    """Two transient failures are retried before a structured success."""
    adapter, fake_client = _adapter_for(
        config, synthetic_credentials, provider_clients
    )
    case = _structured_cases(dataset)[0]
    payload = json.dumps(STRUCTURED_VALUES[case.case_id])

    def responder(attempt: int) -> AIMessage:
        if attempt < 3:
            raise ConnectionError("network")
        return _success_message(payload)

    fake_client.responder = responder
    result = invoke_structured(
        adapter, case.prompt, case.response_schema, case.semantic_constraints
    )

    assert result.status is StructuredStatus.VALID
    assert result.value == STRUCTURED_VALUES[case.case_id]
    assert len(fake_client.invoke_calls) == 3
    assert collected_sleeps == [0.5, 1.0]
    assert fake_client.bind_calls == []


@pytest.mark.parametrize(
    "config",
    CANDIDATE_MODELS,
    ids=[config.model_id for config in CANDIDATE_MODELS],
)
def test_retry_exhaustion_propagates_through_structured_invocation(
    config: Any,
    dataset: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
    collected_sleeps: list[float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exhausted retries raise one sanitized error that passes through unchanged."""
    adapter, fake_client = _adapter_for(
        config, synthetic_credentials, provider_clients
    )
    case = _structured_cases(dataset)[0]

    def always_fail(_attempt: int) -> AIMessage:
        raise HttpFailure(503)

    fake_client.responder = always_fail
    raised: list[ModelInvocationError] = []
    original_invoke = adapter.invoke

    def recording_invoke(*args: Any, **kwargs: Any) -> AdapterResponse:
        try:
            return original_invoke(*args, **kwargs)
        except ModelInvocationError as exc:
            raised.append(exc)
            raise

    monkeypatch.setattr(adapter, "invoke", recording_invoke)

    with pytest.raises(ModelInvocationError) as exc_info:
        invoke_structured(
            adapter, case.prompt, case.response_schema, case.semantic_constraints
        )

    error = exc_info.value
    assert error is raised[0]
    assert error.attempts == 3
    assert error.info.category is ErrorCategory.SERVER
    assert "SECRET_FAILURE" not in str(error)
    assert len(fake_client.invoke_calls) == 3
    assert collected_sleeps == [0.5, 1.0]


@pytest.mark.parametrize(
    "config",
    CANDIDATE_MODELS,
    ids=[config.model_id for config in CANDIDATE_MODELS],
)
def test_non_retryable_auth_failure_is_sanitized(
    config: Any,
    dataset: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
    collected_sleeps: list[float],
) -> None:
    """Authentication failures stop immediately with a sanitized public error."""
    adapter, fake_client = _adapter_for(
        config, synthetic_credentials, provider_clients
    )

    def raise_auth(_attempt: int) -> AIMessage:
        raise HttpFailure(401)

    fake_client.responder = raise_auth

    with pytest.raises(ModelInvocationError) as exc_info:
        adapter.invoke(prepare_messages(dataset.cases[0]))

    error = exc_info.value
    assert error.attempts == 1
    assert error.info.category is ErrorCategory.AUTHENTICATION
    assert "SECRET_FAILURE" not in str(error)
    assert len(fake_client.invoke_calls) == 1
    assert collected_sleeps == []


@pytest.mark.parametrize(
    "config",
    CANDIDATE_MODELS,
    ids=[config.model_id for config in CANDIDATE_MODELS],
)
def test_rate_limit_retry_uses_retry_after(
    config: Any,
    dataset: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
    collected_sleeps: list[float],
) -> None:
    """A 429 Retry-After hint produces one delayed retry and then success."""
    adapter, fake_client = _adapter_for(
        config, synthetic_credentials, provider_clients
    )

    def responder(attempt: int) -> AIMessage:
        if attempt == 1:
            raise HttpFailure(429, {"Retry-After": "2"})
        return _success_message()

    fake_client.responder = responder
    response = adapter.invoke(prepare_messages(dataset.cases[0]))

    assert response.content == FAKE_CONTENT
    assert len(fake_client.invoke_calls) == 2
    assert collected_sleeps == [2.0]


def _response_snapshot(response: AdapterResponse) -> tuple[Any, ...]:
    return (
        response.content,
        response.provider,
        response.model_id,
        response.usage,
        response.metadata,
        response.tool_calls,
        response.invalid_tool_calls,
    )


def _structured_snapshot(result: StructuredResult) -> tuple[Any, ...]:
    return (
        result.status,
        result.value,
        result.error,
        result.reason,
        result.response.content,
        result.response.usage,
        result.response.metadata,
        result.response.tool_calls,
        result.response.invalid_tool_calls,
    )


def test_repeated_offline_executions_are_deterministic(
    dataset: Any,
    synthetic_credentials: dict[str, str],
    provider_clients: dict[str, list[FakeProviderClient]],
) -> None:
    """Representative executions are stable without comparing latency."""
    config = CANDIDATE_MODELS[0]
    adapter, fake_client = _adapter_for(
        config, synthetic_credentials, provider_clients
    )

    ordinary = next(
        case
        for case in dataset.cases
        if case.category == "Reasoning" and not case.fixture_ids
    )
    ordinary_messages = prepare_messages(ordinary)
    assert ordinary_messages == prepare_messages(ordinary)
    fake_client.responder = lambda _attempt: _success_message()
    first = adapter.invoke(ordinary_messages)
    second = adapter.invoke(prepare_messages(ordinary))
    assert _response_snapshot(first) == _response_snapshot(second)

    tool_case = _tool_cases(dataset)[0]
    tool_messages = prepare_messages(tool_case)
    assert tool_messages == prepare_messages(tool_case)
    fake_client.responder = lambda _attempt: _tool_response(tool_case)
    first_tool = adapter.invoke(tool_messages, tools=tool_case.tool_definitions)
    second_tool = adapter.invoke(
        prepare_messages(tool_case), tools=tool_case.tool_definitions
    )
    assert _response_snapshot(first_tool) == _response_snapshot(second_tool)

    structured = _structured_cases(dataset)[0]
    payload = json.dumps(STRUCTURED_VALUES[structured.case_id])
    fake_client.responder = lambda _attempt: _success_message(payload)
    first_structured = invoke_structured(
        adapter,
        structured.prompt,
        structured.response_schema,
        structured.semantic_constraints,
    )
    second_structured = invoke_structured(
        adapter,
        structured.prompt,
        structured.response_schema,
        structured.semantic_constraints,
    )
    assert _structured_snapshot(first_structured) == _structured_snapshot(
        second_structured
    )
    assert fake_client.invoke_calls[-2] == fake_client.invoke_calls[-1]
