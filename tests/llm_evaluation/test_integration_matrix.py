"""Offline smoke matrix across the real dataset and provider adapters."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness.adapters import google as google_adapter  # noqa: E402
from experiments.llm_evaluation.harness.adapters import groq as groq_adapter  # noqa: E402
from experiments.llm_evaluation.harness.cases import load_dataset, prepare_messages  # noqa: E402
from experiments.llm_evaluation.harness.config import (  # noqa: E402
    CANDIDATE_MODELS,
    Provider,
    load_credentials,
)
from experiments.llm_evaluation.harness.factory import create_adapter  # noqa: E402
from experiments.llm_evaluation.harness.invocation import to_langchain_tools  # noqa: E402
from experiments.llm_evaluation.harness.response import (  # noqa: E402
    AdapterResponse,
    ToolCallRecord,
)

FAKE_CONTENT = "integration ok"
EXPECTED_KEYS = {
    "GOOGLE_API_KEY": "synthetic-google-key",
    "GROQ_API_KEY": "synthetic-groq-key",
}
EXPECTED_USAGE = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
EXPECTED_METADATA = {"finish_reason": "stop"}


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
