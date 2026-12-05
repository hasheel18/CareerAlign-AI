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
from experiments.llm_evaluation.harness.response import AdapterResponse  # noqa: E402

FAKE_CONTENT = "integration ok"
EXPECTED_KEYS = {
    "GOOGLE_API_KEY": "synthetic-google-key",
    "GROQ_API_KEY": "synthetic-groq-key",
}
EXPECTED_USAGE = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
EXPECTED_METADATA = {"finish_reason": "stop"}


class FakeProviderClient:
    """Deterministic provider client that records invocations."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.invoke_calls: list[Any] = []

    def bind_tools(self, tools: Any) -> Any:
        raise AssertionError("Group 5B-1 must not bind tools")

    def invoke(self, messages: Any) -> AIMessage:
        self.invoke_calls.append(messages)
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
