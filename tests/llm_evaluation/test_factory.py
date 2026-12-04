"""Offline tests for provider adapter dispatch."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness.adapters import (  # noqa: E402
    GoogleModelAdapter,
    GroqModelAdapter,
    ModelAdapter,
)
from experiments.llm_evaluation.harness.adapters import google as google_adapter  # noqa: E402
from experiments.llm_evaluation.harness.adapters import groq as groq_adapter  # noqa: E402
from experiments.llm_evaluation.harness.config import CANDIDATE_MODELS  # noqa: E402
from experiments.llm_evaluation.harness.factory import create_adapter  # noqa: E402

GOOGLE_CONFIG, GROQ_120B, GROQ_20B = CANDIDATE_MODELS
API_KEY = "synthetic-key"


class FakeModel:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[FakeModel], list[FakeModel]]:
    google_models: list[FakeModel] = []
    groq_models: list[FakeModel] = []

    def google_factory(**kwargs: Any) -> FakeModel:
        model = FakeModel(**kwargs)
        google_models.append(model)
        return model

    def groq_factory(**kwargs: Any) -> FakeModel:
        model = FakeModel(**kwargs)
        groq_models.append(model)
        return model

    monkeypatch.setattr(google_adapter, "ChatGoogleGenerativeAI", google_factory)
    monkeypatch.setattr(groq_adapter, "ChatGroq", groq_factory)
    return google_models, groq_models


def test_factory_returns_google_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    google_models, groq_models = _install_fakes(monkeypatch)

    adapter = create_adapter(GOOGLE_CONFIG, API_KEY)

    assert isinstance(adapter, GoogleModelAdapter)
    assert isinstance(adapter, ModelAdapter)
    assert adapter.config is GOOGLE_CONFIG
    assert google_models[0].kwargs["api_key"] == API_KEY
    assert groq_models == []


@pytest.mark.parametrize("config", [GROQ_120B, GROQ_20B])
def test_factory_returns_groq_adapter(
    monkeypatch: pytest.MonkeyPatch, config: Any
) -> None:
    google_models, groq_models = _install_fakes(monkeypatch)

    adapter = create_adapter(config, API_KEY)

    assert isinstance(adapter, GroqModelAdapter)
    assert isinstance(adapter, ModelAdapter)
    assert adapter.config is config
    assert groq_models[0].kwargs == {
        "model": config.model_id,
        "api_key": API_KEY,
        "temperature": 0,
        "timeout": 30.0,
        "max_retries": 0,
    }
    assert google_models == []


def test_factory_rejects_unsupported_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fakes(monkeypatch)
    unsupported = replace(GOOGLE_CONFIG, provider="anthropic")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported provider"):
        create_adapter(unsupported, API_KEY)


def test_both_adapters_are_exported_from_package() -> None:
    assert issubclass(GoogleModelAdapter, object)
    assert issubclass(GroqModelAdapter, object)
    assert GoogleModelAdapter.__module__.endswith("adapters.google")
    assert GroqModelAdapter.__module__.endswith("adapters.groq")
