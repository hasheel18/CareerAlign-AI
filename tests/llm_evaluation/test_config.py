"""Offline tests for harness model configuration."""

from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation.harness.config import (  # noqa: E402
    CANDIDATE_MODELS,
    PROJECT_ROOT,
    ModelConfig,
    Provider,
    load_credentials,
)

GOOGLE_KEY = "synthetic-google-key"
GROQ_KEY = "synthetic-groq-key"


def test_project_root_points_to_repository_root() -> None:
    assert (PROJECT_ROOT / "pyproject.toml").is_file()
    assert (PROJECT_ROOT / "README.md").is_file()


def test_provider_values_match_connectivity_output() -> None:
    assert Provider.GOOGLE.value == "google"
    assert Provider.GROQ.value == "groq"
    assert Provider("google") is Provider.GOOGLE
    assert Provider("groq") is Provider.GROQ


def test_candidate_models_are_exactly_the_approved_three() -> None:
    assert [(model.provider, model.model_id) for model in CANDIDATE_MODELS] == [
        (Provider.GOOGLE, "gemini-3.5-flash-lite"),
        (Provider.GROQ, "openai/gpt-oss-120b"),
        (Provider.GROQ, "openai/gpt-oss-20b"),
    ]


def test_candidate_credentials_and_sampling_settings() -> None:
    google, groq_120b, groq_20b = CANDIDATE_MODELS

    assert google.api_key_env == "GOOGLE_API_KEY"
    assert google.temperature is None
    assert groq_120b.api_key_env == "GROQ_API_KEY"
    assert groq_20b.api_key_env == "GROQ_API_KEY"
    assert groq_120b.temperature == 0
    assert groq_20b.temperature == 0
    assert all(model.timeout_seconds == 30.0 for model in CANDIDATE_MODELS)


def test_model_config_is_immutable() -> None:
    config: ModelConfig = CANDIDATE_MODELS[0]
    with pytest.raises(FrozenInstanceError):
        config.model_id = "changed"  # type: ignore[misc]


def test_load_credentials_reads_injected_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"GOOGLE_API_KEY={GOOGLE_KEY}\nGROQ_API_KEY={GROQ_KEY}\n",
        encoding="utf-8",
    )

    assert load_credentials(env_file) == {
        "GOOGLE_API_KEY": GOOGLE_KEY,
        "GROQ_API_KEY": GROQ_KEY,
    }


def test_load_credentials_prefers_existing_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", GOOGLE_KEY)
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GOOGLE_API_KEY=from-file\nGROQ_API_KEY=from-file\n",
        encoding="utf-8",
    )

    assert load_credentials(env_file) == {
        "GOOGLE_API_KEY": GOOGLE_KEY,
        "GROQ_API_KEY": GROQ_KEY,
    }


def test_load_credentials_reports_missing_names_without_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"GOOGLE_API_KEY={GOOGLE_KEY}\n", encoding="utf-8")

    with pytest.raises(RuntimeError) as exc_info:
        load_credentials(env_file)

    message = str(exc_info.value)
    assert "GROQ_API_KEY" in message
    assert "GOOGLE_API_KEY" not in message
    assert GOOGLE_KEY not in message


def test_load_credentials_treats_blank_value_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    env_file = tmp_path / ".env"
    env_file.write_text("GOOGLE_API_KEY=   \n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        load_credentials(env_file)
