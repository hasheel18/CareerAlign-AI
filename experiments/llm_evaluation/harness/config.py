"""Provider-neutral model configuration for the LLM evaluation harness."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv

# config.py lives at <root>/experiments/llm_evaluation/harness/config.py.
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Provider(str, Enum):
    """Supported providers, using values emitted by the connectivity check."""

    GOOGLE = "google"
    GROQ = "groq"


@dataclass(frozen=True)
class ModelConfig:
    """Immutable description of one approved evaluation candidate."""

    provider: Provider
    model_id: str
    api_key_env: str
    timeout_seconds: float = 30.0
    # Google's selected model uses fixed sampling; None means omit the parameter.
    temperature: float | None = None


CANDIDATE_MODELS: tuple[ModelConfig, ...] = (
    ModelConfig(
        provider=Provider.GOOGLE,
        model_id="gemini-3.5-flash-lite",
        api_key_env="GOOGLE_API_KEY",
    ),
    ModelConfig(
        provider=Provider.GROQ,
        model_id="openai/gpt-oss-120b",
        api_key_env="GROQ_API_KEY",
        temperature=0.0,
    ),
    ModelConfig(
        provider=Provider.GROQ,
        model_id="openai/gpt-oss-20b",
        api_key_env="GROQ_API_KEY",
        temperature=0.0,
    ),
)


def load_credentials(env_path: Path | None = None) -> dict[str, str]:
    """Load and validate API keys without displaying or logging their values.

    The injected path keeps tests independent of the private local ``.env``.
    Existing process variables take precedence, matching ``python-dotenv``'s
    default non-overriding behaviour.
    """
    load_dotenv(env_path if env_path is not None else PROJECT_ROOT / ".env")
    variable_names = dict.fromkeys(model.api_key_env for model in CANDIDATE_MODELS)
    credentials = {name: os.getenv(name, "") for name in variable_names}
    missing = [name for name, value in credentials.items() if not value.strip()]
    if missing:
        raise RuntimeError(f"Missing environment variable(s): {', '.join(missing)}")
    return credentials
