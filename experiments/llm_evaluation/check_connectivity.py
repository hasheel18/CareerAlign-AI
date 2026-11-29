"""Minimal, reusable connectivity check for selected LLM providers."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPT = "Reply with exactly: OK"
EXPECTED_RESPONSE = "OK"
REQUEST_TIMEOUT_SECONDS = 30.0
REQUIRED_ENV_VARS = ("GOOGLE_API_KEY", "GROQ_API_KEY")

TEST_MODELS = (
    ("gemini-3.5-flash-lite", "google"),
    ("openai/gpt-oss-120b", "groq"),
    ("openai/gpt-oss-20b", "groq"),
)


def load_credentials() -> dict[str, str]:
    """Load and validate credential presence without displaying values."""
    load_dotenv(PROJECT_ROOT / ".env")
    credentials = {name: os.getenv(name, "") for name in REQUIRED_ENV_VARS}
    missing = [name for name, value in credentials.items() if not value.strip()]
    if missing:
        raise RuntimeError(f"Missing environment variable(s): {', '.join(missing)}")
    return credentials


def build_model(model_id: str, provider: str, credentials: dict[str, str]) -> Any:
    """Create one LangChain chat model using the installed API signatures."""
    if provider == "google":
        return ChatGoogleGenerativeAI(
            model=model_id,
            api_key=credentials["GOOGLE_API_KEY"],
            vertexai=False,
            request_timeout=REQUEST_TIMEOUT_SECONDS,
            retries=0,
        )

    if provider == "groq":
        return ChatGroq(
            model=model_id,
            api_key=credentials["GROQ_API_KEY"],
            temperature=0,
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=0,
        )

    raise ValueError(f"Unsupported provider: {provider}")


def extract_status_code(exc: Exception) -> int | None:
    """Read a numeric HTTP status code without inspecting exception text."""
    for attribute in ("status_code", "code", "status"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return None


def classify_error(exc: Exception, status_code: int | None) -> str:
    """Map exception types and HTTP status codes to sanitized categories."""
    exception_name = type(exc).__name__.lower()

    if status_code in (401, 403) or any(
        marker in exception_name
        for marker in ("auth", "unauthorized", "permission", "credential")
    ):
        return "authentication"

    if status_code == 404 or any(
        marker in exception_name for marker in ("notfound", "not_found")
    ):
        return "unavailable_model"

    if status_code == 429 or any(
        marker in exception_name for marker in ("ratelimit", "rate_limit", "quota")
    ):
        return "rate_limit"

    if status_code in (408, 504) or any(
        marker in exception_name for marker in ("timeout", "timedout")
    ):
        return "timeout"

    if status_code in (500, 502, 503) or any(
        marker in exception_name
        for marker in ("connection", "network", "unreachable", "serviceunavailable")
    ):
        return "network"

    if status_code == 400:
        return "request_error"

    return "unexpected"


def summarize_error(exc: Exception) -> dict[str, Any]:
    """Return only sanitized error details safe for logging."""
    status_code = extract_status_code(exc)
    return {
        "category": classify_error(exc, status_code),
        "exception_type": type(exc).__name__,
        "status_code": status_code,
    }


def normalize_response_content(content: Any) -> str:
    """Normalize string or structured message content to plain text."""
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block.strip())
                continue

            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text.strip())
                continue

            text = getattr(block, "text", None)
            if isinstance(text, str):
                parts.append(text.strip())

        return " ".join(part for part in parts if part).strip()

    return str(content).strip()


def check_model(
    model_id: str,
    provider: str,
    credentials: dict[str, str],
) -> dict[str, Any]:
    """Run one request against one model and return a serializable record."""
    result: dict[str, Any] = {
        "model": model_id,
        "provider": provider,
        "connectivity_success": False,
        "response_matches_expected": None,
        "response": None,
        "expected_response": EXPECTED_RESPONSE,
        "latency_seconds": None,
        "usage": None,
        "error": None,
    }

    started: float | None = None

    try:
        model = build_model(model_id, provider, credentials)

        started = time.perf_counter()
        message = model.invoke([HumanMessage(content=PROMPT)])
        result["latency_seconds"] = round(time.perf_counter() - started, 3)

        response = normalize_response_content(message.content)
        result["response"] = response
        result["response_matches_expected"] = response == EXPECTED_RESPONSE

        usage = getattr(message, "usage_metadata", None)
        result["usage"] = dict(usage) if usage else None

        result["connectivity_success"] = True

    except Exception as exc:
        if started is not None:
            result["latency_seconds"] = round(time.perf_counter() - started, 3)

        result["error"] = summarize_error(exc)

    return result


def main() -> None:
    """Validate credentials, check each model once, and print JSON results."""
    try:
        credentials = load_credentials()
    except RuntimeError as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        raise SystemExit(1) from None

    results = [
        check_model(model_id, provider, credentials)
        for model_id, provider in TEST_MODELS
    ]
    print(json.dumps(results, indent=2))

    if any(not result["connectivity_success"] for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
