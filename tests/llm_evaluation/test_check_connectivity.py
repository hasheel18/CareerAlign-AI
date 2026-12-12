"""Offline characterization tests for the existing connectivity script.

These tests document current behaviour. The script is not modified when a
behaviour looks unusual.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import HumanMessage

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.llm_evaluation import check_connectivity as connectivity  # noqa: E402

GOOGLE_KEY = "synthetic-google-key"
GROQ_KEY = "synthetic-groq-key"
CREDENTIALS = {"GOOGLE_API_KEY": GOOGLE_KEY, "GROQ_API_KEY": GROQ_KEY}


class AuthenticationError(Exception):
    pass


class NotFoundError(Exception):
    pass


class RateLimitError(Exception):
    pass


class APITimeoutError(Exception):
    pass


class ServiceUnavailable(Exception):
    pass


class FakeClient:
    """Captured constructor arguments and a scripted response."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.invoke_calls: list[Any] = []
        self.message: Any = SimpleNamespace(content="OK")
        self.error: Exception | None = None

    def invoke(self, messages: Any) -> Any:
        self.invoke_calls.append(messages)
        if self.error is not None:
            raise self.error
        return self.message


def _clear_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


def _fixed_clock(monkeypatch: pytest.MonkeyPatch, values: list[float]) -> None:
    readings = iter(values)

    def counter() -> float:
        try:
            return next(readings)
        except StopIteration:
            return values[-1]

    monkeypatch.setattr(connectivity.time, "perf_counter", counter)


def test_constants_describe_the_three_approved_candidates() -> None:
    assert connectivity.TEST_MODELS == (
        ("gemini-3.5-flash-lite", "google"),
        ("openai/gpt-oss-120b", "groq"),
        ("openai/gpt-oss-20b", "groq"),
    )
    assert connectivity.PROMPT == "Reply with exactly: OK"
    assert connectivity.EXPECTED_RESPONSE == "OK"
    assert connectivity.REQUEST_TIMEOUT_SECONDS == 30.0
    assert connectivity.REQUIRED_ENV_VARS == ("GOOGLE_API_KEY", "GROQ_API_KEY")


def test_load_credentials_reads_both_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_credentials(monkeypatch)
    monkeypatch.setattr(connectivity, "PROJECT_ROOT", tmp_path)
    (tmp_path / ".env").write_text(
        f"GOOGLE_API_KEY={GOOGLE_KEY}\nGROQ_API_KEY={GROQ_KEY}\n",
        encoding="utf-8",
    )

    assert connectivity.load_credentials() == CREDENTIALS


def test_load_credentials_reports_missing_names_without_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_credentials(monkeypatch)
    monkeypatch.setattr(connectivity, "PROJECT_ROOT", tmp_path)
    (tmp_path / ".env").write_text(
        f"GOOGLE_API_KEY={GOOGLE_KEY}\n", encoding="utf-8"
    )

    with pytest.raises(RuntimeError) as exc_info:
        connectivity.load_credentials()

    message = str(exc_info.value)
    assert "GROQ_API_KEY" in message
    assert "GOOGLE_API_KEY" not in message
    assert GOOGLE_KEY not in message


def test_load_credentials_treats_blank_value_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_credentials(monkeypatch)
    monkeypatch.setattr(connectivity, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    (tmp_path / ".env").write_text("GOOGLE_API_KEY=   \n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        connectivity.load_credentials()


def test_build_model_google_uses_expected_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[FakeClient] = []

    def factory(**kwargs: Any) -> FakeClient:
        client = FakeClient(**kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(connectivity, "ChatGoogleGenerativeAI", factory)

    model = connectivity.build_model("gemini-3.5-flash-lite", "google", CREDENTIALS)

    assert model is created[0]
    assert created[0].kwargs == {
        "model": "gemini-3.5-flash-lite",
        "api_key": GOOGLE_KEY,
        "vertexai": False,
        "request_timeout": 30.0,
        "retries": 0,
    }
    assert "temperature" not in created[0].kwargs


@pytest.mark.parametrize("model_id", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])
def test_build_model_groq_uses_expected_arguments(
    monkeypatch: pytest.MonkeyPatch, model_id: str
) -> None:
    created: list[FakeClient] = []

    def factory(**kwargs: Any) -> FakeClient:
        client = FakeClient(**kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(connectivity, "ChatGroq", factory)

    connectivity.build_model(model_id, "groq", CREDENTIALS)

    assert created[0].kwargs == {
        "model": model_id,
        "api_key": GROQ_KEY,
        "temperature": 0,
        "timeout": 30.0,
        "max_retries": 0,
    }


def test_build_model_rejects_unsupported_provider() -> None:
    with pytest.raises(ValueError, match="Unsupported provider"):
        connectivity.build_model("anything", "anthropic", CREDENTIALS)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("  OK  ", "OK"),
        (
            [
                "Hello",
                {"type": "text", "text": " world "},
                SimpleNamespace(text=" again "),
                {"type": "image", "url": "ignored"},
            ],
            "Hello world again",
        ),
        ([], ""),
        (None, "None"),
        (123, "123"),
    ],
)
def test_normalize_response_content(content: Any, expected: str) -> None:
    assert connectivity.normalize_response_content(content) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(429, 429), ("503", 503), (418, 418), (None, None), ("not-a-code", None)],
)
def test_extract_status_code(value: Any, expected: int | None) -> None:
    exc = RuntimeError("unused")
    if value is not None:
        exc.code = value  # type: ignore[attr-defined]

    assert connectivity.extract_status_code(exc) == expected


@pytest.mark.parametrize(
    ("status", "exception", "expected"),
    [
        (401, RuntimeError("x"), "authentication"),
        (403, RuntimeError("x"), "authentication"),
        (None, AuthenticationError("x"), "authentication"),
        (404, RuntimeError("x"), "unavailable_model"),
        (None, NotFoundError("x"), "unavailable_model"),
        (429, RuntimeError("x"), "rate_limit"),
        (None, RateLimitError("x"), "rate_limit"),
        (408, RuntimeError("x"), "timeout"),
        (504, RuntimeError("x"), "timeout"),
        (None, APITimeoutError("x"), "timeout"),
        (500, RuntimeError("x"), "network"),
        (502, RuntimeError("x"), "network"),
        (503, RuntimeError("x"), "network"),
        (None, ServiceUnavailable("x"), "network"),
        (None, ConnectionError("x"), "network"),
        (400, RuntimeError("x"), "request_error"),
        (418, RuntimeError("x"), "unexpected"),
    ],
)
def test_classify_error_categories(
    status: int | None, exception: Exception, expected: str
) -> None:
    assert connectivity.classify_error(exception, status) == expected


def test_summarize_error_exposes_only_sanitized_fields() -> None:
    exc = RateLimitError("raw response with api_key=SECRET_VALUE")
    exc.status_code = 429  # type: ignore[attr-defined]

    summary = connectivity.summarize_error(exc)

    assert summary == {
        "category": "rate_limit",
        "exception_type": "RateLimitError",
        "status_code": 429,
    }
    assert "SECRET_VALUE" not in str(summary)


def test_check_model_success_records_latency_usage_and_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fixed_clock(monkeypatch, [10.0, 11.5])
    fake = FakeClient()
    fake.message = SimpleNamespace(
        content=["OK"],
        usage_metadata={"input_tokens": 5, "total_tokens": 7},
    )
    monkeypatch.setattr(connectivity, "build_model", lambda *args: fake)

    result = connectivity.check_model("gemini-3.5-flash-lite", "google", CREDENTIALS)

    assert result == {
        "model": "gemini-3.5-flash-lite",
        "provider": "google",
        "connectivity_success": True,
        "response_matches_expected": True,
        "response": "OK",
        "expected_response": "OK",
        "latency_seconds": 1.5,
        "usage": {"input_tokens": 5, "total_tokens": 7},
        "error": None,
    }
    assert fake.invoke_calls == [[HumanMessage(content=connectivity.PROMPT)]]


def test_check_model_missing_usage_is_reported_as_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fixed_clock(monkeypatch, [1.0, 1.25])
    fake = FakeClient()
    fake.message = SimpleNamespace(content="DIFFERENT")
    monkeypatch.setattr(connectivity, "build_model", lambda *args: fake)

    result = connectivity.check_model("openai/gpt-oss-20b", "groq", CREDENTIALS)

    assert result["usage"] is None
    assert result["response"] == "DIFFERENT"
    assert result["response_matches_expected"] is False
    assert result["latency_seconds"] == 0.25


def test_check_model_failure_records_sanitized_error_and_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fixed_clock(monkeypatch, [10.0, 11.5])
    fake = FakeClient()
    fake.error = RateLimitError("raw api_key=SECRET_VALUE")
    monkeypatch.setattr(connectivity, "build_model", lambda *args: fake)

    result = connectivity.check_model("openai/gpt-oss-120b", "groq", CREDENTIALS)

    assert result["connectivity_success"] is False
    assert result["response"] is None
    assert result["response_matches_expected"] is None
    assert result["latency_seconds"] == 1.5
    assert result["usage"] is None
    assert result["error"] == {
        "category": "rate_limit",
        "exception_type": "RateLimitError",
        "status_code": None,
    }
    assert "SECRET_VALUE" not in str(result)


def test_check_model_build_failure_has_no_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fixed_clock(monkeypatch, [10.0])

    def fail_build(*args: Any) -> Any:
        raise AuthenticationError("raw api_key=SECRET_VALUE")

    monkeypatch.setattr(connectivity, "build_model", fail_build)

    result = connectivity.check_model("gemini-3.5-flash-lite", "google", CREDENTIALS)

    assert result["connectivity_success"] is False
    assert result["latency_seconds"] is None
    assert result["error"]["category"] == "authentication"
    assert "SECRET_VALUE" not in str(result)


def test_main_prints_error_json_and_exits_on_missing_credentials(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail_load() -> dict[str, str]:
        raise RuntimeError("Missing environment variable(s): GOOGLE_API_KEY")

    monkeypatch.setattr(connectivity, "load_credentials", fail_load)

    with pytest.raises(SystemExit) as exc_info:
        connectivity.main()

    assert exc_info.value.code == 1
    assert json.loads(capsys.readouterr().out) == {
        "error": "Missing environment variable(s): GOOGLE_API_KEY"
    }


def test_main_checks_each_model_and_prints_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(connectivity, "load_credentials", lambda: CREDENTIALS)
    calls: list[tuple[str, str, dict[str, str]]] = []

    def fake_check(
        model_id: str, provider: str, credentials: dict[str, str]
    ) -> dict[str, Any]:
        calls.append((model_id, provider, credentials))
        return {
            "model": model_id,
            "provider": provider,
            "connectivity_success": True,
        }

    monkeypatch.setattr(connectivity, "check_model", fake_check)

    connectivity.main()

    assert calls == [
        (model_id, provider, CREDENTIALS)
        for model_id, provider in connectivity.TEST_MODELS
    ]
    assert len(json.loads(capsys.readouterr().out)) == 3


def test_main_exits_when_any_check_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(connectivity, "load_credentials", lambda: CREDENTIALS)

    def fake_check(
        model_id: str, provider: str, credentials: dict[str, str]
    ) -> dict[str, Any]:
        return {
            "model": model_id,
            "provider": provider,
            "connectivity_success": model_id != "openai/gpt-oss-20b",
        }

    monkeypatch.setattr(connectivity, "check_model", fake_check)

    with pytest.raises(SystemExit) as exc_info:
        connectivity.main()

    assert exc_info.value.code == 1
    assert len(json.loads(capsys.readouterr().out)) == 3
