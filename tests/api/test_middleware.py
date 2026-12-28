"""Focused tests for response-start tracking in the sanitized-error middleware."""

from __future__ import annotations

import asyncio
import json
import logging

import pytest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.api.main import _SanitizedUnexpectedErrors

_SENSITIVE = "CONFIDENTIAL_CV_MARKER C:\\Users\\ASUS\\Desktop\\private_cv.pdf"
_SCOPE: Scope = {
    "type": "http",
    "method": "POST",
    "path": "/api/v1/ingestion/documents",
    "headers": [],
}


class _FailingApp:
    """Downstream ASGI app that fails before or after starting a response."""

    def __init__(self, *, send_start: bool) -> None:
        self._send_start = send_start

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self._send_start:
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send(
                {"type": "http.response.body", "body": b'{"partial":', "more_body": True}
            )
        raise RuntimeError(_SENSITIVE)


def _run(app: ASGIApp) -> list[Message]:
    messages: list[Message] = []

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Message) -> None:
        messages.append(message)

    asyncio.run(app(_SCOPE, receive, send))
    return messages


def test_unexpected_error_before_response_start_returns_sanitized_500(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        messages = _run(_SanitizedUnexpectedErrors(_FailingApp(send_start=False)))
    starts = [message for message in messages if message["type"] == "http.response.start"]
    assert len(starts) == 1
    assert starts[0]["status"] == 500
    body = b"".join(
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    )
    assert json.loads(body) == {
        "error": {
            "code": "internal_error",
            "stage": "api",
            "message": "An unexpected error occurred.",
            "document_id": None,
        }
    }
    assert _SENSITIVE not in repr(messages)
    assert "Unhandled ingestion API error" in caplog.text
    assert _SENSITIVE not in caplog.text


def test_unexpected_error_after_response_start_sends_no_second_response(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        messages = _run(_SanitizedUnexpectedErrors(_FailingApp(send_start=True)))
    starts = [message for message in messages if message["type"] == "http.response.start"]
    assert len(starts) == 1
    assert starts[0]["status"] == 200
    bodies = [
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    ]
    assert bodies == [b'{"partial":']
    assert _SENSITIVE not in repr(messages)
    assert "Unhandled ingestion API error" in caplog.text
    assert _SENSITIVE not in caplog.text
