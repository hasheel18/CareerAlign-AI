"""Deterministic, sanitized JSON serialization for execution records.

Secret detection is heuristic: it recognizes common key names, assignment
patterns, bearer tokens, and well-known key prefixes. It cannot guarantee that
every possible secret is detected.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from typing import Any

from .records import ExecutionRecord

_REDACTED = "[REDACTED]"

_SENSITIVE_KEY_SUBSTRINGS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "pwd",
    "token",
    "authorization",
    "credential",
    "credentials",
    "cookie",
    "session",
    "bearer",
    "private_key",
    "access_key",
    "client_secret",
    "refresh_token",
    "traceback",
    "cause",
)
_SENSITIVE_KEY_MARKERS = tuple(
    re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", marker).lower())
    for marker in _SENSITIVE_KEY_SUBSTRINGS
)
# Assignment names use a structural policy instead of a closed modifier list:
# a deny-list marker may carry arbitrary qualifiers. Only narrowly justified
# exceptions are kept so natural-language prose and genuine count/recipe
# identifiers remain readable without hiding credential-bearing names.
_PROSE_PREFIX_PARTS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "this",
        "that",
        "use",
        "note",
        "see",
        "with",
        "for",
        "from",
        "or",
    }
)
_BENIGN_SUFFIX_PARTS = frozenset({"count", "recipe"})
_BENIGN_SUFFIX_STEMS = frozenset({"token", "cookie"})

# Uppercase acronym runs (``HTTPAPIKey``) fuse several stems into one word;
# split before a known stem when it ends an uppercase run.
_ACRONYM_STEMS = (
    "authorization",
    "credentials",
    "credential",
    "refresh",
    "private",
    "password",
    "traceback",
    "session",
    "access",
    "client",
    "secret",
    "bearer",
    "token",
    "cause",
    "passwd",
    "api",
    "key",
    "auth",
    "pass",
    "pwd",
    "word",
)
_ACRONYM_BOUNDARY_PATTERN = re.compile(
    r"(?<=[A-Z])(?=(?:"
    + "|".join(sorted(_ACRONYM_STEMS, key=len, reverse=True))
    + r")(?![a-z]))"
)

_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_ASSIGNMENT_SEPARATOR_PATTERN = re.compile(r"[:=\uff1a\uff1d]")
_KEY_PREFIX_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|"
    r"gh[pousr]_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})\b"
)

_RESPONSE_METADATA_KEYS = (
    "finish_reason",
    "model_name",
    "system_fingerprint",
    "model_provider",
)
_USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens")


def _assignment_value_span(text: str, start: int) -> tuple[int, int] | None:
    """Return the value span at ``start``, excluding surrounding quotes."""
    if start >= len(text) or text[start].isspace():
        return None
    quote = text[start]
    if quote in "\"'":
        closing = text.find(quote, start + 1)
        newline = text.find("\n", start + 1)
        end = closing if closing >= 0 else len(text)
        if newline >= 0 and newline < end:
            end = newline
        if end <= start + 1:
            return None
        return (start + 1, end)
    end = start
    while end < len(text) and not (text[end].isspace() or text[end] in ",;}"):
        end += 1
    return (start, end) if end > start else None


def _replace_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """Replace merged spans with the redaction marker."""
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    pieces: list[str] = []
    last = 0
    for start, end in merged:
        pieces.append(text[last:start])
        pieces.append(_REDACTED)
        last = end
    pieces.append(text[last:])
    return "".join(pieces)


def _assignment_key_before(text: str, separator_index: int) -> str:
    """Return the identifier-like run immediately before a separator."""
    end = separator_index - 1
    while end >= 0 and text[end].isspace():
        end -= 1
    start = end
    while start >= 0 and (
        text[start].isalnum()
        or unicodedata.combining(text[start]) != 0
        or text[start] in "_.-"
        or (text[start].isspace() and text[start] != "\n")
    ):
        start -= 1
    run = text[start + 1 : end + 1]
    # When the run follows another assignment, a single whitespace-separated
    # word is the actual key; the preceding word belongs to the earlier value.
    if start >= 0 and text[start] in ":=":
        words = re.split(r"\s+", run)
        if len(words) == 2:
            run = words[1]
    return run


def _sensitive_assignment_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for match in _ASSIGNMENT_SEPARATOR_PATTERN.finditer(text):
        lhs = _assignment_key_before(text, match.start())
        if not _is_sensitive_assignment_key(lhs):
            continue
        offset = match.end()
        while offset < len(text) and text[offset] in " \t":
            offset += 1
        span = _assignment_value_span(text, offset)
        if span is None or text[span[0] : span[1]] == _REDACTED:
            continue
        spans.append(span)
    return spans


def _sanitize_string(value: str) -> str:
    result = _BEARER_PATTERN.sub(f"Bearer {_REDACTED}", value)
    # Each pass redacts at least one distinct assignment value, and the
    # marker introduces no new separators, so the original separator count is
    # a sufficient bound. Stop early when a pass makes no change.
    max_passes = len(_ASSIGNMENT_SEPARATOR_PATTERN.findall(result))
    for _ in range(max_passes):
        spans = _sensitive_assignment_spans(result)
        if not spans:
            break
        updated = _replace_spans(result, spans)
        if updated == result:
            break
        result = updated
    return _KEY_PREFIX_PATTERN.sub(_REDACTED, result)


def _sanitize_optional_string(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return _REDACTED
    return _sanitize_string(value)


def _is_sensitive_key(key: str) -> bool:
    normalized = re.sub(
        r"[^a-z0-9]", "", unicodedata.normalize("NFKC", key).lower()
    )
    return any(marker in normalized for marker in _SENSITIVE_KEY_MARKERS)


def _assignment_parts(key: str) -> list[str]:
    """Split a key into normalized parts, including camelCase/acronym boundaries."""
    normalized = unicodedata.normalize("NFKC", key)
    # Decompose accents so combining marks cannot split an ordinary identifier.
    normalized = "".join(
        char
        for char in unicodedata.normalize("NFD", normalized)
        if unicodedata.category(char) != "Mn"
    )
    normalized = unicodedata.normalize("NFKC", normalized)
    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", normalized)
    normalized = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", normalized)
    normalized = _ACRONYM_BOUNDARY_PATTERN.sub(" ", normalized)
    return [
        part for part in re.split(r"[^a-z0-9]+", normalized.lower()) if part
    ]


def _qualifier_parts(
    parts: list[str], boundaries: list[int], position: int, end: int
) -> tuple[list[str], list[str]]:
    """Return the parts before and after a marker span within ``parts``.

    The marker may begin or end inside a part (for example ``tokens`` or
    ``mytokenx``). The leftover characters on either side become qualifiers.
    """
    last = len(parts) - 1
    start_part = min(max(bisect_right(boundaries, position) - 1, 0), last)
    end_part = min(max(bisect_left(boundaries, end) - 1, 0), last)

    prefix = list(parts[:start_part])
    start_remainder = position - boundaries[start_part]
    if start_remainder > 0:
        prefix.append(parts[start_part][:start_remainder])

    suffix = list(parts[end_part + 1 :])
    end_remainder = boundaries[end_part + 1] - end
    if end_remainder > 0:
        suffix.insert(0, parts[end_part][end - boundaries[end_part] :])
    return prefix, suffix


def _is_sensitive_assignment_key(key: str) -> bool:
    """Detect a deny-list marker with arbitrary structural qualifiers."""
    parts = _assignment_parts(key)
    if not parts:
        return False

    boundaries = [0]
    for part in parts:
        boundaries.append(boundaries[-1] + len(part))
    joined = "".join(parts)
    normalized_key = unicodedata.normalize("NFKC", key)
    # Prose exclusion applies only to whitespace-separated language, never to
    # identifiers joined by underscore, hyphen, or dot.
    prose_style = any(char.isspace() for char in normalized_key) and not any(
        char in "_.-" for char in normalized_key
    )

    for marker in _SENSITIVE_KEY_MARKERS:
        position = joined.find(marker)
        while position >= 0:
            end = position + len(marker)
            prefix, suffix = _qualifier_parts(parts, boundaries, position, end)
            # In natural-language text the sensitive name must be the final
            # phrase; otherwise a preceding assignment's value could be
            # mistaken for the key of the next assignment.
            prose_hit = prose_style and any(
                part in _PROSE_PREFIX_PARTS for part in prefix
            )
            benign_hit = marker in _BENIGN_SUFFIX_STEMS and any(
                part in _BENIGN_SUFFIX_PARTS for part in suffix
            )
            if not prose_hit and not benign_hit:
                return True
            position = joined.find(marker, position + 1)
    return False


def _sanitize_value(value: Any) -> Any:
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, str):
        return _sanitize_string(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else _REDACTED
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        invalid_key_counts: dict[str, int] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                type_name = type(key).__name__
                index = invalid_key_counts.get(type_name, 0)
                marker = f"__invalid_key_{type_name}_{index}__"
                while marker in result:
                    index += 1
                    marker = f"__invalid_key_{type_name}_{index}__"
                invalid_key_counts[type_name] = index + 1
                result[marker] = _sanitize_value(item)
            elif _is_sensitive_key(key):
                result[key] = _REDACTED
            else:
                result[key] = _sanitize_value(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item) for item in value]
    return {"__unserializable__": type(value).__name__}


def _is_json_value(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, Mapping):
        return all(
            isinstance(key, str) and _is_json_value(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return all(_is_json_value(item) for item in value)
    return False


def _finite_number(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return _REDACTED
    return value


def _serialize_usage(usage: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if usage is None:
        return None
    if not isinstance(usage, Mapping):
        return {}
    result: dict[str, Any] = {}
    for key in _USAGE_KEYS:
        value = usage.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            result[key] = _finite_number(value)
    return result


def _serialize_effective_config(config: Any) -> dict[str, Any]:
    return {
        "api_key_env": _sanitize_string(config.api_key_env),
        "timeout_seconds": _finite_number(config.timeout_seconds),
        "temperature": (
            None if config.temperature is None else _finite_number(config.temperature)
        ),
    }


def _serialize_tool_call(call: Any) -> dict[str, Any]:
    return {
        "name": _sanitize_optional_string(call.name),
        "args": _sanitize_value(call.args),
        "id": _sanitize_optional_string(call.id),
        "error": _sanitize_optional_string(call.error),
    }


def _serialize_response_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in _RESPONSE_METADATA_KEYS:
        if key in metadata:
            result[key] = _sanitize_value(metadata[key])
    return result


def _serialize_response(response: Any | None) -> dict[str, Any] | None:
    if response is None:
        return None
    return {
        "content": _sanitize_string(response.content),
        "tool_calls": [_serialize_tool_call(call) for call in response.tool_calls],
        "invalid_tool_calls": [
            _serialize_tool_call(call) for call in response.invalid_tool_calls
        ],
        "metadata": _serialize_response_metadata(response.metadata),
    }


def _serialize_structured(structured: Any | None) -> dict[str, Any] | None:
    if structured is None:
        return None
    return {
        "status": structured.status.value,
        "value": None if structured.value is None else _sanitize_value(structured.value),
        "error": _sanitize_optional_string(structured.error),
        "reason": _sanitize_optional_string(structured.reason),
    }


def _serialize_error(error: Any | None) -> dict[str, Any] | None:
    if error is None:
        return None
    return {
        "category": error.category,
        "message": _sanitize_string(error.message),
        "exception_type": _sanitize_string(error.exception_type),
        "status_code": error.status_code,
        "retryable": error.retryable,
        "metadata": _sanitize_value(error.metadata),
    }


def record_to_json_dict(record: ExecutionRecord) -> dict[str, Any]:
    """Return an allowlisted, sanitized JSON-safe projection of a record."""
    if not isinstance(record, ExecutionRecord):
        raise ValueError("record must be an ExecutionRecord")

    return {
        "schema_version": record.schema_version,
        "run_id": _sanitize_string(record.run_id),
        "execution_id": _sanitize_string(record.execution_id),
        "dataset_id": _sanitize_string(record.dataset_id),
        "dataset_version": record.dataset_version,
        "case_id": _sanitize_string(record.case_id),
        "category": _sanitize_string(record.category),
        "repetition_index": record.repetition_index,
        "provider": record.provider.value,
        "model_id": _sanitize_string(record.model_id),
        "status": record.status.value,
        "attempts": record.attempts,
        "retried": record.retried,
        "timestamp": record.timestamp,
        "latency_seconds": _finite_number(record.latency_seconds),
        "usage": _serialize_usage(record.usage),
        "effective_config": _serialize_effective_config(record.effective_config),
        "config_fingerprint": _sanitize_string(record.config_fingerprint),
        "response": _serialize_response(record.response),
        "structured": _serialize_structured(record.structured),
        "error": _serialize_error(record.error),
    }


def canonical_json_text(payload: Mapping[str, Any]) -> str:
    """Return deterministic JSON text with exactly one trailing newline."""
    if not isinstance(payload, Mapping):
        raise ValueError("payload must be a mapping")
    if not _is_json_value(payload):
        raise ValueError("payload is not JSON-compatible")
    return (
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )


def record_to_json_text(record: ExecutionRecord) -> str:
    """Return canonical JSON text for one execution record."""
    return canonical_json_text(record_to_json_dict(record))
