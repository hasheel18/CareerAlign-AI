"""Provider-neutral structured-output messages, parsing, and validation.

The supported schema subset is deliberately narrower than full JSON Schema:
``properties`` and ``enum`` must be non-empty when present, ``additionalProperties``
accepts only ``false``, and each keyword is valid only for its applicable type.

Reason codes are stable, append-only identifiers used by evaluation records.
Add a new code only with review; never derive one from raw model output.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage

from .adapters.base import ModelAdapter
from .response import AdapterResponse

SUPPORTED_SCHEMA_TYPES = frozenset(
    {"object", "array", "string", "integer", "number", "boolean"}
)
SUPPORTED_SCHEMA_KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "minItems",
        "maxItems",
        "uniqueItems",
    }
)
_PRIMITIVE_TYPES = frozenset({"string", "integer", "number", "boolean"})

REASON_TYPE_MISMATCH = "type_mismatch"
REASON_ENUM_MISMATCH = "enum_mismatch"
REASON_MISSING_REQUIRED = "missing_required"
REASON_ADDITIONAL_PROPERTY = "additional_property"
REASON_TOO_FEW_ITEMS = "too_few_items"
REASON_TOO_MANY_ITEMS = "too_many_items"
REASON_DUPLICATE_ITEMS = "duplicate_items"
REASON_EMPTY_OUTPUT = "empty_output"
REASON_JSON_DECODE = "json_decode"
REASON_ARRAY_ORDER = "array_order"

STABLE_REASON_CODES = frozenset(
    {
        REASON_TYPE_MISMATCH,
        REASON_ENUM_MISMATCH,
        REASON_MISSING_REQUIRED,
        REASON_ADDITIONAL_PROPERTY,
        REASON_TOO_FEW_ITEMS,
        REASON_TOO_MANY_ITEMS,
        REASON_DUPLICATE_ITEMS,
        REASON_EMPTY_OUTPUT,
        REASON_JSON_DECODE,
        REASON_ARRAY_ORDER,
    }
)

_JSON_INSTRUCTION = (
    "Return exactly one JSON value that conforms to the JSON Schema below. "
    "Do not include prose, explanations, or Markdown code fences."
)
_SEMANTIC_KEYS = frozenset({"array_order"})
_ARRAY_ORDERS = frozenset({"ascending_lexicographic"})


class StructuredStatus(str, Enum):
    """Outcome categories for one structured-output execution."""

    VALID = "valid"
    INVALID_JSON = "invalid_json"
    SCHEMA_VIOLATION = "schema_violation"
    MISSING_OUTPUT = "missing_output"


def _text_present(value: Any) -> bool:
    """Return True for a non-blank string."""
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class StructuredResult:
    """Structured-output outcome with the original response preserved."""

    status: StructuredStatus
    response: AdapterResponse
    value: Any | None = None
    error: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        """Reject contradictory status, value, error, and reason combinations."""
        if not isinstance(self.status, StructuredStatus):
            raise ValueError("status must be a StructuredStatus")

        if self.status is StructuredStatus.VALID:
            if self.value is None:
                raise ValueError("VALID result requires a parsed value")
            if self.error is not None or self.reason is not None:
                raise ValueError("VALID result must not carry error or reason")
            return

        if self.value is not None:
            raise ValueError(f"{self.status.name} result must not carry a parsed value")

        if self.status is StructuredStatus.INVALID_JSON:
            if not _text_present(self.error):
                raise ValueError("INVALID_JSON result requires an error")
            if not _text_present(self.reason):
                raise ValueError("INVALID_JSON result requires a reason")
        elif self.status is StructuredStatus.SCHEMA_VIOLATION:
            if not _text_present(self.reason):
                raise ValueError("SCHEMA_VIOLATION result requires a reason")
        elif self.status is StructuredStatus.MISSING_OUTPUT:
            if not _text_present(self.reason):
                raise ValueError("MISSING_OUTPUT result requires a reason")


def _comparison_token(value: Any) -> str:
    """Canonicalize a JSON value for equality with JSON number semantics.

    Booleans are distinct from numbers, ``1`` and ``1.0`` compare equal, and
    object key order is ignored. Nested values use the same rules recursively.
    """
    if isinstance(value, bool):
        return f"boolean:{str(value).lower()}"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return f"number:{repr(value)}"
        number = Decimal(str(value)).normalize()
        if number == 0:
            number = Decimal(0)
        if number == number.to_integral_value():
            return f"number:{number.to_integral_value()}"
        return f"number:{number}"
    if isinstance(value, str):
        return f"string:{json.dumps(value, ensure_ascii=False)}"
    if isinstance(value, Mapping):
        pairs = sorted(
            (_comparison_token(key), _comparison_token(item))
            for key, item in value.items()
        )
        return "object:{" + ",".join(f"{key}:{item}" for key, item in pairs) + "}"
    if isinstance(value, (list, tuple)):
        return "array:[" + ",".join(_comparison_token(item) for item in value) + "]"
    return f"{type(value).__name__}:{json.dumps(value, default=str, sort_keys=True)}"


def _matches_type(value: Any, expected: str) -> bool:
    """Check a Python value against one supported JSON Schema type."""
    if expected == "object":
        return isinstance(value, Mapping)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    if expected == "boolean":
        return isinstance(value, bool)
    return False


def _schema_error(path: str, detail: str) -> ValueError:
    """Build a sanitized schema error without echoing untrusted values."""
    return ValueError(f"{path}: {detail}")


def validate_schema(schema: Any, *, path: str = "schema") -> None:
    """Validate a response schema against the documented supported subset.

    Invalid definitions raise ``ValueError`` with a sanitized message. Schema
    validation is independent of the dataset test module.
    """
    if not isinstance(schema, Mapping):
        raise _schema_error(path, "schema must be a mapping")

    if set(schema) - SUPPORTED_SCHEMA_KEYWORDS:
        raise _schema_error(path, "unsupported keyword(s) present")

    if "type" not in schema:
        raise _schema_error(path, "missing type")
    schema_type = schema["type"]
    if not isinstance(schema_type, str) or schema_type not in SUPPORTED_SCHEMA_TYPES:
        raise _schema_error(path, "unsupported type")

    if schema_type != "object":
        for keyword in ("properties", "required", "additionalProperties"):
            if keyword in schema:
                raise _schema_error(path, f"{keyword} is only valid for objects")

    if schema_type != "array":
        for keyword in ("items", "minItems", "maxItems", "uniqueItems"):
            if keyword in schema:
                raise _schema_error(path, f"{keyword} is only valid for arrays")

    if "properties" in schema:
        properties = schema["properties"]
        if not isinstance(properties, Mapping) or not properties:
            raise _schema_error(path, "properties must be a non-empty mapping")
        for index, (name, spec) in enumerate(properties.items()):
            if not isinstance(name, str) or not name.strip():
                raise _schema_error(path, "property names must be non-empty strings")
            validate_schema(spec, path=f"{path}.properties[{index}]")
    elif "required" in schema:
        raise _schema_error(path, "required requires properties")

    if "required" in schema:
        required = schema["required"]
        if not isinstance(required, list) or not all(
            isinstance(name, str) and name.strip() for name in required
        ):
            raise _schema_error(path, "required must be a list of property names")
        if len(set(required)) != len(required):
            raise _schema_error(path, "required contains duplicate names")
        if not set(required).issubset(schema["properties"]):
            raise _schema_error(path, "required names must be declared properties")

    if "additionalProperties" in schema and schema["additionalProperties"] is not False:
        raise _schema_error(path, "additionalProperties must be false")

    if "items" in schema:
        validate_schema(schema["items"], path=f"{path}.items")

    for keyword in ("minItems", "maxItems"):
        if keyword in schema:
            limit = schema[keyword]
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise _schema_error(path, f"{keyword} must be a non-negative integer")
    if "minItems" in schema and "maxItems" in schema:
        if schema["minItems"] > schema["maxItems"]:
            raise _schema_error(path, "minItems must not exceed maxItems")

    if "uniqueItems" in schema and not isinstance(schema["uniqueItems"], bool):
        raise _schema_error(path, "uniqueItems must be a boolean")

    if "enum" in schema:
        values = schema["enum"]
        if not isinstance(values, list) or not values:
            raise _schema_error(path, "enum must be a non-empty list")
        for item in values:
            try:
                json.dumps(item, allow_nan=False)
            except (TypeError, ValueError):
                raise _schema_error(path, "enum values must be JSON-compatible") from None
        if schema_type in _PRIMITIVE_TYPES:
            for item in values:
                if not _matches_type(item, schema_type):
                    raise _schema_error(
                        path, f"enum values must match type {schema_type}"
                    )


def _validate_value(value: Any, schema: Mapping[str, Any]) -> str | None:
    """Return a stable reason code, or ``None`` when the value is valid."""
    schema_type = schema["type"]

    if not _matches_type(value, schema_type):
        return REASON_TYPE_MISMATCH

    if "enum" in schema:
        allowed = {_comparison_token(item) for item in schema["enum"]}
        if _comparison_token(value) not in allowed:
            return REASON_ENUM_MISMATCH

    if schema_type == "object":
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                return REASON_MISSING_REQUIRED
        for name, item in value.items():
            if name not in properties:
                if schema.get("additionalProperties") is False:
                    return REASON_ADDITIONAL_PROPERTY
                continue
            reason = _validate_value(item, properties[name])
            if reason is not None:
                return reason
        return None

    if schema_type == "array":
        if "minItems" in schema and len(value) < schema["minItems"]:
            return REASON_TOO_FEW_ITEMS
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            return REASON_TOO_MANY_ITEMS
        if schema.get("uniqueItems") is True:
            seen: set[str] = set()
            for item in value:
                token = _comparison_token(item)
                if token in seen:
                    return REASON_DUPLICATE_ITEMS
                seen.add(token)
        item_schema = schema.get("items")
        if item_schema is not None:
            for item in value:
                reason = _validate_value(item, item_schema)
                if reason is not None:
                    return reason
        return None

    return None


def validate_structured_value(value: Any, schema: Mapping[str, Any]) -> str | None:
    """Validate a parsed JSON value and return a stable reason code if invalid.

    The public function validates the schema first. Parsing code in this module
    can validate the schema once before invocation and then reuse the private
    ``_validate_value`` helper directly.
    """
    validate_schema(schema)
    return _validate_value(value, schema)


def _build_structured_messages(
    prompt: str,
    schema: Mapping[str, Any],
) -> list[BaseMessage]:
    """Build messages assuming the schema has already been validated."""
    schema_text = json.dumps(
        schema,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    content = f"{prompt}\n\n{_JSON_INSTRUCTION}\n\n{schema_text}"
    return [HumanMessage(content=content)]


def build_structured_messages(
    prompt: str,
    schema: Mapping[str, Any],
) -> list[BaseMessage]:
    """Build one provider-neutral prompt message for a structured task."""
    validate_schema(schema)
    return _build_structured_messages(prompt, schema)


def _reject_json_constant(value: str) -> Any:
    """Reject non-standard JSON constants such as NaN and Infinity."""
    raise ValueError(f"non-standard JSON constant: {value}")


def _decode_error_message(exc: ValueError) -> str:
    """Return a sanitized parsing error without echoing model output."""
    if isinstance(exc, json.JSONDecodeError):
        return f"{exc.msg} at line {exc.lineno} column {exc.colno}"
    return str(exc)


def _validate_constraint_shape(constraints: Any) -> None:
    """Validate semantic-constraint keys and supported values."""
    if not isinstance(constraints, Mapping):
        raise ValueError("semantic_constraints must be a mapping")

    unsupported = set(constraints) - _SEMANTIC_KEYS
    if unsupported:
        raise ValueError("unsupported semantic constraint(s) present")

    if "array_order" in constraints:
        order = constraints["array_order"]
        if not isinstance(order, str) or order not in _ARRAY_ORDERS:
            raise ValueError("unsupported array_order value")


def _check_array_order(value: Any, constraints: Mapping[str, Any]) -> str | None:
    """Check case-sensitive ascending lexicographic order for string arrays."""
    if "array_order" not in constraints:
        return None
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return REASON_ARRAY_ORDER
    try:
        return None if value == sorted(value) else REASON_ARRAY_ORDER
    except TypeError:
        return REASON_ARRAY_ORDER


def _parse_structured_response(
    response: AdapterResponse,
    schema: Mapping[str, Any],
    semantic_constraints: Mapping[str, Any] | None = None,
) -> StructuredResult:
    """Parse a response assuming schema and constraint shape are validated."""
    content = response.content
    if not isinstance(content, str) or not content.strip():
        return StructuredResult(
            status=StructuredStatus.MISSING_OUTPUT,
            response=response,
            error="empty output",
            reason=REASON_EMPTY_OUTPUT,
        )

    try:
        value = json.loads(content, parse_constant=_reject_json_constant)
    except ValueError as exc:
        return StructuredResult(
            status=StructuredStatus.INVALID_JSON,
            response=response,
            error=_decode_error_message(exc),
            reason=REASON_JSON_DECODE,
        )

    reason = _validate_value(value, schema)
    if reason is not None:
        return StructuredResult(
            status=StructuredStatus.SCHEMA_VIOLATION,
            response=response,
            reason=reason,
        )

    if semantic_constraints is not None:
        semantic_reason = _check_array_order(value, semantic_constraints)
        if semantic_reason is not None:
            return StructuredResult(
                status=StructuredStatus.SCHEMA_VIOLATION,
                response=response,
                reason=semantic_reason,
            )

    return StructuredResult(
        status=StructuredStatus.VALID,
        response=response,
        value=value,
    )


def parse_structured_response(
    response: AdapterResponse,
    schema: Mapping[str, Any],
    semantic_constraints: Mapping[str, Any] | None = None,
) -> StructuredResult:
    """Parse and validate one normalized response without invoking a model."""
    validate_schema(schema)
    if semantic_constraints is not None:
        _validate_constraint_shape(semantic_constraints)
    return _parse_structured_response(response, schema, semantic_constraints)


def invoke_structured(
    adapter: ModelAdapter,
    prompt: str,
    schema: Mapping[str, Any],
    semantic_constraints: Mapping[str, Any] | None = None,
) -> StructuredResult:
    """Invoke one adapter with a neutral JSON prompt and parse its response."""
    validate_schema(schema)
    if semantic_constraints is not None:
        _validate_constraint_shape(semantic_constraints)

    messages = _build_structured_messages(prompt, schema)
    response = adapter.invoke(messages)
    return _parse_structured_response(response, schema, semantic_constraints)
