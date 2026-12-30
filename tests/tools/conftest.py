"""Synthetic builders for Phase 8 tool foundation tests.

All fixtures are built in memory from synthetic strings and deterministic
doubles. No real candidate data, model weights, network calls, or persisted
artifacts are used.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from langchain_core.tools import BaseTool  # noqa: E402

from backend.schemas.tools import ToolErrorCode, ToolPayload  # noqa: E402
from backend.tools.config import ToolLimits  # noqa: E402
from backend.tools.execution import build_structured_tool  # noqa: E402

TOOL_NAME = "synthetic_lookup"
SCOPE_TOKEN = "scope-" + "d" * 32
SENSITIVE_MARKER = "SENSITIVE_CV_MARKER_12345"
INTERNAL_MARKER = "INTERNAL_CV_EVIDENCE_SECRET_98765"


class EchoArgs(BaseModel):
    """Synthetic LLM-visible tool arguments."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(min_length=1, max_length=100_000)


class EchoPayload(ToolPayload):
    """Synthetic success payload demonstrating explicit LLM redaction.

    The full text remains available in the local artifact, while the
    LLM-facing projection exposes only its length.
    """

    text: str

    def as_llm_dict(self) -> dict[str, Any]:
        """Return a redacted projection containing no source text."""
        return {"length": len(self.text)}


def echo_invoke(args: EchoArgs) -> EchoPayload:
    """Return a synthetic payload carrying the validated query text."""
    return EchoPayload(text=f"local:{args.query}")


class LargePayload(ToolPayload):
    """Synthetic payload whose LLM projection is intentionally oversized."""

    text: str

    def as_llm_dict(self) -> dict[str, Any]:
        """Return the full text to exercise the common content limit."""
        return {"text": self.text}


def large_echo_invoke(args: EchoArgs) -> LargePayload:
    """Return an oversized LLM-visible payload for limit checks."""
    return LargePayload(text="x" * 40_000)


def failing_invoke(args: EchoArgs) -> EchoPayload:
    """Raise an unexpected exception carrying a sensitive marker."""
    raise RuntimeError(f"{SENSITIVE_MARKER} {SCOPE_TOKEN}")


ToolFactory = Callable[[Callable[[Any], ToolPayload], ToolLimits], BaseTool]


@dataclass(frozen=True)
class ToolSpec:
    """Everything needed to run the reusable tool conformance suite."""

    tool: BaseTool
    build_tool: ToolFactory
    limits: ToolLimits
    sensitive_args: dict[str, Any]
    invalid_args: dict[str, Any]
    sensitive_marker: str = SENSITIVE_MARKER
    scope_token: str = SCOPE_TOKEN
    internal_marker: str = INTERNAL_MARKER
    failure_invoke: Callable[[Any], ToolPayload] = failing_invoke
    expected_failure_code: ToolErrorCode = ToolErrorCode.INTERNAL_ERROR


def make_tool(
    *,
    name: str = TOOL_NAME,
    description: str = "Synthetic lookup tool for contract checks.",
    args_schema: type[BaseModel] = EchoArgs,
    invoke: Callable[[Any], ToolPayload] = echo_invoke,
    limits: ToolLimits | None = None,
) -> BaseTool:
    """Build a synthetic StructuredTool through the common execution boundary."""
    return build_structured_tool(
        name=name,
        description=description,
        args_schema=args_schema,
        invoke=invoke,
        limits=limits,
    )


def make_spec(
    *,
    invoke: Callable[[Any], ToolPayload] = echo_invoke,
    limits: ToolLimits | None = None,
) -> ToolSpec:
    """Build a synthetic conformance specification."""
    effective_limits = ToolLimits() if limits is None else limits
    return ToolSpec(
        tool=make_tool(invoke=invoke, limits=effective_limits),
        build_tool=lambda fn, tool_limits: make_tool(invoke=fn, limits=tool_limits),
        limits=effective_limits,
        sensitive_args={"query": f"{SENSITIVE_MARKER} {SCOPE_TOKEN} {INTERNAL_MARKER}"},
        invalid_args={
            "query": {"sensitive": f"{SENSITIVE_MARKER} {SCOPE_TOKEN} {INTERNAL_MARKER}"}
        },
    )


__all__ = [
    "SCOPE_TOKEN",
    "SENSITIVE_MARKER",
    "TOOL_NAME",
    "EchoArgs",
    "EchoPayload",
    "INTERNAL_MARKER",
    "LargePayload",
    "ToolSpec",
    "echo_invoke",
    "failing_invoke",
    "large_echo_invoke",
    "make_spec",
    "make_tool",
]
