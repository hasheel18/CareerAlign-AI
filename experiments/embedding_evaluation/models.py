"""Provider-neutral configuration and interface for embedding evaluation models.

This module deliberately imports no model backend at import time. Loading a
real model is explicit and lazy so that configuration and the interface can be
tested without weights or network access. Verified model revisions are not
invented here: a revision must be supplied explicitly before a real load.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

Role = Literal["query", "passage"]
ROLES: tuple[Role, ...] = ("query", "passage")
TextFormatter = Callable[[str, Role], str]

__all__ = [
    "CANDIDATE_MODELS",
    "ROLES",
    "CpuExecutionConfig",
    "EmbeddingModel",
    "ModelCandidate",
    "Role",
    "SentenceTransformerEmbeddingModel",
    "TextFormatter",
    "get_candidate",
    "load_model",
    "require_resolved_revision",
    "with_resolved_revision",
]


def _require_identifier(value: Any, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")


def _validate_revision(value: Any) -> None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError("revision must be a non-empty string or None")


@dataclass(frozen=True)
class CpuExecutionConfig:
    """CPU-only execution settings shared by every benchmarked model."""

    device: Literal["cpu"] = "cpu"
    threads: int | None = None

    def __post_init__(self) -> None:
        if self.device != "cpu":
            raise ValueError("only CPU execution is supported")
        if self.threads is not None and (
            isinstance(self.threads, bool)
            or not isinstance(self.threads, int)
            or self.threads < 1
        ):
            raise ValueError("threads must be None or a positive integer")


@dataclass(frozen=True)
class ModelCandidate:
    """Identity of one embedding model candidate under evaluation.

    ``revision`` starts unresolved. It is updated only when a verified revision
    has been supplied explicitly, so results can record exactly what was loaded.
    """

    candidate_id: str
    model_id: str
    revision: str | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.candidate_id, "candidate_id")
        _require_identifier(self.model_id, "model_id")
        _validate_revision(self.revision)

    @property
    def is_revision_resolved(self) -> bool:
        """Whether an explicit revision has been recorded for this candidate."""
        return self.revision is not None


# The three approved Phase 3B candidates. No revision hashes are asserted.
CANDIDATE_MODELS: tuple[ModelCandidate, ...] = (
    ModelCandidate(
        candidate_id="all-minilm-l6-v2",
        model_id="sentence-transformers/all-MiniLM-L6-v2",
    ),
    ModelCandidate(
        candidate_id="e5-small-v2",
        model_id="intfloat/e5-small-v2",
    ),
    ModelCandidate(
        candidate_id="bge-small-en-v1.5",
        model_id="BAAI/bge-small-en-v1.5",
    ),
)


def get_candidate(candidate_id: str) -> ModelCandidate:
    """Return the approved candidate with the given stable identifier."""
    for candidate in CANDIDATE_MODELS:
        if candidate.candidate_id == candidate_id:
            return candidate
    raise KeyError(f"unknown candidate_id: {candidate_id}")


def with_resolved_revision(candidate: ModelCandidate, revision: str) -> ModelCandidate:
    """Return a copy of ``candidate`` with an explicitly supplied revision."""
    if not isinstance(candidate, ModelCandidate):
        raise TypeError("candidate must be a ModelCandidate")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("revision must be a non-empty string")
    return replace(candidate, revision=revision)


def require_resolved_revision(candidate: ModelCandidate) -> str:
    """Return the recorded revision or refuse an unresolved configuration."""
    if not isinstance(candidate, ModelCandidate):
        raise TypeError("candidate must be a ModelCandidate")
    if not candidate.is_revision_resolved:
        raise ValueError(
            f"revision for {candidate.model_id} is unresolved; "
            "supply a verified revision before loading"
        )
    return candidate.revision  # type: ignore[return-value]


@runtime_checkable
class EmbeddingModel(Protocol):
    """Minimal, provider-neutral embedding interface used by later groups."""

    @property
    def candidate(self) -> ModelCandidate:
        """Identity and recorded revision of the loaded candidate."""
        ...

    @property
    def execution(self) -> CpuExecutionConfig:
        """CPU execution settings used for encoding."""
        ...

    def encode(self, texts: Sequence[str], *, role: Role) -> np.ndarray:
        """Return one embedding vector per input text for the given role."""
        ...


def _identity_formatter(text: str, role: Role) -> str:
    """Pass text through unchanged; model-specific prefixes belong to Group 2."""
    return text


def _validated_texts(texts: Sequence[str]) -> tuple[str, ...]:
    if isinstance(texts, (str, bytes)):
        raise TypeError("texts must be a sequence of strings, not a single string")
    try:
        values = tuple(texts)
    except TypeError as exc:
        raise TypeError("texts must be a sequence of strings") from exc
    if not values:
        raise ValueError("texts must not be empty")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("every text must be a non-empty string")
    return values


class SentenceTransformerEmbeddingModel:
    """Adapter exposing a loaded sentence-transformers backend neutrally."""

    def __init__(
        self,
        candidate: ModelCandidate,
        backend: Any,
        execution: CpuExecutionConfig,
        formatter: TextFormatter | None = None,
    ) -> None:
        if not isinstance(candidate, ModelCandidate):
            raise TypeError("candidate must be a ModelCandidate")
        if not isinstance(execution, CpuExecutionConfig):
            raise TypeError("execution must be a CpuExecutionConfig")
        selected = formatter if formatter is not None else _identity_formatter
        if not callable(selected):
            raise TypeError("formatter must be callable")
        self._candidate = candidate
        self._backend = backend
        self._execution = execution
        self._formatter = selected

    @property
    def candidate(self) -> ModelCandidate:
        return self._candidate

    @property
    def execution(self) -> CpuExecutionConfig:
        return self._execution

    def encode(self, texts: Sequence[str], *, role: Role) -> np.ndarray:
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {role!r}")
        prepared = [self._formatter(text, role) for text in _validated_texts(texts)]
        if any(not isinstance(text, str) or not text.strip() for text in prepared):
            raise ValueError("formatter produced an invalid input text")
        result = self._backend.encode(
            prepared,
            convert_to_numpy=True,
            device=self._execution.device,
        )
        vectors = np.asarray(result)
        if vectors.ndim != 2 or vectors.shape[0] != len(prepared):
            raise ValueError("backend must return one vector per input text")
        if not np.issubdtype(vectors.dtype, np.number) or not np.all(np.isfinite(vectors)):
            raise ValueError("backend returned non-numeric or non-finite embeddings")
        return vectors


def load_model(
    candidate: ModelCandidate,
    *,
    execution: CpuExecutionConfig | None = None,
    formatter: TextFormatter | None = None,
) -> SentenceTransformerEmbeddingModel:
    """Load a resolved candidate explicitly, with CPU-only backend settings.

    Backend imports happen inside this function, never at module import time.
    This call is the only place in the interface that can fetch model weights;
    tests must use a stub backend instead of calling it with real candidates.
    """
    if not isinstance(candidate, ModelCandidate):
        raise TypeError("candidate must be a ModelCandidate")
    settings = CpuExecutionConfig() if execution is None else execution
    if not isinstance(settings, CpuExecutionConfig):
        raise TypeError("execution must be a CpuExecutionConfig")

    # Refuse unresolved configuration before importing any backend.
    require_resolved_revision(candidate)

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required to load embedding models; "
            "synchronize the uv environment before loading"
        ) from exc

    if settings.threads is not None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "torch is required to configure the CPU thread count"
            ) from exc
        torch.set_num_threads(settings.threads)

    backend = SentenceTransformer(
        candidate.model_id,
        revision=candidate.revision,
        device=settings.device,
    )
    return SentenceTransformerEmbeddingModel(candidate, backend, settings, formatter)
