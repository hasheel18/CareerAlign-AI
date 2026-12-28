"""Provider-neutral embedding generator built around an injected encoder.

No embedding model, revision, weights, or backend library is selected by this
module. Callers supply an explicit ``EmbeddingIdentity`` and an encoder
callable, so production model selection can be decided separately in Phase 7
using the Phase 3 evaluation evidence.

A declarative ``EmbeddingProfileConfig`` may be supplied in place of a raw
callable formatter. It is the single source of truth for role prefixes, L2
normalization, and similarity metric, and is reused to construct the Group 1
``EmbeddingProfile``. ``max_tokens`` is declarative only: this module performs
no tokenization, truncation, or runtime token-limit enforcement.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.schemas.ingestion import EmbeddingIdentity
from backend.schemas.retrieval import (
    EmbeddingFormatSpec,
    EmbeddingProfile,
    SimilarityMetric,
)

from .config import EmbeddingConfig
from .errors import EmbeddingFailedError
from .ports import EmbeddingGenerator, EmbeddingRole

ROLES: tuple[EmbeddingRole, ...] = ("document", "query")
Encoder = Callable[[Sequence[str]], np.ndarray]
TextFormatter = Callable[[str, EmbeddingRole], str]

__all__ = [
    "ROLES",
    "EmbeddingProfileConfig",
    "InjectedEmbeddingGenerator",
    "build_embedding_generator",
]


@dataclass(frozen=True)
class EmbeddingProfileConfig:
    """Declarative embedding configuration shared by ``embed()`` and ``profile``.

    ``l2_normalized`` and ``metric`` may be ``None`` to declare unknown values;
    the resulting ``EmbeddingProfile`` is then incomplete and fails closed
    during Group 1 compatibility validation. ``formatting.max_tokens`` is
    declarative metadata only and is not enforced here.
    """

    formatting: EmbeddingFormatSpec
    l2_normalized: bool | None = None
    metric: SimilarityMetric | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.formatting, EmbeddingFormatSpec):
            raise ValueError("formatting must be an EmbeddingFormatSpec")
        if self.l2_normalized is not None and not isinstance(self.l2_normalized, bool):
            raise ValueError("l2_normalized must be a bool or None")
        if self.metric is not None and not isinstance(self.metric, SimilarityMetric):
            raise ValueError("metric must be a SimilarityMetric or None")
        if (
            self.metric == SimilarityMetric.DOT_NORMALIZED
            and self.l2_normalized is not True
        ):
            raise ValueError("DOT_NORMALIZED requires l2_normalized=True")

    @property
    def is_complete(self) -> bool:
        """Return whether normalization and metric are both explicitly declared."""
        return self.l2_normalized is not None and self.metric is not None

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description of the declared configuration."""
        return {
            "formatting": self.formatting.as_dict(),
            "l2_normalized": self.l2_normalized,
            "metric": None if self.metric is None else self.metric.value,
        }


def _batches(texts: tuple[str, ...], config: EmbeddingConfig) -> Iterator[tuple[str, ...]]:
    batch: list[str] = []
    chars = 0
    for text in texts:
        if batch and (
            len(batch) >= config.batch_size or chars + len(text) > config.max_batch_chars
        ):
            yield tuple(batch)
            batch = [text]
            chars = len(text)
        else:
            batch.append(text)
            chars += len(text)
    if batch:
        yield tuple(batch)


class InjectedEmbeddingGenerator:
    """Validate and batch calls to a caller-supplied encoder."""

    def __init__(
        self,
        identity: EmbeddingIdentity,
        encoder: Encoder,
        *,
        config: EmbeddingConfig | None = None,
        formatter: TextFormatter | None = None,
        profile_config: EmbeddingProfileConfig | None = None,
    ) -> None:
        if not isinstance(identity, EmbeddingIdentity):
            raise TypeError("identity must be an EmbeddingIdentity")
        if not callable(encoder):
            raise TypeError("encoder must be callable")
        settings = EmbeddingConfig() if config is None else config
        if not isinstance(settings, EmbeddingConfig):
            raise TypeError("config must be an EmbeddingConfig")
        if formatter is not None and not callable(formatter):
            raise TypeError("formatter must be callable or None")
        if profile_config is not None and not isinstance(
            profile_config, EmbeddingProfileConfig
        ):
            raise TypeError("profile_config must be an EmbeddingProfileConfig or None")
        if formatter is not None and profile_config is not None:
            raise ValueError("formatter and profile_config are mutually exclusive")
        self._identity = identity
        self._encoder = encoder
        self._config = settings
        self._formatter = formatter
        self._profile_config = profile_config

    @property
    def identity(self) -> EmbeddingIdentity:
        """Return the caller-supplied embedding identity."""
        return self._identity

    @property
    def profile(self) -> EmbeddingProfile:
        """Return the declarative profile derived from the stored configuration.

        Legacy callable-formatter and unconfigured generators return an
        incomplete profile so compatibility validation fails closed.
        """
        declared = self._profile_config
        return EmbeddingProfile(
            embedding=self._identity,
            formatting=None if declared is None else declared.formatting,
            l2_normalized=None if declared is None else declared.l2_normalized,
            metric=None if declared is None else declared.metric,
        )

    def _prepare(self, values: tuple[str, ...], role: EmbeddingRole) -> tuple[str, ...]:
        declared = self._profile_config
        if declared is not None:
            prefix = (
                declared.formatting.query_prefix
                if role == "query"
                else declared.formatting.document_prefix
            )
            return tuple(prefix + text for text in values)
        if self._formatter is not None:
            try:
                return tuple(self._formatter(text, role) for text in values)
            except Exception as exc:
                raise EmbeddingFailedError() from exc
        return values

    def embed(self, texts: Sequence[str], *, role: EmbeddingRole) -> np.ndarray:
        """Return a read-only 2-D float64 array with one vector per input."""
        if role not in ROLES:
            raise EmbeddingFailedError()
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise EmbeddingFailedError()
        values = tuple(texts)
        if not values or any(not isinstance(text, str) or not text.strip() for text in values):
            raise EmbeddingFailedError()

        prepared = self._prepare(values, role)
        if any(not isinstance(text, str) or not text.strip() for text in prepared):
            raise EmbeddingFailedError()

        rows: list[np.ndarray] = []
        try:
            for batch in _batches(prepared, self._config):
                raw = self._encoder(batch)
                if not isinstance(raw, np.ndarray) or raw.ndim != 2:
                    raise EmbeddingFailedError()
                if raw.shape[0] != len(batch) or raw.shape[1] != self._identity.dimension:
                    raise EmbeddingFailedError()
                if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
                    raise EmbeddingFailedError()
                matrix = np.array(raw, dtype=np.float64, copy=True, order="C")
                if not np.all(np.isfinite(matrix)):
                    raise EmbeddingFailedError()
                rows.append(matrix)
        except EmbeddingFailedError:
            raise
        except Exception as exc:
            raise EmbeddingFailedError() from exc

        vectors = np.vstack(rows) if len(rows) > 1 else rows[0]
        declared = self._profile_config
        if declared is not None and declared.l2_normalized is True:
            try:
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                if not np.all(np.isfinite(norms)) or np.any(norms == 0):
                    raise EmbeddingFailedError()
                vectors = vectors / norms
                if not np.all(np.isfinite(vectors)):
                    raise EmbeddingFailedError()
            except EmbeddingFailedError:
                raise
            except Exception as exc:
                raise EmbeddingFailedError() from exc
        vectors.setflags(write=False)
        return vectors


def build_embedding_generator(
    identity: EmbeddingIdentity,
    encoder: Encoder,
    *,
    config: EmbeddingConfig | None = None,
    formatter: TextFormatter | None = None,
    profile_config: EmbeddingProfileConfig | None = None,
) -> InjectedEmbeddingGenerator:
    """Build a provider-neutral ``EmbeddingGenerator`` around ``encoder``."""
    return InjectedEmbeddingGenerator(
        identity,
        encoder,
        config=config,
        formatter=formatter,
        profile_config=profile_config,
    )
