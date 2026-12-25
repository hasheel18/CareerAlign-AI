"""Provider-neutral embedding generator built around an injected encoder.

No embedding model, revision, weights, or backend library is selected by this
module. Callers supply an explicit ``EmbeddingIdentity`` and an encoder
callable, so production model selection can be decided separately in Phase 7
using the Phase 3 evaluation evidence.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

import numpy as np

from backend.schemas.ingestion import EmbeddingIdentity

from .config import EmbeddingConfig
from .errors import EmbeddingFailedError
from .ports import EmbeddingGenerator, EmbeddingRole

ROLES: tuple[EmbeddingRole, ...] = ("document", "query")
Encoder = Callable[[Sequence[str]], np.ndarray]
TextFormatter = Callable[[str, EmbeddingRole], str]

__all__ = ["ROLES", "InjectedEmbeddingGenerator", "build_embedding_generator"]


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
        self._identity = identity
        self._encoder = encoder
        self._config = settings
        self._formatter = formatter

    @property
    def identity(self) -> EmbeddingIdentity:
        """Return the caller-supplied embedding identity."""
        return self._identity

    def embed(self, texts: Sequence[str], *, role: EmbeddingRole) -> np.ndarray:
        """Return a read-only 2-D float64 array with one vector per input."""
        if role not in ROLES:
            raise EmbeddingFailedError()
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise EmbeddingFailedError()
        values = tuple(texts)
        if not values or any(not isinstance(text, str) or not text.strip() for text in values):
            raise EmbeddingFailedError()

        try:
            prepared = (
                tuple(self._formatter(text, role) for text in values)
                if self._formatter is not None
                else values
            )
        except Exception as exc:
            raise EmbeddingFailedError() from exc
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
        vectors.setflags(write=False)
        return vectors


def build_embedding_generator(
    identity: EmbeddingIdentity,
    encoder: Encoder,
    *,
    config: EmbeddingConfig | None = None,
    formatter: TextFormatter | None = None,
) -> EmbeddingGenerator:
    """Build a provider-neutral ``EmbeddingGenerator`` around ``encoder``."""
    return InjectedEmbeddingGenerator(identity, encoder, config=config, formatter=formatter)
