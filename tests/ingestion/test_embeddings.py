"""Provider-neutral embedding integration tests with an injected encoder."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import pytest

from backend.ingestion.config import EmbeddingConfig
from backend.ingestion.embeddings import build_embedding_generator
from backend.ingestion.errors import EmbeddingFailedError
from backend.ingestion.ports import EmbeddingGenerator
from backend.schemas.ingestion import EmbeddingIdentity

IDENTITY = EmbeddingIdentity("injected-encoder", "rev-1", 4)


class RecordingEncoder:
    """Deterministic encoder double with no model loading."""

    def __init__(self, *, dimension: int = 4, fail: bool = False, override=None) -> None:
        self.batches: list[tuple[str, ...]] = []
        self._dimension = dimension
        self._fail = fail
        self._override = override

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        self.batches.append(tuple(texts))
        if self._fail:
            raise RuntimeError("secret document text in encoder exception")
        if self._override is not None:
            return self._override
        rows = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            rows.append([digest[i % len(digest)] / 255.0 for i in range(self._dimension)])
        return np.asarray(rows, dtype=np.float32)


def test_generator_applies_role_formatter_and_returns_read_only_vectors() -> None:
    encoder = RecordingEncoder()
    generator = build_embedding_generator(
        IDENTITY,
        encoder,
        formatter=lambda text, role: f"{role}: {text}",
    )
    assert isinstance(generator, EmbeddingGenerator)
    assert generator.identity == IDENTITY

    vectors = generator.embed(["alpha", "beta"], role="document")
    assert encoder.batches == [("document: alpha", "document: beta")]
    assert vectors.shape == (2, 4)
    assert vectors.dtype == np.float64
    assert not vectors.flags.writeable
    assert np.all(np.isfinite(vectors))
    generator.embed(["gamma"], role="query")
    assert encoder.batches[-1] == ("query: gamma",)


def test_generator_batches_by_count_and_character_budget() -> None:
    encoder = RecordingEncoder()
    generator = build_embedding_generator(
        IDENTITY,
        encoder,
        config=EmbeddingConfig(batch_size=2, max_batch_chars=12),
    )
    vectors = generator.embed(["aa", "bb", "cc", "dddddddddddd", "ee"], role="document")
    assert vectors.shape == (5, 4)
    assert encoder.batches == [
        ("aa", "bb"),
        ("cc",),
        ("dddddddddddd",),
        ("ee",),
    ]


def test_generator_rejects_invalid_inputs_with_sanitized_errors() -> None:
    generator = build_embedding_generator(IDENTITY, RecordingEncoder())
    with pytest.raises(EmbeddingFailedError):
        generator.embed(["alpha"], role="invalid")  # type: ignore[arg-type]
    with pytest.raises(EmbeddingFailedError):
        generator.embed("alpha", role="document")  # type: ignore[arg-type]
    with pytest.raises(EmbeddingFailedError):
        generator.embed([], role="document")
    with pytest.raises(EmbeddingFailedError):
        generator.embed(["   "], role="document")

    failing_formatter = build_embedding_generator(
        IDENTITY, RecordingEncoder(), formatter=lambda text, role: ""
    )
    with pytest.raises(EmbeddingFailedError):
        failing_formatter.embed(["private CV content"], role="document")


@pytest.mark.parametrize(
    "override",
    [
        np.ones(4),
        np.ones((2, 3)),
        np.ones((1, 4)),
        np.array([[1.0, np.nan, 2.0, 3.0]]),
        np.array([[1.0 + 1j, 2.0, 3.0, 4.0]]),
        np.array([["a", "b", "c", "d"]]),
    ],
)
def test_generator_rejects_invalid_encoder_vectors(override: np.ndarray) -> None:
    generator = build_embedding_generator(IDENTITY, RecordingEncoder(override=override))
    with pytest.raises(EmbeddingFailedError):
        generator.embed(["alpha", "beta"], role="document")


def test_generator_wraps_encoder_exceptions_without_leaking_text() -> None:
    generator = build_embedding_generator(IDENTITY, RecordingEncoder(fail=True))
    with pytest.raises(EmbeddingFailedError) as exc:
        generator.embed(["private CV content"], role="document")
    assert "secret document text" not in str(exc.value)


def test_embedding_config_validation() -> None:
    with pytest.raises(ValueError):
        EmbeddingConfig(batch_size=0)
    with pytest.raises(ValueError):
        EmbeddingConfig(max_batch_chars=-1)
