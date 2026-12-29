"""Deterministic tests for Group 2 declarative embedding profiles.

All tests use injected encoder doubles; no model weights, downloads, network
calls, vector databases, or persistence are involved.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from backend.ingestion.config import EmbeddingConfig
from backend.ingestion.embeddings import (
    EmbeddingProfileConfig,
    InjectedEmbeddingGenerator,
    build_embedding_generator,
)
from backend.ingestion.errors import EmbeddingFailedError
from backend.ingestion.pipeline import DocumentIngestor
from backend.ingestion.ports import EmbeddingGenerator
from backend.rag.ports import EmbeddingProfileProvider
from backend.schemas.ingestion import EmbeddingIdentity
from backend.schemas.retrieval import (
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    EmbeddingProfile,
    SimilarityMetric,
    validate_embedding_compatibility,
)

from conftest import InMemoryChunkSink, StubEmbeddingGenerator, request_for
from backend.schemas.ingestion import DocumentFormat

IDENTITY = EmbeddingIdentity("stub-profile", "rev-1", 4)
FORMAT = EmbeddingFormatSpec(query_prefix="query: ", document_prefix="passage: ", max_tokens=512)
COMPATIBILITY = EmbeddingCompatibility(
    embedding=IDENTITY,
    formatting=FORMAT,
    l2_normalized=True,
    metric=SimilarityMetric.COSINE,
)


class DeterministicEncoder:
    """Injected encoder double producing reproducible non-zero vectors."""

    def __init__(
        self,
        *,
        dimension: int = 4,
        override: np.ndarray | None = None,
        fail: bool = False,
    ) -> None:
        self.batches: list[tuple[str, ...]] = []
        self._dimension = dimension
        self._override = override
        self._fail = fail

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        self.batches.append(tuple(texts))
        if self._fail:
            raise RuntimeError("secret document text in encoder exception")
        if self._override is not None:
            return self._override
        rows = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            rows.append([(digest[i % len(digest)] / 255.0) + 0.01 for i in range(self._dimension)])
        return np.asarray(rows, dtype=np.float32)


def _build(
    encoder: DeterministicEncoder,
    *,
    profile_config: EmbeddingProfileConfig | None = None,
    config: EmbeddingConfig | None = None,
    formatter=None,
) -> InjectedEmbeddingGenerator:
    return build_embedding_generator(
        IDENTITY,
        encoder,
        config=config,
        formatter=formatter,
        profile_config=profile_config,
    )


def test_profile_config_validation_and_metric_consistency() -> None:
    complete = EmbeddingProfileConfig(
        formatting=FORMAT,
        l2_normalized=True,
        metric=SimilarityMetric.DOT_NORMALIZED,
    )
    assert complete.is_complete is True
    assert complete.as_dict() == {
        "formatting": FORMAT.as_dict(),
        "l2_normalized": True,
        "metric": "dot_normalized",
    }
    assert EmbeddingProfileConfig(FORMAT, False, SimilarityMetric.COSINE).is_complete is True
    assert EmbeddingProfileConfig(FORMAT, True, SimilarityMetric.COSINE).is_complete is True

    unknown_metric = EmbeddingProfileConfig(FORMAT, True, None)
    unknown_norm = EmbeddingProfileConfig(FORMAT, None, SimilarityMetric.COSINE)
    assert unknown_metric.is_complete is False
    assert unknown_norm.is_complete is False

    with pytest.raises(ValueError, match="EmbeddingFormatSpec"):
        EmbeddingProfileConfig("not-a-spec")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="l2_normalized"):
        EmbeddingProfileConfig(FORMAT, "yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="metric"):
        EmbeddingProfileConfig(FORMAT, True, "cosine")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="DOT_NORMALIZED"):
        EmbeddingProfileConfig(FORMAT, False, SimilarityMetric.DOT_NORMALIZED)
    with pytest.raises(ValueError, match="DOT_NORMALIZED"):
        EmbeddingProfileConfig(FORMAT, None, SimilarityMetric.DOT_NORMALIZED)


def test_declarative_prefixes_applied_by_role_and_max_tokens_is_declarative_only() -> None:
    encoder = DeterministicEncoder()
    generator = _build(
        encoder,
        profile_config=EmbeddingProfileConfig(FORMAT, True, SimilarityMetric.COSINE),
        config=EmbeddingConfig(batch_size=2),
    )
    vectors = generator.embed(["alpha", "beta"], role="document")
    assert encoder.batches == [("passage: alpha", "passage: beta")]
    assert vectors.shape == (2, 4)

    generator.embed(["gamma"], role="query")
    assert encoder.batches[-1] == ("query: gamma",)

    # max_tokens is declarative only: no tokenization, truncation, or enforcement.
    long_text = "word " * 200
    generator.embed([long_text], role="query")
    assert encoder.batches[-1] == ("query: " + long_text,)


def test_complete_and_incomplete_profile_construction() -> None:
    declared = EmbeddingProfileConfig(FORMAT, True, SimilarityMetric.COSINE)
    generator = _build(DeterministicEncoder(), profile_config=declared)
    assert isinstance(generator.profile, EmbeddingProfile)
    assert generator.profile.is_complete is True
    assert generator.profile.embedding == IDENTITY
    assert generator.profile.formatting == FORMAT
    assert generator.profile.l2_normalized is True
    assert generator.profile.metric == SimilarityMetric.COSINE
    assert validate_embedding_compatibility(COMPATIBILITY, generator.profile) == COMPATIBILITY

    for partial in (
        EmbeddingProfileConfig(FORMAT, None, SimilarityMetric.COSINE),
        EmbeddingProfileConfig(FORMAT, True, None),
    ):
        partial_generator = _build(DeterministicEncoder(), profile_config=partial)
        assert partial_generator.profile.is_complete is False
        with pytest.raises(ValueError, match="incomplete"):
            validate_embedding_compatibility(COMPATIBILITY, partial_generator.profile)

    legacy = _build(
        DeterministicEncoder(), formatter=lambda text, role: f"{role}: {text}"
    )
    assert legacy.profile.is_complete is False
    assert legacy.profile.formatting is None
    assert legacy.profile.l2_normalized is None
    assert legacy.profile.metric is None
    with pytest.raises(ValueError, match="incomplete"):
        validate_embedding_compatibility(COMPATIBILITY, legacy.profile)

    unconfigured = _build(DeterministicEncoder())
    assert unconfigured.profile.is_complete is False


@pytest.mark.parametrize(
    ("field_name", "override"),
    [
        ("model_id", {"embedding": EmbeddingIdentity("other", "rev-1", 4)}),
        ("revision", {"embedding": EmbeddingIdentity("stub-profile", "rev-2", 4)}),
        ("dimension", {"embedding": EmbeddingIdentity("stub-profile", "rev-1", 8)}),
        ("query_prefix", {"formatting": EmbeddingFormatSpec("Q: ", "passage: ", 512)}),
        ("document_prefix", {"formatting": EmbeddingFormatSpec("query: ", "P: ", 512)}),
        ("max_tokens", {"formatting": EmbeddingFormatSpec("query: ", "passage: ", 256)}),
        ("l2_normalized", {"l2_normalized": False}),
        ("metric", {"metric": SimilarityMetric.DOT_NORMALIZED}),
    ],
)
def test_generated_profile_validates_all_eight_group1_fields(
    field_name: str, override: dict[str, object]
) -> None:
    generator = _build(
        DeterministicEncoder(),
        profile_config=EmbeddingProfileConfig(FORMAT, True, SimilarityMetric.COSINE),
    )
    base: dict[str, Any] = {
        "embedding": COMPATIBILITY.embedding,
        "formatting": COMPATIBILITY.formatting,
        "l2_normalized": COMPATIBILITY.l2_normalized,
        "metric": COMPATIBILITY.metric,
    }
    base.update(override)
    expected = EmbeddingCompatibility(**base)
    with pytest.raises(ValueError, match=field_name):
        validate_embedding_compatibility(expected, generator.profile)


def test_l2_normalization_zero_vectors_and_read_only_output() -> None:
    normalized = _build(
        DeterministicEncoder(),
        profile_config=EmbeddingProfileConfig(FORMAT, True, SimilarityMetric.COSINE),
    ).embed(["alpha", "beta"], role="document")
    assert normalized.dtype == np.float64
    assert not normalized.flags.writeable
    assert np.all(np.isfinite(normalized))
    assert np.allclose(np.linalg.norm(normalized, axis=1), 1.0)

    for bad in (np.zeros((1, 4)), np.array([[np.nan, 1.0, 2.0, 3.0]])):
        encoder = DeterministicEncoder(override=bad)
        generator = _build(
            encoder,
            profile_config=EmbeddingProfileConfig(FORMAT, True, SimilarityMetric.COSINE),
        )
        with pytest.raises(EmbeddingFailedError):
            generator.embed(["alpha"], role="document")

    raw_encoder = DeterministicEncoder()
    raw = _build(
        raw_encoder,
        profile_config=EmbeddingProfileConfig(FORMAT, False, SimilarityMetric.COSINE),
    ).embed(["alpha"], role="document")
    expected_raw = np.asarray(
        DeterministicEncoder()(raw_encoder.batches[0]), dtype=np.float64
    )
    assert np.allclose(raw, expected_raw)
    assert not np.allclose(np.linalg.norm(raw, axis=1), 1.0)
    assert not raw.flags.writeable

    unknown_encoder = DeterministicEncoder()
    unknown = _build(
        unknown_encoder,
        profile_config=EmbeddingProfileConfig(FORMAT, None, None),
    ).embed(["alpha"], role="document")
    assert not unknown.flags.writeable
    assert np.all(np.isfinite(unknown))


def test_legacy_formatter_mutual_exclusivity_and_no_callable_inference() -> None:
    encoder = DeterministicEncoder()
    legacy = _build(encoder, formatter=lambda text, role: f"{role}: {text}")
    legacy.embed(["alpha"], role="document")
    assert encoder.batches == [("document: alpha",)]

    # A misleading callable name/attributes must never produce a complete profile.
    def _looks_like_cosine(text: str, role: str) -> str:
        return text

    _looks_like_cosine.l2_normalized = True  # type: ignore[attr-defined]
    _looks_like_cosine.metric = SimilarityMetric.COSINE  # type: ignore[attr-defined]
    misleading = _build(DeterministicEncoder(), formatter=_looks_like_cosine)
    assert misleading.profile.is_complete is False

    declared = EmbeddingProfileConfig(FORMAT, True, SimilarityMetric.COSINE)
    with pytest.raises(ValueError, match="mutually exclusive"):
        _build(DeterministicEncoder(), formatter=lambda text, role: text, profile_config=declared)
    with pytest.raises(TypeError, match="profile_config"):
        _build(DeterministicEncoder(), profile_config="bad")  # type: ignore[arg-type]


def test_runtime_protocol_conformance() -> None:
    generator = _build(
        DeterministicEncoder(),
        profile_config=EmbeddingProfileConfig(FORMAT, True, SimilarityMetric.COSINE),
    )
    assert isinstance(generator, EmbeddingGenerator)
    assert isinstance(generator, EmbeddingProfileProvider)
    legacy = _build(DeterministicEncoder(), formatter=lambda text, role: text)
    assert isinstance(legacy, EmbeddingProfileProvider)
    assert isinstance(StubEmbeddingGenerator(), EmbeddingGenerator)
    assert not isinstance(StubEmbeddingGenerator(), EmbeddingProfileProvider)


class _ProfileAwareSink(InMemoryChunkSink):
    """In-memory sink that reports the generator's embedding identity in receipts."""

    def __init__(self, identity: EmbeddingIdentity) -> None:
        super().__init__()
        self._identity = identity

    def upsert(self, document_id, chunks, vectors, metadata):
        receipt = super().upsert(document_id, chunks, vectors, metadata)
        return replace(receipt, embedding=self._identity)


def test_document_ingestor_integration_with_declared_profile(
    pdf_bytes: bytes, docx_bytes: bytes
) -> None:
    encoder = DeterministicEncoder()
    generator = _build(
        encoder,
        profile_config=EmbeddingProfileConfig(FORMAT, True, SimilarityMetric.DOT_NORMALIZED),
        config=EmbeddingConfig(batch_size=2),
    )
    sink = _ProfileAwareSink(generator.identity)
    ingestor = DocumentIngestor(embedder=generator, sink=sink)

    pdf_result = ingestor.ingest(request_for(pdf_bytes, DocumentFormat.PDF))
    docx_result = ingestor.ingest(request_for(docx_bytes, DocumentFormat.DOCX))
    assert pdf_result.indexed is True
    assert docx_result.indexed is True
    assert pdf_result.embedding == IDENTITY
    assert pdf_result.receipt is not None
    assert pdf_result.receipt.embedding == IDENTITY
    assert all(batch and all(text.startswith("passage: ") for text in batch) for batch in encoder.batches)

    for document_id, (chunks, vectors, metadata) in sink.records.items():
        assert document_id in {pdf_result.document_id, docx_result.document_id}
        assert vectors.shape == (len(chunks), IDENTITY.dimension)
        assert vectors.dtype == np.float64
        assert np.all(np.isfinite(vectors))
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
        assert len(metadata) == len(chunks)

    compatibility = EmbeddingCompatibility(
        embedding=generator.profile.embedding,
        formatting=generator.profile.formatting,
        l2_normalized=generator.profile.l2_normalized,
        metric=generator.profile.metric,
    )
    assert compatibility.is_complete is True
    assert validate_embedding_compatibility(compatibility, generator.profile) == compatibility

    embedded = ingestor.ingest_embedded(request_for(pdf_bytes, DocumentFormat.PDF))
    assert embedded.embedding == IDENTITY
    assert embedded.vectors.dtype == np.float64
    assert not embedded.vectors.flags.writeable
    assert np.allclose(np.linalg.norm(embedded.vectors, axis=1), 1.0)

    query_vectors = generator.embed(["Python API experience"], role="query")
    assert encoder.batches[-1] == ("query: Python API experience",)
    assert np.allclose(np.linalg.norm(query_vectors, axis=1), 1.0)
    assert not query_vectors.flags.writeable
