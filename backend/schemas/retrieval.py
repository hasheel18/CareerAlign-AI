"""Provider-neutral retrieval contracts for CareerAlign AI.

These contracts build on the Phase 6 ingestion contracts (``Chunk``,
``ChunkMetadata``, ``EmbeddingIdentity``, and their identifier patterns) without
modifying ingestion, selecting a model or vector database, or assuming a
physical storage layout. Records are immutable and validate their own
invariants at construction time.

Candidate scope is an opaque, server-owned token. Its issuance, authentication,
and any mapping from ``DocumentRequest.candidate_id`` are deliberately out of
scope for these contracts. Actual candidate isolation requires index-time scope
binding and storage-level enforcement in later groups; this module only makes
unscoped CV and employer queries unrepresentable at the contract boundary.

The employer namespace uses its own opaque server-owned token and is separate
from candidate scopes; job-description namespaces remain reserved placeholders.
No employer or job-description collection or indexing pipeline is implemented
by these contracts.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .ingestion import (
    BLOCK_ID_PATTERN,
    CHUNK_ID_PATTERN,
    DOCUMENT_ID_PATTERN,
    MAX_SECTION_CHARS,
    SHA256_PATTERN,
    Chunk,
    ChunkMetadata,
    EmbeddingIdentity,
    SourceType,
)

RETRIEVAL_SCHEMA_VERSION = 1
MAX_QUERY_CHARS = 2_000
MAX_TOP_K = 50
CANDIDATE_SCOPE_PATTERN = re.compile(r"^scope-[0-9a-f]{32}$")
EMPLOYER_SCOPE_PATTERN = re.compile(r"^employer-[0-9a-f]{32}$")
_UNRESOLVED_REVISIONS = frozenset({"unresolved", "latest", "main", "head"})

__all__ = [
    "CANDIDATE_SCOPE_PATTERN",
    "EMPLOYER_SCOPE_PATTERN",
    "MAX_QUERY_CHARS",
    "MAX_TOP_K",
    "RETRIEVAL_SCHEMA_VERSION",
    "CorpusNamespace",
    "CorpusScope",
    "EmbeddingCompatibility",
    "EmbeddingFormatSpec",
    "EmbeddingProfile",
    "FilterField",
    "MetadataCondition",
    "RetrievalFilter",
    "RetrievalQuery",
    "RetrievalResult",
    "RetrievedEvidence",
    "SimilarityMetric",
    "VectorMatch",
    "validate_embedding_compatibility",
]


class CorpusScope(str, Enum):
    """Namespace classification of a retrieval corpus.

    ``CV`` and ``EMPLOYER`` are implemented retrieval corpora with disjoint,
    server-owned scope tokens. ``JOB_DESCRIPTION`` remains a reserved namespace
    identifier with no evidence pipeline.
    """

    CV = "cv"
    EMPLOYER = "employer"
    JOB_DESCRIPTION = "job_description"


_IMPLEMENTED_CORPORA = frozenset({CorpusScope.CV, CorpusScope.EMPLOYER})


def _has_valid_scope(scope: CorpusNamespace) -> bool:
    """Return whether ``scope`` carries a complete, corpus-appropriate token."""
    if scope.corpus is CorpusScope.CV:
        return (
            scope.employer_scope is None
            and isinstance(scope.candidate_scope, str)
            and CANDIDATE_SCOPE_PATTERN.fullmatch(scope.candidate_scope) is not None
        )
    if scope.corpus is CorpusScope.EMPLOYER:
        return (
            scope.candidate_scope is None
            and isinstance(scope.employer_scope, str)
            and EMPLOYER_SCOPE_PATTERN.fullmatch(scope.employer_scope) is not None
        )
    return False


class SimilarityMetric(str, Enum):
    """Scoring convention declared by a compatibility descriptor."""

    COSINE = "cosine"
    DOT_NORMALIZED = "dot_normalized"


class FilterField(str, Enum):
    """Allow-listed, scalar ``ChunkMetadata`` fields usable in a filter."""

    DOCUMENT_ID = "document_id"
    SOURCE_TYPE = "source_type"
    SECTION = "section"
    CHUNK_INDEX = "chunk_index"


def _require_str(value: Any, label: str, max_length: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if len(value) > max_length:
        raise ValueError(f"{label} exceeds {max_length} characters")
    return value


def _require_no_control_chars(value: str, label: str) -> str:
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{label} must not contain control characters")
    return value


def _require_int(value: Any, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _require_text(value: Any, label: str, max_length: int) -> str:
    text = _require_str(value, label, max_length)
    _require_no_control_chars(text, label)
    if text != text.strip() or "  " in text or "\t" in text:
        raise ValueError(f"{label} must be normalized whitespace")
    return text


@dataclass(frozen=True)
class CorpusNamespace:
    """Server-owned namespace that scopes one retrieval corpus.

    ``candidate_scope`` (``scope-<32 lowercase hex chars>``) scopes CV evidence
    and ``employer_scope`` (``employer-<32 lowercase hex chars>``) scopes
    employer context. Tokens are supplied by the trusted server side of a later
    composition root; these contracts define only their shape and do not issue
    tokens, authenticate callers, map ``candidate_id`` values, or claim runtime
    candidate isolation.
    """

    corpus: CorpusScope
    candidate_scope: str | None = None
    employer_scope: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.corpus, CorpusScope):
            raise ValueError("corpus must be a CorpusScope")
        if self.corpus == CorpusScope.CV:
            if (
                not isinstance(self.candidate_scope, str)
                or not CANDIDATE_SCOPE_PATTERN.fullmatch(self.candidate_scope)
            ):
                raise ValueError(
                    "candidate_scope must be an opaque server-owned token matching "
                    "scope-<32 lowercase hex chars>"
                )
            if self.employer_scope is not None:
                raise ValueError("employer_scope is reserved for the employer corpus")
        elif self.corpus == CorpusScope.EMPLOYER:
            if self.candidate_scope is not None:
                raise ValueError("candidate_scope is reserved for the CV corpus")
            # CorpusScope.EMPLOYER is implemented, but an unscoped employer
            # namespace is invalid for retrieval, storage, and tool use.
            # The placeholder remains constructible for CV guard tests.
            if self.employer_scope is not None and (
                not isinstance(self.employer_scope, str)
                or not EMPLOYER_SCOPE_PATTERN.fullmatch(self.employer_scope)
            ):
                raise ValueError(
                    "employer_scope must be an opaque server-owned token matching "
                    "employer-<32 lowercase hex chars>"
                )
        elif self.candidate_scope is not None or self.employer_scope is not None:
            raise ValueError(
                "candidate_scope and employer_scope are reserved for implemented corpora"
            )

    @property
    def is_implemented(self) -> bool:
        """Return whether an evidence pipeline exists for this corpus.

        This does not mean the namespace instance carries a valid scope token;
        scope guards enforce that separately for CV and employer corpora.
        """
        return self.corpus in _IMPLEMENTED_CORPORA

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description excluding all scope tokens."""
        return {"corpus": self.corpus.value}

    def redacted_dict(self) -> dict[str, Any]:
        """Return the log-safe description excluding all scope tokens."""
        return self.as_dict()


@dataclass(frozen=True)
class MetadataCondition:
    """One equality condition on an allow-listed ``ChunkMetadata`` field."""

    field: FilterField
    value: str | int

    def __post_init__(self) -> None:
        if not isinstance(self.field, FilterField):
            raise ValueError("field must be a FilterField")
        if isinstance(self.value, bool):
            raise ValueError("value must be a string or a non-boolean integer")
        if isinstance(self.value, int):
            _require_int(self.value, "value", 0)
            return
        if not isinstance(self.value, str):
            raise ValueError("value must be a string or integer")
        _require_str(self.value, "value", MAX_SECTION_CHARS)
        _require_no_control_chars(self.value, "value")
        if self.field == FilterField.DOCUMENT_ID and not DOCUMENT_ID_PATTERN.fullmatch(self.value):
            raise ValueError("document_id filter value is invalid")
        if self.field == FilterField.SOURCE_TYPE and self.value not in {
            item.value for item in SourceType
        }:
            raise ValueError("source_type filter value is invalid")

    def as_dict(self) -> dict[str, str | int]:
        """Return a plain condition description."""
        return {"field": self.field.value, "value": self.value}


@dataclass(frozen=True)
class RetrievalFilter:
    """Conjunction of non-security metadata conditions; empty matches all."""

    conditions: tuple[MetadataCondition, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.conditions, tuple):
            raise ValueError("conditions must be a tuple")
        seen: set[FilterField] = set()
        for condition in self.conditions:
            if not isinstance(condition, MetadataCondition):
                raise ValueError("conditions must contain MetadataCondition objects")
            if condition.field in seen:
                raise ValueError(f"duplicate filter field: {condition.field.value}")
            seen.add(condition.field)

    def matches_dict(self, payload: Mapping[str, str | int]) -> bool:
        """Return whether flat metadata ``payload`` satisfies every condition."""
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping")
        return all(
            payload.get(condition.field.value) == condition.value
            for condition in self.conditions
        )

    def matches(self, metadata: ChunkMetadata) -> bool:
        """Return whether ``metadata`` satisfies every condition."""
        if not isinstance(metadata, ChunkMetadata):
            raise TypeError("metadata must be a ChunkMetadata")
        return self.matches_dict(metadata.as_dict())

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable filter description."""
        return {"conditions": [condition.as_dict() for condition in self.conditions]}


@dataclass(frozen=True)
class EmbeddingFormatSpec:
    """Declarative, role-specific input formatting of one embedding configuration."""

    query_prefix: str
    document_prefix: str
    max_tokens: int

    def __post_init__(self) -> None:
        if not isinstance(self.query_prefix, str) or not isinstance(
            self.document_prefix, str
        ):
            raise ValueError("query_prefix and document_prefix must be strings")
        _require_no_control_chars(self.query_prefix, "query_prefix")
        _require_no_control_chars(self.document_prefix, "document_prefix")
        _require_int(self.max_tokens, "max_tokens", 1)

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description of the formatting configuration."""
        return {
            "query_prefix": self.query_prefix,
            "document_prefix": self.document_prefix,
            "max_tokens": self.max_tokens,
        }


def _validate_descriptor_fields(
    embedding: Any,
    formatting: Any,
    l2_normalized: Any,
    metric: Any,
) -> None:
    if not isinstance(embedding, EmbeddingIdentity):
        raise ValueError("embedding must be an EmbeddingIdentity")
    if embedding.revision.strip().lower() in _UNRESOLVED_REVISIONS:
        raise ValueError("embedding revision must be resolved")
    if formatting is not None and not isinstance(formatting, EmbeddingFormatSpec):
        raise ValueError("formatting must be an EmbeddingFormatSpec or None")
    if l2_normalized is not None and not isinstance(l2_normalized, bool):
        raise ValueError("l2_normalized must be a bool or None")
    if metric is not None and not isinstance(metric, SimilarityMetric):
        raise ValueError("metric must be a SimilarityMetric or None")


def _is_complete(formatting: Any, l2_normalized: Any, metric: Any) -> bool:
    return formatting is not None and l2_normalized is not None and metric is not None


def _descriptor_dict(
    embedding: EmbeddingIdentity,
    formatting: EmbeddingFormatSpec | None,
    l2_normalized: bool | None,
    metric: SimilarityMetric | None,
) -> dict[str, Any]:
    return {
        "embedding": embedding.as_dict(),
        "formatting": None if formatting is None else formatting.as_dict(),
        "l2_normalized": l2_normalized,
        "metric": None if metric is None else metric.value,
    }


@dataclass(frozen=True)
class EmbeddingCompatibility:
    """Complete expected embedding contract of an index (index-side descriptor)."""

    embedding: EmbeddingIdentity
    formatting: EmbeddingFormatSpec | None = None
    l2_normalized: bool | None = None
    metric: SimilarityMetric | None = None
    schema_version: int = RETRIEVAL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_descriptor_fields(
            self.embedding, self.formatting, self.l2_normalized, self.metric
        )
        _require_int(self.schema_version, "schema_version", 1)

    @property
    def is_complete(self) -> bool:
        """Return whether every compatibility property is declared."""
        return _is_complete(self.formatting, self.l2_normalized, self.metric)

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description of the complete expected contract."""
        payload = _descriptor_dict(
            self.embedding, self.formatting, self.l2_normalized, self.metric
        )
        payload["schema_version"] = self.schema_version
        return payload


@dataclass(frozen=True)
class EmbeddingProfile:
    """Observed embedding configuration of a generator (generator-side descriptor)."""

    embedding: EmbeddingIdentity
    formatting: EmbeddingFormatSpec | None = None
    l2_normalized: bool | None = None
    metric: SimilarityMetric | None = None

    def __post_init__(self) -> None:
        _validate_descriptor_fields(
            self.embedding, self.formatting, self.l2_normalized, self.metric
        )

    @property
    def is_complete(self) -> bool:
        """Return whether every compatibility property is declared."""
        return _is_complete(self.formatting, self.l2_normalized, self.metric)

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description of the observed generator configuration."""
        return _descriptor_dict(
            self.embedding, self.formatting, self.l2_normalized, self.metric
        )


def validate_embedding_compatibility(
    expected: EmbeddingCompatibility,
    profile: EmbeddingProfile,
) -> EmbeddingCompatibility:
    """Validate the complete index descriptor against a generator profile.

    Every field is compared individually: model ID, revision, dimension, query
    prefix, document prefix, max tokens, L2 normalization, and similarity
    metric. Incomplete descriptors fail closed so generators without an
    inspectable formatting specification can never be treated as compatible.
    """
    if not isinstance(expected, EmbeddingCompatibility):
        raise TypeError("expected must be an EmbeddingCompatibility")
    if not isinstance(profile, EmbeddingProfile):
        raise TypeError("profile must be an EmbeddingProfile")
    if not expected.is_complete:
        raise ValueError("embedding compatibility descriptor is incomplete")
    if not profile.is_complete:
        raise ValueError("embedding profile is incomplete")

    expected_formatting = expected.formatting
    profile_formatting = profile.formatting
    if expected_formatting is None or profile_formatting is None:
        raise ValueError("embedding formatting specification is missing")

    mismatches: list[str] = []
    if expected.embedding.model_id != profile.embedding.model_id:
        mismatches.append("model_id")
    if expected.embedding.revision != profile.embedding.revision:
        mismatches.append("revision")
    if expected.embedding.dimension != profile.embedding.dimension:
        mismatches.append("dimension")
    if expected_formatting.query_prefix != profile_formatting.query_prefix:
        mismatches.append("query_prefix")
    if expected_formatting.document_prefix != profile_formatting.document_prefix:
        mismatches.append("document_prefix")
    if expected_formatting.max_tokens != profile_formatting.max_tokens:
        mismatches.append("max_tokens")
    if expected.l2_normalized != profile.l2_normalized:
        mismatches.append("l2_normalized")
    if expected.metric != profile.metric:
        mismatches.append("metric")
    if mismatches:
        raise ValueError("embedding compatibility mismatch: " + ", ".join(mismatches))
    return expected


@dataclass(frozen=True)
class VectorMatch:
    """One vector-store hit, independent of physical payload layout."""

    chunk_id: str
    metadata: ChunkMetadata
    score: float
    rank: int

    def __post_init__(self) -> None:
        if not isinstance(self.chunk_id, str) or not CHUNK_ID_PATTERN.fullmatch(self.chunk_id):
            raise ValueError("chunk_id must match chk-<16 lowercase hex chars>")
        if not isinstance(self.metadata, ChunkMetadata):
            raise ValueError("metadata must be a ChunkMetadata")
        if self.metadata.chunk_id != self.chunk_id:
            raise ValueError("metadata chunk_id does not match hit chunk_id")
        if self.metadata.source_type not in {
            SourceType.CV.value,
            SourceType.EMPLOYER.value,
        }:
            raise ValueError("only CV and employer vector matches are supported")
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
            raise ValueError("score must be a finite number")
        try:
            score = float(self.score)
        except (OverflowError, ValueError) as exc:
            raise ValueError("score must be a finite number") from exc
        if not math.isfinite(score):
            raise ValueError("score must be a finite number")
        _require_int(self.rank, "rank", 1)
        object.__setattr__(self, "score", score)

    def as_dict(self) -> dict[str, Any]:
        """Return a plain hit description (metadata contains no chunk text)."""
        return {
            "chunk_id": self.chunk_id,
            "metadata": self.metadata.as_dict(),
            "score": self.score,
            "rank": self.rank,
        }

    def redacted_dict(self) -> dict[str, Any]:
        """Return the log-safe hit description."""
        return self.as_dict()


@dataclass(frozen=True)
class RetrievalQuery:
    """Validated query against one server-owned retrieval namespace."""

    text: str
    scope: CorpusNamespace
    top_k: int = 10
    filter: RetrievalFilter | None = None

    def __post_init__(self) -> None:
        _require_text(self.text, "text", MAX_QUERY_CHARS)
        if (
            not isinstance(self.scope, CorpusNamespace)
            or self.scope.corpus not in _IMPLEMENTED_CORPORA
            or not _has_valid_scope(self.scope)
        ):
            raise ValueError(
                "only CV and employer evidence queries are supported; "
                "job-description and unscoped namespaces are reserved"
            )
        _require_int(self.top_k, "top_k", 1)
        if self.top_k > MAX_TOP_K:
            raise ValueError(f"top_k must be <= {MAX_TOP_K}")
        if self.filter is not None and not isinstance(self.filter, RetrievalFilter):
            raise ValueError("filter must be a RetrievalFilter or None")

    def as_dict(self) -> dict[str, Any]:
        """Return a plain description excluding query text and candidate scope."""
        return {
            "scope": self.scope.as_dict(),
            "top_k": self.top_k,
            "filter": None if self.filter is None else self.filter.as_dict(),
        }

    def redacted_dict(self) -> dict[str, Any]:
        """Return the log-safe description excluding text and candidate scope."""
        return self.as_dict()


@dataclass(frozen=True)
class RetrievedEvidence:
    """One ranked CV evidence chunk with validated document and block provenance.

    Hydrating this record requires a complete ``Chunk`` (including ``text`` and
    ``source_blocks``), its aligned ``ChunkMetadata``, ``score``, ``rank``, and
    ``corpus``. This contract is independent of where those values are stored:
    a vector payload is not assumed to contain chunk text.
    """

    chunk: Chunk
    metadata: ChunkMetadata
    score: float
    rank: int
    corpus: CorpusScope
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.chunk, Chunk) or not isinstance(
            self.metadata, ChunkMetadata
        ):
            raise ValueError("chunk must be a Chunk and metadata must be a ChunkMetadata")
        if not isinstance(self.corpus, CorpusScope) or self.corpus not in _IMPLEMENTED_CORPORA:
            raise ValueError(
                "only CV and employer evidence is supported; job-description "
                "scopes are reserved"
            )
        if (
            self.chunk.document_id != self.metadata.document_id
            or self.chunk.chunk_id != self.metadata.chunk_id
            or self.chunk.chunk_index != self.metadata.chunk_index
            or self.chunk.source_type.value != self.metadata.source_type
            or self.chunk.source_type.value != self.corpus.value
        ):
            raise ValueError("chunk and metadata must align with each other and the corpus")
        if self.metadata.source_blocks != ",".join(self.chunk.source_blocks):
            raise ValueError("metadata source_blocks must align with chunk source_blocks")
        if self.chunk.source_url != (self.metadata.source_url or None):
            raise ValueError("source_url must align between chunk and metadata")

        # Recompute both the content digest and the deterministic chunk ID from
        # the actual chunk text so tampered payloads cannot pass validation.
        actual_sha256 = hashlib.sha256(self.chunk.text.encode("utf-8")).hexdigest()
        if (
            self.chunk.content_sha256 != actual_sha256
            or self.metadata.content_sha256 != actual_sha256
        ):
            raise ValueError("content_sha256 does not match chunk text")
        expected_chunk_id = "chk-" + hashlib.sha256(
            f"{self.chunk.document_id}|{self.chunk.chunk_index}|{self.chunk.text}".encode(
                "utf-8"
            )
        ).hexdigest()[:16]
        if self.chunk.chunk_id != expected_chunk_id:
            raise ValueError("chunk_id does not match document_id, chunk_index, and text")
        if not CHUNK_ID_PATTERN.fullmatch(self.chunk.chunk_id) or any(
            not BLOCK_ID_PATTERN.fullmatch(block_id)
            or not block_id.startswith(f"{self.chunk.document_id}:b")
            for block_id in self.chunk.source_blocks
        ):
            raise ValueError("chunk or source_blocks identifiers are invalid")

        if (
            isinstance(self.score, bool)
            or not isinstance(self.score, (int, float))
            or not math.isfinite(float(self.score))
        ):
            raise ValueError("score must be a finite number")
        _require_int(self.rank, "rank", 1)
        if self.source_sha256 is not None and (
            not isinstance(self.source_sha256, str)
            or not SHA256_PATTERN.fullmatch(self.source_sha256)
        ):
            raise ValueError("source_sha256 must be 64 lowercase hex characters or None")

    @property
    def document_id(self) -> str:
        """Return the source document ID."""
        return self.chunk.document_id

    @property
    def chunk_id(self) -> str:
        """Return the deterministic chunk ID."""
        return self.chunk.chunk_id

    @property
    def source_reference(self) -> dict[str, Any]:
        """Return document, block, section, page, digest, and optional URL provenance."""
        reference: dict[str, Any] = {
            "document_id": self.chunk.document_id,
            "source_blocks": list(self.chunk.source_blocks),
            "section": self.chunk.section,
            "page_start": self.chunk.page_start,
            "page_end": self.chunk.page_end,
            "content_sha256": self.chunk.content_sha256,
        }
        if self.chunk.source_url is not None:
            reference["source_url"] = self.chunk.source_url
        return reference

    def as_dict(self) -> dict[str, Any]:
        """Return a plain evidence record including chunk text."""
        return {
            "chunk": self.chunk.as_dict(),
            "metadata": self.metadata.as_dict(),
            "score": float(self.score),
            "rank": self.rank,
            "corpus": self.corpus.value,
            "source_sha256": self.source_sha256,
            "source_reference": self.source_reference,
        }

    def redacted_dict(self) -> dict[str, Any]:
        """Return a log-safe evidence record excluding chunk text."""
        payload = self.as_dict()
        payload["chunk"].pop("text")
        return payload


@dataclass(frozen=True)
class RetrievalResult:
    """Validated set of ranked evidence for one query."""

    scope: CorpusNamespace
    compatibility: EmbeddingCompatibility
    filter: RetrievalFilter | None
    top_k: int
    evidence: tuple[RetrievedEvidence, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.scope, CorpusNamespace)
            or self.scope.corpus not in _IMPLEMENTED_CORPORA
            or not _has_valid_scope(self.scope)
        ):
            raise ValueError(
                "only CV and employer retrieval results are supported; "
                "job-description and unscoped namespaces are reserved"
            )
        if not isinstance(self.compatibility, EmbeddingCompatibility) or not (
            self.compatibility.is_complete
        ):
            raise ValueError("compatibility must be a complete EmbeddingCompatibility")
        if self.filter is not None and not isinstance(self.filter, RetrievalFilter):
            raise ValueError("filter must be a RetrievalFilter or None")
        _require_int(self.top_k, "top_k", 1)
        if self.top_k > MAX_TOP_K:
            raise ValueError(f"top_k must be <= {MAX_TOP_K}")
        if not isinstance(self.evidence, tuple):
            raise ValueError("evidence must be a tuple")
        if len(self.evidence) > self.top_k:
            raise ValueError("evidence count exceeds top_k")

        seen: set[str] = set()
        previous_score: float | None = None
        for expected_rank, item in enumerate(self.evidence, start=1):
            if not isinstance(item, RetrievedEvidence):
                raise ValueError("evidence must contain RetrievedEvidence objects")
            if item.rank != expected_rank:
                raise ValueError("evidence ranks must be sequential from 1")
            if item.chunk_id in seen:
                raise ValueError("duplicate chunk_id in evidence")
            seen.add(item.chunk_id)
            if item.corpus != self.scope.corpus:
                raise ValueError("evidence corpus does not match result scope")
            if previous_score is not None and item.score > previous_score:
                raise ValueError("evidence scores are not non-increasing")
            previous_score = float(item.score)

    def as_dict(self) -> dict[str, Any]:
        """Return a plain result description including evidence text."""
        return {
            "scope": self.scope.as_dict(),
            "compatibility": self.compatibility.as_dict(),
            "filter": None if self.filter is None else self.filter.as_dict(),
            "top_k": self.top_k,
            "evidence": [item.as_dict() for item in self.evidence],
        }

    def redacted_dict(self) -> dict[str, Any]:
        """Return a log-safe result description excluding evidence text."""
        payload = self.as_dict()
        payload["evidence"] = [item.redacted_dict() for item in self.evidence]
        return payload
