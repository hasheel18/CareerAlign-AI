"""Phase 8 Group 2B offline pipeline-to-tool integration tests.

Synthetic PDF/DOCX documents, deterministic stub encoders, and the non-persistent
in-memory Phase 7 store exercise the complete ingestion-to-tool workflow, scope
isolation, sanitized errors, serialization safety, and output limits; no production
model, vector database, real candidate data, or network access is involved.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from backend.ingestion.config import EmbeddingConfig  # noqa: E402
from backend.ingestion.embeddings import (  # noqa: E402
    EmbeddingProfileConfig,
    build_embedding_generator,
)
from backend.rag import ChunkRetriever, index_cv_document  # noqa: E402
from backend.rag.adapters.in_memory import InMemoryChunkVectorStore  # noqa: E402
from backend.rag.errors import (  # noqa: E402
    EmbeddingIncompatibleError,
    InvalidScopeError,
    RetrievalErrorCode,
    RetrievalFailedError,
    RetrievalNotConfiguredError,
)
from backend.schemas.ingestion import BLOCK_ID_PATTERN, DocumentFormat  # noqa: E402
from backend.schemas.retrieval import (  # noqa: E402
    CANDIDATE_SCOPE_PATTERN,
    CorpusNamespace,
    CorpusScope,
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    FilterField,
    MAX_QUERY_CHARS,
    MAX_TOP_K,
    MetadataCondition,
    RetrievalFilter,
    RetrievalQuery,
    SimilarityMetric,
)
from backend.schemas.tools import (  # noqa: E402
    TOOL_ERROR_MESSAGES,
    ToolErrorCode,
    ToolResult,
    ToolStatus,
)
from backend.tools.config import DEFAULT_TOOL_LIMITS, ToolLimits  # noqa: E402
from backend.tools.cv_evidence import (  # noqa: E402
    CV_EVIDENCE_TOOL_NAME,
    CvEvidencePayload,
    build_cv_evidence_tool,
)
from backend.tools.execution import tool_result_from_message  # noqa: E402

from tests.ingestion.conftest import make_docx, make_pdf, request_for  # noqa: E402
from tests.retrieval.conftest import (  # noqa: E402
    IDENTITY,
    DeterministicEncoder,
    make_scope,
)
from tests.tools.tool_contract import RecordingCallback, invoke_tool_call  # noqa: E402

CANDIDATE_A = "scope-" + "a" * 32
CANDIDATE_B = "scope-" + "b" * 32
_SCOPE_A = make_scope(candidate_scope=CANDIDATE_A)
_SCOPE_B = make_scope(candidate_scope=CANDIDATE_B)
_PREFIXED_FORMAT = EmbeddingFormatSpec(
    query_prefix="query: ", document_prefix="passage: ", max_tokens=256
)
_METRICS = (SimilarityMetric.COSINE, SimilarityMetric.DOT_NORMALIZED)
_QUERY_TEXT = "Find Python REST experience."
_PRIVATE_MARKER = "PRIVATE_CV_TEXT_SHOULD_NOT_LEAK_12345"
_FORBIDDEN_OUTPUT_TOKENS = (
    "candidate_scope",
    "CorpusNamespace",
    "RetrievalResult",
    "compatibility",
    "model_id",
    "revision",
    "query_prefix",
    "document_prefix",
    "l2_normalized",
    "metric",
)

# Two sections per format make section, chunk_index, and page provenance selective.
PDF_BYTES = make_pdf(
    [
        ["EXPERIENCE", "Built REST services in Python.", "Led database migrations."],
        ["SKILLS", "Python PostgreSQL REST APIs."],
    ]
)
DOCX_BYTES = make_docx(
    paragraphs=[
        ("Experience", "Heading 1"),
        ("Built REST APIs in Python.", None),
        ("Reviewed pull requests.", "List Bullet"),
        ("Skills", "Heading 1"),
        ("Python PostgreSQL and REST.", None),
    ],
    table_rows=[("Project", "Year")],
)

# DOCX has no layout engine: chunk/source_reference page values are None
# (unknown), while flat ChunkMetadata encodes unknown pages as 0.
_PDF_PROVENANCE: tuple[dict[str, Any], ...] = (
    {
        "section": "EXPERIENCE",
        "page_start": 1,
        "page_end": 1,
        "block_indices": (0, 1, 2),
        "text_markers": ("Built REST services in Python.", "Led database migrations."),
    },
    {
        "section": "SKILLS",
        "page_start": 2,
        "page_end": 2,
        "block_indices": (3, 4),
        "text_markers": ("Python PostgreSQL REST APIs.",),
    },
)
_DOCX_PROVENANCE: tuple[dict[str, Any], ...] = (
    {
        "section": "Experience",
        "page_start": None,
        "page_end": None,
        "block_indices": (0, 1, 2),
        "text_markers": ("Built REST APIs in Python.", "Reviewed pull requests."),
    },
    {
        "section": "Skills",
        "page_start": None,
        "page_end": None,
        "block_indices": (3, 4, 5),
        "text_markers": ("Python PostgreSQL and REST.", "Project | Year"),
    },
)


class _SpyStore:
    """Reference adapter wrapper recording exact CorpusNamespace identity per call."""

    def __init__(self, inner: InMemoryChunkVectorStore) -> None:
        self._inner = inner
        self.compatibility = inner.compatibility
        self.upsert_scopes: list[CorpusNamespace] = []
        self.search_scopes: list[CorpusNamespace] = []
        self.resolve_scopes: list[CorpusNamespace] = []
        self.delete_scopes: list[CorpusNamespace] = []

    def upsert(self, scope, chunks, vectors, metadata):
        self.upsert_scopes.append(scope)
        return self._inner.upsert(scope, chunks, vectors, metadata)

    def delete(self, scope, document_id):
        self.delete_scopes.append(scope)
        return self._inner.delete(scope, document_id)

    def search(self, vector, *, scope, top_k, filters=None):
        self.search_scopes.append(scope)
        return self._inner.search(vector, scope=scope, top_k=top_k, filters=filters)

    def resolve(self, chunk_ids, *, scope):
        self.resolve_scopes.append(scope)
        return self._inner.resolve(chunk_ids, scope=scope)


class _FailingEncoder:
    """Encoder double whose exception carries a private CV-like marker."""

    def __call__(self, texts: Any) -> Any:
        raise RuntimeError(f"{_PRIVATE_MARKER} from {texts[0]}")


class _FailingStore:
    """Store wrapper failing on one operation with a private exception marker."""

    def __init__(self, inner: InMemoryChunkVectorStore, *, fail_on: str) -> None:
        self._inner = inner
        self._fail_on = fail_on
        self.compatibility = inner.compatibility

    def _fail(self) -> None:
        raise RuntimeError(f"{_PRIVATE_MARKER} in {self._fail_on}")

    def upsert(self, scope, chunks, vectors, metadata):
        if self._fail_on == "upsert":
            self._fail()
        return self._inner.upsert(scope, chunks, vectors, metadata)

    def delete(self, scope, document_id):
        return self._inner.delete(scope, document_id)

    def search(self, vector, *, scope, top_k, filters=None):
        if self._fail_on == "search":
            self._fail()
        return self._inner.search(
            vector, scope=scope, top_k=top_k, filters=filters
        )

    def resolve(self, chunk_ids, *, scope):
        if self._fail_on == "resolve":
            self._fail()
        return self._inner.resolve(chunk_ids, scope=scope)


class _TamperingResolver:
    """Resolver double returning one chunk with a corrupted content digest."""

    def __init__(self, inner: InMemoryChunkVectorStore) -> None:
        self._inner = inner

    def resolve(self, chunk_ids, *, scope):
        chunks = self._inner.resolve(chunk_ids, scope=scope)
        tampered = replace(chunks[0])
        object.__setattr__(tampered, "content_sha256", "0" * 64)
        return (tampered, *chunks[1:])


def _generator_with(
    encoder: Any,
    *,
    metric: SimilarityMetric = SimilarityMetric.COSINE,
    formatting: EmbeddingFormatSpec = _PREFIXED_FORMAT,
    l2_normalized: bool | None = True,
) -> Any:
    """Build a declared stub embedding generator around ``encoder``."""
    return build_embedding_generator(
        IDENTITY,
        encoder,
        config=EmbeddingConfig(batch_size=2),
        profile_config=EmbeddingProfileConfig(formatting, l2_normalized, metric),
    )


def _setup(metric: SimilarityMetric) -> tuple[Any, _SpyStore, ChunkRetriever]:
    """Build a declared stub generator, spied in-memory store, and ChunkRetriever."""
    generator = _generator_with(DeterministicEncoder(), metric=metric)
    inner = InMemoryChunkVectorStore(
        EmbeddingCompatibility(
            embedding=generator.profile.embedding,
            formatting=generator.profile.formatting,
            l2_normalized=generator.profile.l2_normalized,
            metric=metric,
        )
    )
    store = _SpyStore(inner)
    return generator, store, ChunkRetriever(embedder=generator, store=store)


def _resolve_chunks(store: Any, receipts: Any, scope: CorpusNamespace) -> dict[str, Any]:
    """Resolve all chunk IDs from one receipt or a tuple of receipts."""
    receipt_tuple = receipts if isinstance(receipts, tuple) else (receipts,)
    chunk_ids = tuple(
        chunk_id for receipt in receipt_tuple for chunk_id in receipt.indexed_chunk_ids
    )
    return {chunk.chunk_id: chunk for chunk in store.resolve(chunk_ids, scope=scope)}


def _ingest(
    generator: Any,
    store: InMemoryChunkVectorStore,
    scope: Any,
    document_format: DocumentFormat,
    content: bytes | None = None,
) -> tuple[str, Any]:
    """Run the real ingestion/indexing pipeline for one synthetic document."""
    if content is None:
        content = PDF_BYTES if document_format is DocumentFormat.PDF else DOCX_BYTES
    return index_cv_document(
        request=request_for(content, document_format),
        scope=scope,
        embedder=generator,
        store=store,
    )


def _invoke(
    tool: Any,
    args: dict[str, Any],
    callback: RecordingCallback | None = None,
) -> tuple[Any, ToolResult, dict[str, Any]]:
    """Invoke the tool through the LangChain boundary and decode its LLM content."""
    message = invoke_tool_call(tool, args, callback)
    outcome = tool_result_from_message(message)
    assert isinstance(outcome, ToolResult)
    assert outcome.status is ToolStatus.SUCCESS
    assert outcome.error is None
    assert isinstance(outcome.data, CvEvidencePayload)
    assert outcome.as_llm_content() == message.content
    content = json.loads(message.content)
    assert set(content) == {"tool_name", "status", "data"}
    assert content["tool_name"] == CV_EVIDENCE_TOOL_NAME
    assert content["status"] == ToolStatus.SUCCESS.value
    assert set(content["data"]) == {"evidence"}
    return message, outcome, content


def _assert_no_leak(
    message: Any,
    outcome: ToolResult,
    callback: RecordingCallback | None = None,
    *,
    extra_forbidden: tuple[str, ...] = (),
) -> None:
    """Check LLM-visible output, representations, and callbacks for private details."""
    representations: list[str] = [
        message.content,
        outcome.as_llm_content(),
        repr(outcome),
        str(outcome),
        repr(message),
        str(message),
        outcome.model_dump_json(),
    ]
    payload = outcome.data
    if isinstance(payload, CvEvidencePayload):
        representations.extend(
            (
                repr(payload),
                str(payload),
                str(payload.model_dump()),
                payload.model_dump_json(),
                str(payload.model_dump(include={"result"})),
            )
        )
    forbidden_tokens = (*_FORBIDDEN_OUTPUT_TOKENS, CANDIDATE_A, CANDIDATE_B, *extra_forbidden)
    for text in representations:
        for forbidden in forbidden_tokens:
            assert forbidden not in text
    if callback is not None:
        assert callback.errors == []
        assert callback.start_inputs == [{}]
        assert callback.start_input_strs == ["{}"]


def _assert_error(
    message: Any,
    outcome: ToolResult,
    callback: RecordingCallback | None,
    code: ToolErrorCode,
    *,
    extra_forbidden: tuple[str, ...] = (),
    expect_cause: bool = True,
) -> None:
    """Assert a fixed sanitized error envelope with local-only cause details."""
    assert outcome.status is ToolStatus.ERROR
    assert outcome.data is None
    assert outcome.error is not None
    assert outcome.error.code is code
    assert outcome.error.message == TOOL_ERROR_MESSAGES[code]
    assert "document_id" not in outcome.error.as_dict()
    assert message.content == outcome.as_llm_content()
    assert json.loads(message.content) == outcome.as_llm_dict()
    # Pre-executor validation failures use fixed handlers without a private cause.
    assert (outcome._cause is not None) is expect_cause
    _assert_no_leak(message, outcome, callback, extra_forbidden=extra_forbidden)


def _assert_private_cause_local(outcome: ToolResult, marker: str) -> None:
    """Verify a private exception marker survives only in the local __cause__ chain."""
    cause: BaseException | None = outcome._cause
    seen: set[int] = set()
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if marker in str(cause):
            return
        cause = cause.__cause__
    raise AssertionError(f"expected private marker in local cause chain: {marker}")


def _assert_provenance(
    item: dict[str, Any],
    expected: dict[str, Any],
    document_id: str,
    chunk: Any,
    metadata: Any,
) -> None:
    """Verify the complete LLM-visible provenance against the ingested chunk."""
    assert set(item) == {"text", "source_reference", "score", "rank"}
    assert item["text"] == chunk.text
    for marker in expected["text_markers"]:
        assert marker in item["text"]
    reference = item["source_reference"]
    assert set(reference) == {
        "document_id",
        "source_blocks",
        "section",
        "page_start",
        "page_end",
        "content_sha256",
    }
    expected_blocks = [
        f"{document_id}:b{index:04d}" for index in expected["block_indices"]
    ]
    assert reference["document_id"] == document_id
    assert reference["source_blocks"] == expected_blocks == list(chunk.source_blocks)
    assert all(
        BLOCK_ID_PATTERN.fullmatch(block_id) and block_id.startswith(f"{document_id}:b")
        for block_id in reference["source_blocks"]
    )
    assert reference["section"] == expected["section"]
    assert reference["page_start"] == expected["page_start"] == chunk.page_start
    assert reference["page_end"] == expected["page_end"] == chunk.page_end
    # Flat ChunkMetadata uses 0 for unknown page values (DOCX has no layout engine).
    assert metadata.page_start == (chunk.page_start or 0)
    assert metadata.page_end == (chunk.page_end or 0)
    assert reference["content_sha256"] == hashlib.sha256(item["text"].encode("utf-8")).hexdigest()
    assert reference["content_sha256"] == chunk.content_sha256
    # Chunk identity remains local to the ToolResult artifact, not the LLM projection.
    assert "chunk_id" not in item


def _assert_matches_direct(
    items: list[dict[str, Any]],
    direct: Any,
    payload: Any,
    chunks_by_id: dict[str, Any],
) -> None:
    """Verify tool ranking/scores/text/chunk identity match equivalent direct retrieval."""
    assert isinstance(payload, CvEvidencePayload)
    assert len(items) == len(direct.evidence)
    assert [item["rank"] for item in items] == list(range(1, len(items) + 1))
    assert [item["rank"] for item in items] == [item.rank for item in direct.evidence]
    scores = [item["score"] for item in items]
    assert scores == sorted(scores, reverse=True)
    for item, evidence in zip(items, direct.evidence):
        assert item["text"] == evidence.chunk.text
        assert item["score"] == pytest.approx(evidence.score)
        assert evidence.chunk_id == evidence.chunk.chunk_id == evidence.metadata.chunk_id
        assert evidence.chunk_id in chunks_by_id
        assert chunks_by_id[evidence.chunk_id] == evidence.chunk
        assert payload.result.evidence[item["rank"] - 1].chunk_id == evidence.chunk_id


@pytest.mark.parametrize("metric", _METRICS)
def test_pdf_ingestion_to_tool_retrieval_and_provenance(metric: SimilarityMetric) -> None:
    """PDF bytes flow through parsing, chunking, indexing, and the CV evidence tool."""
    generator, store, retriever = _setup(metric)
    document_id, receipt = _ingest(
        generator, store, _SCOPE_A, DocumentFormat.PDF
    )
    assert len(receipt.indexed_chunk_ids) == len(_PDF_PROVENANCE)
    chunks_by_id = _resolve_chunks(store, receipt, _SCOPE_A)
    tool = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)
    callback = RecordingCallback()
    message, outcome, content = _invoke(
        tool, {"query": _QUERY_TEXT, "top_k": 10}, callback
    )
    items = content["data"]["evidence"]

    direct = retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_SCOPE_A, top_k=10)
    )
    _assert_matches_direct(items, direct, outcome.data, chunks_by_id)
    assert {item["source_reference"]["document_id"] for item in items} == {document_id}
    for item, evidence in zip(items, direct.evidence):
        _assert_provenance(
            item,
            _PDF_PROVENANCE[evidence.chunk.chunk_index],
            document_id,
            chunks_by_id[evidence.chunk_id],
            evidence.metadata,
        )
    assert outcome.data.result.scope is _SCOPE_A
    assert outcome.data.result.compatibility == store.compatibility
    _assert_no_leak(message, outcome, callback)


@pytest.mark.parametrize("metric", _METRICS)
def test_docx_ingestion_to_tool_retrieval_and_provenance(metric: SimilarityMetric) -> None:
    """DOCX bytes flow through the same pipeline with page metadata reported unknown."""
    generator, store, retriever = _setup(metric)
    document_id, receipt = _ingest(
        generator, store, _SCOPE_A, DocumentFormat.DOCX
    )
    assert len(receipt.indexed_chunk_ids) == len(_DOCX_PROVENANCE)
    chunks_by_id = _resolve_chunks(store, receipt, _SCOPE_A)
    tool = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)
    callback = RecordingCallback()
    message, outcome, content = _invoke(
        tool, {"query": _QUERY_TEXT, "top_k": 10}, callback
    )
    items = content["data"]["evidence"]

    direct = retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_SCOPE_A, top_k=10)
    )
    _assert_matches_direct(items, direct, outcome.data, chunks_by_id)
    assert {item["source_reference"]["document_id"] for item in items} == {document_id}
    for item, evidence in zip(items, direct.evidence):
        _assert_provenance(
            item,
            _DOCX_PROVENANCE[evidence.chunk.chunk_index],
            document_id,
            chunks_by_id[evidence.chunk_id],
            evidence.metadata,
        )
    assert outcome.data.result.scope is _SCOPE_A
    _assert_no_leak(message, outcome, callback)


@pytest.mark.parametrize("metric", _METRICS)
def test_mixed_pdf_and_docx_under_one_scope(metric: SimilarityMetric) -> None:
    """Both formats indexed under one candidate scope remain jointly retrievable."""
    generator, store, retriever = _setup(metric)
    pdf_id, pdf_receipt = _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF)
    docx_id, docx_receipt = _ingest(generator, store, _SCOPE_A, DocumentFormat.DOCX)
    chunks_by_id = _resolve_chunks(store, (pdf_receipt, docx_receipt), _SCOPE_A)
    tool = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)
    message, outcome, content = _invoke(
        tool, {"query": _QUERY_TEXT, "top_k": 10}
    )
    items = content["data"]["evidence"]

    direct = retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_SCOPE_A, top_k=10)
    )
    _assert_matches_direct(items, direct, outcome.data, chunks_by_id)
    assert {item["source_reference"]["document_id"] for item in items} == {pdf_id, docx_id}
    for item, evidence in zip(items, direct.evidence):
        expected = (
            _PDF_PROVENANCE
            if evidence.chunk.document_id == pdf_id
            else _DOCX_PROVENANCE
        )
        _assert_provenance(
            item,
            expected[evidence.chunk.chunk_index],
            evidence.chunk.document_id,
            chunks_by_id[evidence.chunk_id],
            evidence.metadata,
        )
    assert "Built REST services in Python." in message.content
    assert "Built REST APIs in Python." in message.content
    _assert_no_leak(message, outcome)


@pytest.mark.parametrize("filter_case", ["document_id", "section", "chunk_index"])
def test_single_filter_forwarding(filter_case: str) -> None:
    """Each supported tool filter is forwarded without widening the retrieval set."""
    generator, store, retriever = _setup(SimilarityMetric.COSINE)
    pdf_id, pdf_receipt = _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF)
    _, docx_receipt = _ingest(generator, store, _SCOPE_A, DocumentFormat.DOCX)
    chunks_by_id = _resolve_chunks(store, (pdf_receipt, docx_receipt), _SCOPE_A)
    args: dict[str, Any] = {"query": _QUERY_TEXT, "top_k": 10}
    if filter_case == "document_id":
        args["document_id"] = pdf_id
        condition = MetadataCondition(FilterField.DOCUMENT_ID, pdf_id)
    elif filter_case == "section":
        args["section"] = "EXPERIENCE"
        condition = MetadataCondition(FilterField.SECTION, "EXPERIENCE")
    else:
        args["chunk_index"] = 1
        condition = MetadataCondition(FilterField.CHUNK_INDEX, 1)

    tool = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)
    _, outcome, content = _invoke(tool, args)
    items = content["data"]["evidence"]
    direct = retriever.retrieve(
        RetrievalQuery(
            text=_QUERY_TEXT,
            scope=_SCOPE_A,
            top_k=10,
            filter=RetrievalFilter((condition,)),
        )
    )
    _assert_matches_direct(items, direct, outcome.data, chunks_by_id)
    assert items
    for item, evidence in zip(items, direct.evidence):
        reference = item["source_reference"]
        if filter_case == "document_id":
            assert reference["document_id"] == pdf_id
            assert "Built REST APIs in Python." not in item["text"]
        elif filter_case == "section":
            assert reference["section"] == "EXPERIENCE"
            assert evidence.metadata.section == "EXPERIENCE"
        else:
            assert evidence.metadata.chunk_index == 1
            assert chunks_by_id[evidence.chunk_id].chunk_index == 1


def test_conjunctive_filters_enforce_and_semantics() -> None:
    """Multiple tool filters are combined with AND and cannot widen results."""
    generator, store, retriever = _setup(SimilarityMetric.COSINE)
    pdf_id, pdf_receipt = _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF)
    docx_id, docx_receipt = _ingest(generator, store, _SCOPE_A, DocumentFormat.DOCX)
    chunks_by_id = _resolve_chunks(store, (pdf_receipt, docx_receipt), _SCOPE_A)
    tool = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)

    conditions = (
        MetadataCondition(FilterField.DOCUMENT_ID, pdf_id),
        MetadataCondition(FilterField.SECTION, "EXPERIENCE"),
        MetadataCondition(FilterField.CHUNK_INDEX, 0),
    )
    _, outcome, content = _invoke(
        tool,
        {
            "query": _QUERY_TEXT,
            "top_k": 10,
            "document_id": pdf_id,
            "section": "EXPERIENCE",
            "chunk_index": 0,
        },
    )
    items = content["data"]["evidence"]
    direct = retriever.retrieve(
        RetrievalQuery(
            text=_QUERY_TEXT,
            scope=_SCOPE_A,
            top_k=10,
            filter=RetrievalFilter(conditions),
        )
    )
    _assert_matches_direct(items, direct, outcome.data, chunks_by_id)
    assert len(items) == 1
    _assert_provenance(
        items[0], _PDF_PROVENANCE[0], pdf_id, direct.evidence[0].chunk, direct.evidence[0].metadata
    )
    assert "Built REST APIs in Python." not in json.dumps(items)
    assert "Python PostgreSQL REST APIs." not in json.dumps(items)

    # The conjunction is a strict subset of the single-filter result set.
    pdf_only_items = _invoke(
        tool, {"query": _QUERY_TEXT, "top_k": 10, "document_id": pdf_id}
    )[2]["data"]["evidence"]
    assert len(pdf_only_items) > len(items)
    assert {item["text"] for item in items} < {
        item["text"] for item in pdf_only_items
    }

    # A contradictory conjunction yields an empty result instead of OR fallback.
    _, _, empty_content = _invoke(
        tool,
        {"query": _QUERY_TEXT, "top_k": 10, "document_id": pdf_id, "section": "Skills"},
    )
    assert empty_content["data"]["evidence"] == []
    docx_conditions = (
        MetadataCondition(FilterField.DOCUMENT_ID, docx_id),
        MetadataCondition(FilterField.SECTION, "Skills"),
        MetadataCondition(FilterField.CHUNK_INDEX, 1),
    )
    _, docx_outcome, docx_content = _invoke(
        tool,
        {
            "query": _QUERY_TEXT,
            "top_k": 10,
            "document_id": docx_id,
            "section": "Skills",
            "chunk_index": 1,
        },
    )
    docx_direct = retriever.retrieve(
        RetrievalQuery(
            text=_QUERY_TEXT,
            scope=_SCOPE_A,
            top_k=10,
            filter=RetrievalFilter(docx_conditions),
        )
    )
    docx_match = docx_content["data"]["evidence"]
    assert len(docx_match) == 1
    _assert_matches_direct(docx_match, docx_direct, docx_outcome.data, chunks_by_id)
    _assert_provenance(
        docx_match[0],
        _DOCX_PROVENANCE[1],
        docx_id,
        chunks_by_id[docx_direct.evidence[0].chunk_id],
        docx_direct.evidence[0].metadata,
    )


@pytest.mark.parametrize("metric", _METRICS)
def test_ranking_and_score_consistency_with_repeated_invocations(
    metric: SimilarityMetric,
) -> None:
    """Tool ranking, scores, and deterministic ordering mirror direct retrieval."""
    generator, store, retriever = _setup(metric)
    _, pdf_receipt = _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF)
    _, docx_receipt = _ingest(generator, store, _SCOPE_A, DocumentFormat.DOCX)
    chunks_by_id = _resolve_chunks(store, (pdf_receipt, docx_receipt), _SCOPE_A)
    tool = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)
    args = {"query": _QUERY_TEXT, "top_k": 2}

    first_message, first_outcome, first_content = _invoke(tool, args)
    second_message, second_outcome, second_content = _invoke(tool, args)
    direct_first = retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_SCOPE_A, top_k=2)
    )
    direct_second = retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_SCOPE_A, top_k=2)
    )
    assert len(first_content["data"]["evidence"]) == 2
    _assert_matches_direct(
        first_content["data"]["evidence"], direct_first, first_outcome.data, chunks_by_id
    )
    _assert_matches_direct(
        second_content["data"]["evidence"],
        direct_second,
        second_outcome.data,
        chunks_by_id,
    )
    assert first_message.content == second_message.content
    assert [item.chunk_id for item in direct_first.evidence] == [
        item.chunk_id for item in direct_second.evidence
    ]
    assert [item.score for item in direct_first.evidence] == [
        item.score for item in direct_second.evidence
    ]


def test_empty_result_envelope() -> None:
    """A valid query over an empty candidate scope returns an empty evidence list."""
    generator, store, retriever = _setup(SimilarityMetric.COSINE)
    _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF)
    tool = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_B)
    callback = RecordingCallback()
    message, outcome, content = _invoke(
        tool, {"query": _QUERY_TEXT, "top_k": 10}, callback
    )
    assert content == {
        "tool_name": CV_EVIDENCE_TOOL_NAME,
        "status": ToolStatus.SUCCESS.value,
        "data": {"evidence": []},
    }
    assert outcome.data.result.evidence == ()
    assert outcome.data.result.scope is _SCOPE_B
    assert outcome.data.as_llm_dict() == {"evidence": []}
    assert retriever.retrieve(
        RetrievalQuery(text=_QUERY_TEXT, scope=_SCOPE_B, top_k=10)
    ).evidence == ()
    _assert_no_leak(message, outcome, callback)


def test_scope_isolation_and_no_scope_leakage_from_real_pipeline() -> None:
    """Two scope-bound tools see only their own ingested content and never scope tokens."""
    generator, store, retriever = _setup(SimilarityMetric.COSINE)
    pdf_a = make_pdf([["EXPERIENCE", "A_ONLY_MARKER Built REST services in Python."]])
    pdf_b = make_pdf([["EXPERIENCE", "B_ONLY_MARKER Built REST services in Python."]])
    _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF, content=pdf_a)
    _ingest(generator, store, _SCOPE_B, DocumentFormat.PDF, content=pdf_b)

    tool_a = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)
    tool_b = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_B)
    callback_a, callback_b = RecordingCallback(), RecordingCallback()
    message_a, outcome_a, content_a = _invoke(
        tool_a, {"query": _QUERY_TEXT, "top_k": 10}, callback_a
    )
    message_b, outcome_b, content_b = _invoke(
        tool_b, {"query": _QUERY_TEXT, "top_k": 10}, callback_b
    )

    assert "A_ONLY_MARKER" in content_a["data"]["evidence"][0]["text"]
    assert "B_ONLY_MARKER" not in json.dumps(content_a)
    assert "B_ONLY_MARKER" in content_b["data"]["evidence"][0]["text"]
    assert "A_ONLY_MARKER" not in json.dumps(content_b)
    _assert_no_leak(message_a, outcome_a, callback_a)
    _assert_no_leak(message_b, outcome_b, callback_b)

    adversarial = invoke_tool_call(
        tool_a, {"query": _QUERY_TEXT, "candidate_scope": CANDIDATE_B}, callback_a
    )
    assert tool_result_from_message(adversarial).error.code is (
        ToolErrorCode.INVALID_ARGUMENTS
    )
    assert CANDIDATE_B not in adversarial.content


# --- Group 2B-2: exact scope propagation and cross-candidate isolation ---


def test_exact_corpus_namespace_identity_propagation() -> None:
    """A shared spy store receives the exact bound CorpusNamespace on every call."""
    generator, store, retriever = _setup(SimilarityMetric.COSINE)
    pdf_a = make_pdf([["EXPERIENCE", "A_ONLY_MARKER Built REST services in Python."]])
    pdf_b = make_pdf([["B_ONLY_SECTION", "B_ONLY_MARKER Built REST services in Python."]])
    _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF, content=pdf_a)
    _ingest(generator, store, _SCOPE_B, DocumentFormat.PDF, content=pdf_b)
    assert len(store.upsert_scopes) == 2
    assert store.upsert_scopes[0] is _SCOPE_A
    assert store.upsert_scopes[1] is _SCOPE_B

    tool_a = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)
    tool_b = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_B)
    callback_a, callback_b = RecordingCallback(), RecordingCallback()
    message_a, outcome_a, content_a = _invoke(
        tool_a, {"query": _QUERY_TEXT, "top_k": 10}, callback_a
    )
    message_b, outcome_b, content_b = _invoke(
        tool_b, {"query": _QUERY_TEXT, "top_k": 10}, callback_b
    )

    assert outcome_a.data.result.scope is _SCOPE_A
    assert outcome_b.data.result.scope is _SCOPE_B
    assert "A_ONLY_MARKER" in content_a["data"]["evidence"][0]["text"]
    assert "B_ONLY_MARKER" not in json.dumps(content_a)
    assert "B_ONLY_MARKER" in content_b["data"]["evidence"][0]["text"]
    assert "A_ONLY_MARKER" not in json.dumps(content_b)
    assert store.search_scopes == [_SCOPE_A, _SCOPE_B]
    assert store.resolve_scopes == [_SCOPE_A, _SCOPE_B]
    assert all(scope is _SCOPE_A for scope in store.search_scopes[:1])
    assert all(scope is _SCOPE_B for scope in store.search_scopes[1:])
    assert all(scope is _SCOPE_A for scope in store.resolve_scopes[:1])
    assert all(scope is _SCOPE_B for scope in store.resolve_scopes[1:])
    _assert_no_leak(message_a, outcome_a, callback_a)
    _assert_no_leak(message_b, outcome_b, callback_b)


def test_cross_candidate_filters_and_scope_arg_cannot_widen_or_leak() -> None:
    """Filters referencing another candidate's document or section stay isolated."""
    generator, store, retriever = _setup(SimilarityMetric.COSINE)
    pdf_a = make_pdf([["EXPERIENCE", "A_ONLY_MARKER Built REST services in Python."]])
    pdf_b = make_pdf([["B_ONLY_SECTION", "B_ONLY_MARKER Built REST services in Python."]])
    doc_a, _ = _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF, content=pdf_a)
    doc_b, _ = _ingest(generator, store, _SCOPE_B, DocumentFormat.PDF, content=pdf_b)
    tool_a = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)
    tool_b = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_B)
    searches_before = len(store.search_scopes)

    adversarial_cases = (
        (tool_a, {"document_id": doc_b}, "B_ONLY_MARKER", doc_b),
        (tool_a, {"section": "B_ONLY_SECTION"}, "B_ONLY_MARKER", doc_b),
        (tool_b, {"document_id": doc_a}, "A_ONLY_MARKER", doc_a),
        (tool_b, {"section": "EXPERIENCE"}, "A_ONLY_MARKER", doc_a),
    )
    for tool, extra_args, forbidden_marker, forbidden_doc in adversarial_cases:
        message = invoke_tool_call(tool, {"query": _QUERY_TEXT, **extra_args})
        outcome = tool_result_from_message(message)
        assert outcome.status is ToolStatus.SUCCESS
        assert json.loads(message.content)["data"]["evidence"] == []
        assert forbidden_marker not in message.content
        assert forbidden_doc not in message.content
        _assert_no_leak(message, outcome, extra_forbidden=(forbidden_marker,))

    expected_adversarial_scopes = (_SCOPE_A, _SCOPE_A, _SCOPE_B, _SCOPE_B)
    adversarial_scopes = store.search_scopes[searches_before:]
    assert len(adversarial_scopes) == len(expected_adversarial_scopes)
    assert all(
        scope is expected
        for scope, expected in zip(adversarial_scopes, expected_adversarial_scopes)
    )
    searches_before_injection = len(store.search_scopes)
    callback = RecordingCallback()
    scope_injection = invoke_tool_call(
        tool_a, {"query": _QUERY_TEXT, "candidate_scope": CANDIDATE_B}, callback
    )
    _assert_error(
        scope_injection,
        tool_result_from_message(scope_injection),
        callback,
        ToolErrorCode.INVALID_ARGUMENTS,
        expect_cause=False,
    )
    assert len(store.search_scopes) == searches_before_injection


# --- Group 2B-2: error integration at real boundaries ---


@pytest.mark.parametrize(
    "bad_args",
    [
        {"document_id": "not-a-doc-id"},
        {"section": "bad\x00section"},
        {"section": "x" * 201},
        {"chunk_index": -1},
        {"source_type": "cv"},
        {"candidate_scope": CANDIDATE_B},
    ],
)
def test_invalid_and_unsupported_filters_are_sanitized(bad_args: dict[str, Any]) -> None:
    """Invalid or unsupported filter arguments fail before any vector search."""
    generator, store, retriever = _setup(SimilarityMetric.COSINE)
    _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF)
    tool = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)
    callback = RecordingCallback()
    message = invoke_tool_call(tool, {"query": _QUERY_TEXT, **bad_args}, callback)
    _assert_error(
        message,
        tool_result_from_message(message),
        callback,
        ToolErrorCode.INVALID_ARGUMENTS,
        extra_forbidden=(CANDIDATE_B,),
        expect_cause=False,
    )
    assert store.search_scopes == []


@pytest.mark.parametrize(
    "bad_query",
    [
        "",
        "   ",
        "bad\x00query",
        "\tleading tab",
        "x" * (MAX_QUERY_CHARS + 1),
        " leading whitespace",
        "double  space",
        f"{_PRIVATE_MARKER}\x00query",
    ],
)
def test_invalid_query_and_normalization_failures_are_sanitized(
    bad_query: str,
) -> None:
    """Invalid and unnormalized queries produce a fixed INVALID_ARGUMENTS envelope."""
    generator, store, retriever = _setup(SimilarityMetric.COSINE)
    _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF)
    tool = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)
    callback = RecordingCallback()
    message = invoke_tool_call(tool, {"query": bad_query}, callback)
    outcome = tool_result_from_message(message)
    _assert_error(
        message,
        outcome,
        callback,
        ToolErrorCode.INVALID_ARGUMENTS,
        extra_forbidden=(_PRIVATE_MARKER,),
        # Normalization failures are translated at execution time; the rest are
        # rejected by the pre-executor schema handler without a local cause.
        expect_cause=bad_query in (" leading whitespace", "double  space"),
    )
    assert store.search_scopes == []


@pytest.mark.parametrize("case", ["incomplete", "mismatched"])
def test_incomplete_or_mismatched_embedding_profile_is_dependency_failed(
    case: str,
) -> None:
    """Incompatible embedding descriptors fail before embedding or search."""
    _, store, _ = _setup(SimilarityMetric.COSINE)
    encoder = DeterministicEncoder()
    if case == "incomplete":
        generator = _generator_with(encoder, l2_normalized=None)
    else:
        generator = _generator_with(
            encoder, formatting=EmbeddingFormatSpec("Q: ", "passage: ", 256)
        )
    tool = build_cv_evidence_tool(
        retriever=ChunkRetriever(embedder=generator, store=store), scope=_SCOPE_A
    )
    callback = RecordingCallback()
    message = invoke_tool_call(tool, {"query": _QUERY_TEXT}, callback)
    _assert_error(
        message,
        tool_result_from_message(message),
        callback,
        ToolErrorCode.DEPENDENCY_FAILED,
    )
    assert encoder.batches == []
    assert store.search_scopes == []

    with pytest.raises(EmbeddingIncompatibleError) as exc:
        _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF)
    assert exc.value.code is RetrievalErrorCode.EMBEDDING_INCOMPATIBLE
    assert CANDIDATE_A not in str(exc.value)


@pytest.mark.parametrize("case", ["encoder", "search", "resolve"])
def test_failing_encoder_and_store_yield_sanitized_dependency_failed(case: str) -> None:
    """Private text in encoder/store exceptions stays in the local cause chain."""
    generator, store, _ = _setup(SimilarityMetric.COSINE)
    if case == "encoder":
        generator = _generator_with(_FailingEncoder())
    else:
        if case == "resolve":
            _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF)
        store = _FailingStore(store._inner, fail_on=case)
    tool = build_cv_evidence_tool(
        retriever=ChunkRetriever(embedder=generator, store=store), scope=_SCOPE_A
    )
    callback = RecordingCallback()
    message = invoke_tool_call(tool, {"query": _QUERY_TEXT}, callback)
    outcome = tool_result_from_message(message)
    _assert_error(
        message,
        outcome,
        callback,
        ToolErrorCode.DEPENDENCY_FAILED,
        extra_forbidden=(_PRIVATE_MARKER,),
    )
    _assert_private_cause_local(outcome, _PRIVATE_MARKER)
    assert CANDIDATE_A not in outcome.as_llm_content()


def test_failing_upsert_is_sanitized_at_composition_time() -> None:
    """An ingestion-time store failure raises a fixed sanitized RetrievalFailedError."""
    generator, store, _ = _setup(SimilarityMetric.COSINE)
    with pytest.raises(RetrievalFailedError) as exc:
        _ingest(
            generator,
            _FailingStore(store._inner, fail_on="upsert"),
            _SCOPE_A,
            DocumentFormat.PDF,
        )
    assert exc.value.code is RetrievalErrorCode.RETRIEVAL_FAILED
    assert _PRIVATE_MARKER not in str(exc.value)
    assert CANDIDATE_A not in str(exc.value)
    assert exc.value.__cause__ is not None


def test_tampered_evidence_yields_sanitized_dependency_failed() -> None:
    """Corrupted chunk digests fail evidence integrity without leaking details."""
    generator, store, _ = _setup(SimilarityMetric.COSINE)
    _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF)
    retriever = ChunkRetriever(
        embedder=generator,
        store=store,
        resolver=_TamperingResolver(store._inner),
    )
    tool = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)
    callback = RecordingCallback()
    message = invoke_tool_call(tool, {"query": _QUERY_TEXT}, callback)
    _assert_error(
        message,
        tool_result_from_message(message),
        callback,
        ToolErrorCode.DEPENDENCY_FAILED,
    )


def test_missing_capabilities_and_invalid_scope_fail_at_composition() -> None:
    """Construction-time configuration errors fail fast with sanitized messages."""
    generator, store, _ = _setup(SimilarityMetric.COSINE)
    with pytest.raises(RetrievalNotConfiguredError) as no_embedder:
        ChunkRetriever(embedder=object(), store=store)
    assert no_embedder.value.code is RetrievalErrorCode.EMBEDDING_NOT_CONFIGURED
    with pytest.raises(RetrievalNotConfiguredError) as no_store:
        ChunkRetriever(embedder=generator, store=object())
    assert no_store.value.code is RetrievalErrorCode.STORE_NOT_CONFIGURED
    with pytest.raises(TypeError, match="retriever must be a ChunkRetriever"):
        build_cv_evidence_tool(retriever=object(), scope=_SCOPE_A)

    retriever = ChunkRetriever(embedder=generator, store=store)
    tampered = CorpusNamespace(CorpusScope.CV, CANDIDATE_A)
    object.__setattr__(tampered, "candidate_scope", None)
    uppercase = CorpusNamespace(CorpusScope.CV, CANDIDATE_A)
    object.__setattr__(uppercase, "candidate_scope", "scope-" + "A" * 32)
    bad_scopes: tuple[Any, ...] = (
        None,
        CANDIDATE_A,
        CorpusNamespace(CorpusScope.EMPLOYER, None),
        CorpusNamespace(CorpusScope.JOB_DESCRIPTION, None),
        tampered,
        uppercase,
    )
    for bad_scope in bad_scopes:
        with pytest.raises(InvalidScopeError) as tool_exc:
            build_cv_evidence_tool(retriever=retriever, scope=bad_scope)
        assert CANDIDATE_A not in str(tool_exc.value)
        with pytest.raises(InvalidScopeError) as index_exc:
            _ingest(generator, store, bad_scope, DocumentFormat.PDF)
        assert CANDIDATE_A not in str(index_exc.value)
    assert store.upsert_scopes == []
    assert store.search_scopes == []


# --- Group 2B-2: serialization and output limits ---


def test_real_pipeline_serialization_and_representations_are_safe() -> None:
    """Generic Pydantic serialization cannot expose the ingested RetrievalResult."""
    generator, store, retriever = _setup(SimilarityMetric.COSINE)
    _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF)
    _ingest(generator, store, _SCOPE_A, DocumentFormat.DOCX)
    tool = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)
    callback = RecordingCallback()
    message, outcome, content = _invoke(
        tool, {"query": _QUERY_TEXT, "top_k": 10}, callback
    )
    payload = outcome.data
    assert isinstance(payload, CvEvidencePayload)
    assert payload.result.scope is _SCOPE_A
    assert payload.as_llm_dict() == content["data"]
    assert repr(payload) == "CvEvidencePayload(evidence_count=4)"
    assert str(payload) == repr(payload)
    assert payload.model_dump() == {}
    assert payload.model_dump(mode="json") == {}
    assert payload.model_dump(include={"result"}) == {}
    assert payload.model_dump_json() == "{}"
    assert outcome.model_dump()["data"] == {}
    assert '"data":{}' in outcome.model_dump_json()
    assert CANDIDATE_SCOPE_PATTERN.fullmatch(payload.result.scope.candidate_scope or "")
    _assert_no_leak(message, outcome, callback)
    assert store.search_scopes == [_SCOPE_A]
    assert store.search_scopes[0] is _SCOPE_A


def test_multi_chunk_ingested_document_respects_output_limit() -> None:
    """Oversized multi-chunk ingestion fails closed without truncation or leakage."""
    generator, store, retriever = _setup(SimilarityMetric.COSINE)
    lines = ["EXPERIENCE"] + [
        f"line-{index:03d} " + "z" * 500 for index in range(60)
    ]
    large_pdf = make_pdf([lines])
    _, receipt = _ingest(generator, store, _SCOPE_A, DocumentFormat.PDF, content=large_pdf)
    assert len(receipt.indexed_chunk_ids) >= 20

    assert len(receipt.indexed_chunk_ids) > MAX_TOP_K
    args = {"query": _QUERY_TEXT, "top_k": MAX_TOP_K}
    callback = RecordingCallback()
    default_tool = build_cv_evidence_tool(retriever=retriever, scope=_SCOPE_A)
    message = invoke_tool_call(default_tool, args, callback)
    outcome = tool_result_from_message(message)
    _assert_error(
        message,
        outcome,
        callback,
        ToolErrorCode.LIMIT_EXCEEDED,
        extra_forbidden=("z" * 100,),
    )
    assert len(message.content) <= DEFAULT_TOOL_LIMITS.max_content_chars
    assert all(scope is _SCOPE_A for scope in store.search_scopes)

    expanded_tool = build_cv_evidence_tool(
        retriever=retriever,
        scope=_SCOPE_A,
        limits=ToolLimits(
            max_args_chars=DEFAULT_TOOL_LIMITS.max_args_chars,
            max_content_chars=64_000,
        ),
    )
    success_message, success_outcome, success_content = _invoke(expanded_tool, args)
    assert len(success_content["data"]["evidence"]) == MAX_TOP_K
    assert "line-" in success_message.content
    assert "z" * 100 in success_message.content
    _assert_no_leak(success_message, success_outcome)
