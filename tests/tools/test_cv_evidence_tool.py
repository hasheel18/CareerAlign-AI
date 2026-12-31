"""Group 2A unit tests for the CV Evidence Retrieval Tool.

Uses deterministic synthetic embeddings and an in-memory Phase 7 store; no
production model, persisted database, real candidate data, or network calls.

Group 1 ``assert_tool_conformance()`` checks whose assumptions genuinely apply
are executed directly (schema/handlers, pre-executor validation, execution
failure). The remaining Group 1 checks are intentionally not forced here:
``success_envelope_and_redaction`` and ``llm_payload_excludes_internal_details``
assume payloads exclude evidence text, whereas approved Group 2A C1 explicitly
includes chunk text; ``argument_limit_enforced`` assumes the common 8,000-char
argument limit is reachable, while Phase 7 ``MAX_QUERY_CHARS`` is 2,000;
``content_limit_enforced`` injects a synthetic ``LargePayload`` instead of
``CvEvidencePayload``. Group 2-specific tests below cover projection, redaction,
and the 32,000-character content limit directly.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from backend.ingestion.config import EmbeddingConfig  # noqa: E402
from backend.ingestion.embeddings import (  # noqa: E402
    EmbeddingProfileConfig,
    build_embedding_generator,
)
from backend.rag import ChunkRetriever  # noqa: E402
from backend.rag.adapters.in_memory import InMemoryChunkVectorStore  # noqa: E402
from backend.rag.errors import InvalidScopeError, RetrievalFailedError  # noqa: E402
from backend.schemas.ingestion import (  # noqa: E402
    Chunk,
    EmbeddingIdentity,
    ParserIdentity,
    SourceType,
)
from backend.schemas.retrieval import (  # noqa: E402
    CorpusNamespace,
    CorpusScope,
    EmbeddingCompatibility,
    EmbeddingFormatSpec,
    MAX_QUERY_CHARS,
    MAX_TOP_K,
    SimilarityMetric,
)
from backend.schemas.tools import ToolErrorCode, ToolResult, ToolStatus  # noqa: E402
from backend.tools.config import DEFAULT_TOOL_LIMITS, ToolLimits  # noqa: E402
from backend.tools.cv_evidence import (  # noqa: E402
    CV_EVIDENCE_TOOL_DESCRIPTION,
    CV_EVIDENCE_TOOL_NAME,
    CvEvidenceArgs,
    CvEvidencePayload,
    _build_retrieval_query,
    build_cv_evidence_tool,
)
from backend.tools.execution import (  # noqa: E402
    SanitizedStructuredTool,
    build_structured_tool,
    execute_tool,
    tool_result_from_message,
)

from .conftest import INTERNAL_MARKER, SENSITIVE_MARKER, SCOPE_TOKEN, ToolSpec  # noqa: E402
from .tool_contract import (  # noqa: E402
    RecordingCallback,
    execution_failure_is_sanitized,
    invalid_arguments_are_sanitized,
    invoke_tool_call,
    tool_schema_and_name,
)

_DOC_ID = "doc-" + "a" * 32
_OTHER_DOC_ID = "doc-" + "b" * 32
_SCOPE_A = CorpusNamespace(CorpusScope.CV, SCOPE_TOKEN)
_SCOPE_B = CorpusNamespace(CorpusScope.CV, "scope-" + "e" * 32)
_IDENTITY = EmbeddingIdentity("stub-encoder", "rev-1", 4)
_FORMAT = EmbeddingFormatSpec("", "", 256)
_EVIDENCE_TEXT = "Built REST APIs in Python."
_PARSER = ParserIdentity("test-parser", "1.0.0")
_FORBIDDEN_SCHEMA_TOKENS = (
    "candidate_scope",
    "candidate_id",
    "scope",
    "scope-",
    "compatibility",
    "embedding",
)
_FORBIDDEN_OUTPUT_TOKENS = (
    *_FORBIDDEN_SCHEMA_TOKENS,
    "model_id",
    "revision",
    "dimension",
    "query_prefix",
    "document_prefix",
    "l2_normalized",
    "metric",
    "corpus",
    "source_type",
    "top_k",
    "filter",
)


class _StubEncoder:
    """Deterministic unit-vector encoder for synthetic evidence."""

    def __call__(self, texts: Any) -> np.ndarray:
        return np.asarray([[1.0, 0.0, 0.0, 0.0] for _ in texts], dtype=np.float32)


def _make_generator(*, formatting: EmbeddingFormatSpec = _FORMAT) -> Any:
    return build_embedding_generator(
        _IDENTITY,
        _StubEncoder(),
        config=EmbeddingConfig(batch_size=2),
        profile_config=EmbeddingProfileConfig(formatting, True, SimilarityMetric.COSINE),
    )


def _make_store() -> InMemoryChunkVectorStore:
    return InMemoryChunkVectorStore(
        EmbeddingCompatibility(
            embedding=_IDENTITY,
            formatting=_FORMAT,
            l2_normalized=True,
            metric=SimilarityMetric.COSINE,
        )
    )


def _index(
    generator: Any,
    store: InMemoryChunkVectorStore,
    scope: CorpusNamespace,
    text: str,
    *,
    document_id: str = _DOC_ID,
    section: str = "Experience",
    chunk_index: int = 0,
) -> Chunk:
    chunk = Chunk(
        document_id=document_id,
        source_type=SourceType.CV,
        chunk_index=chunk_index,
        text=text,
        source_blocks=(f"{document_id}:b0000",),
        section=section,
        page_start=1,
        page_end=2,
    )
    store.upsert(
        scope,
        (chunk,),
        generator.embed((chunk.text,), role="document"),
        (chunk.to_metadata(_PARSER),),
    )
    return chunk


def _make_retriever(
    *,
    evidence_text: str = _EVIDENCE_TEXT,
    scope: CorpusNamespace = _SCOPE_A,
    generator: Any | None = None,
    store: InMemoryChunkVectorStore | None = None,
    document_id: str = _DOC_ID,
) -> ChunkRetriever:
    generator = _make_generator() if generator is None else generator
    store = _make_store() if store is None else store
    _index(generator, store, scope, evidence_text, document_id=document_id)
    return ChunkRetriever(embedder=generator, store=store)


def _make_spec() -> ToolSpec:
    def _build_tool(invoke: Any, limits: ToolLimits) -> Any:
        return build_structured_tool(
            name=CV_EVIDENCE_TOOL_NAME,
            description=CV_EVIDENCE_TOOL_DESCRIPTION,
            args_schema=CvEvidenceArgs,
            invoke=invoke,
            limits=limits,
        )

    def _failure_invoke(args: CvEvidenceArgs) -> CvEvidencePayload:
        raise RuntimeError(f"{SENSITIVE_MARKER} {SCOPE_TOKEN} {INTERNAL_MARKER}")

    return ToolSpec(
        tool=build_cv_evidence_tool(retriever=_make_retriever(), scope=_SCOPE_A),
        build_tool=_build_tool,
        limits=ToolLimits(),
        sensitive_args={"query": "Find Python REST experience."},
        invalid_args={
            "query": {"sensitive": f"{SENSITIVE_MARKER} {SCOPE_TOKEN} {INTERNAL_MARKER}"}
        },
        failure_invoke=_failure_invoke,
        expected_failure_code=ToolErrorCode.INTERNAL_ERROR,
    )


@pytest.mark.parametrize(
    ("name", "check"),
    [
        ("tool_schema_and_name", tool_schema_and_name),
        ("invalid_arguments_are_sanitized", invalid_arguments_are_sanitized),
        ("execution_failure_is_sanitized", execution_failure_is_sanitized),
    ],
)
def test_applicable_group1_conformance(name: str, check: Any) -> None:
    """Run Group 1 conformance checks whose assumptions apply to Group 2A."""
    assert name
    check(_make_spec())


def test_cv_evidence_args_validation_and_immutability() -> None:
    """Only approved query/top_k/filter fields are valid and immutable."""
    valid = CvEvidenceArgs(
        query="Find Python REST experience.",
        top_k=5,
        document_id=_DOC_ID,
        section="Experience",
        chunk_index=0,
    )
    assert valid.top_k == 5
    assert valid.document_id == _DOC_ID
    assert valid.chunk_index == 0

    for bad_query in (
        "",
        "   ",
        "x" * (MAX_QUERY_CHARS + 1),
        "bad\x00query",
    ):
        with pytest.raises(ValidationError):
            CvEvidenceArgs(query=bad_query)
    for bad_top_k in (0, MAX_TOP_K + 1, True):
        with pytest.raises(ValidationError):
            CvEvidenceArgs(query="Python", top_k=bad_top_k)
    for bad_filter in (
        {"document_id": "not-a-doc-id"},
        {"section": "bad\x00section"},
        {"chunk_index": -1},
        {"source_type": "cv"},
        {"candidate_scope": SCOPE_TOKEN},
        {"candidate_id": "candidate-1"},
        {"scope": "anything"},
    ):
        with pytest.raises(ValidationError):
            CvEvidenceArgs(query="Python", **bad_filter)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        valid.query = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    "bad_scope",
    [
        None,
        SCOPE_TOKEN,
        CorpusNamespace(CorpusScope.EMPLOYER, None),
        CorpusNamespace(CorpusScope.JOB_DESCRIPTION, None),
        "cv_none",
        "uppercase",
    ],
)
def test_build_cv_evidence_tool_rejects_invalid_scope(bad_scope: Any) -> None:
    """Invalid or reserved scopes fail fast before a tool is constructed."""
    if bad_scope == "cv_none":
        bad_scope = CorpusNamespace(CorpusScope.CV, SCOPE_TOKEN)
        object.__setattr__(bad_scope, "candidate_scope", None)
    elif bad_scope == "uppercase":
        bad_scope = CorpusNamespace(CorpusScope.CV, SCOPE_TOKEN)
        object.__setattr__(bad_scope, "candidate_scope", "scope-" + "A" * 32)
    with pytest.raises(InvalidScopeError):
        build_cv_evidence_tool(retriever=_make_retriever(), scope=bad_scope)


@pytest.mark.parametrize("bad_retriever", [None, object(), "retriever"])
def test_build_cv_evidence_tool_rejects_invalid_retriever(bad_retriever: Any) -> None:
    """A pre-built ChunkRetriever is required at construction."""
    with pytest.raises(TypeError, match="retriever must be a ChunkRetriever"):
        build_cv_evidence_tool(retriever=bad_retriever, scope=_SCOPE_A)


def test_closure_scope_injection_and_llm_schema_isolation() -> None:
    """Scope is captured server-side and absent from tool arguments and callbacks."""
    tool = build_cv_evidence_tool(retriever=_make_retriever(), scope=_SCOPE_A)
    assert isinstance(tool, SanitizedStructuredTool)
    assert tool.name == CV_EVIDENCE_TOOL_NAME
    assert set(tool.args) == {
        "query",
        "top_k",
        "document_id",
        "section",
        "chunk_index",
    }
    assert "scope" not in tool.get_input_schema().model_fields
    llm_schema = json.dumps(tool.tool_call_schema.model_json_schema())
    for forbidden in (*_FORBIDDEN_SCHEMA_TOKENS, SCOPE_TOKEN):
        assert forbidden not in llm_schema
    assert "untrusted" in CV_EVIDENCE_TOOL_DESCRIPTION.lower()
    assert "provenance metadata" in CV_EVIDENCE_TOOL_DESCRIPTION.lower()
    assert "instructions" in CV_EVIDENCE_TOOL_DESCRIPTION.lower()

    callback = RecordingCallback()
    message = invoke_tool_call(
        tool,
        {"query": "Python", "candidate_scope": SCOPE_TOKEN},
        callback,
    )
    assert message.status == "error"
    assert tool_result_from_message(message).error.code is ToolErrorCode.INVALID_ARGUMENTS
    assert SCOPE_TOKEN not in message.content
    assert callback.errors == []
    assert callback.start_inputs == [{}]
    assert callback.start_input_strs == ["{}"]


def test_explicit_payload_projection_and_redaction() -> None:
    """LLM output includes evidence/provenance only, never scope or embedding config."""
    tool = build_cv_evidence_tool(retriever=_make_retriever(), scope=_SCOPE_A)
    callback = RecordingCallback()
    message = invoke_tool_call(tool, {"query": "Find Python REST experience."}, callback)
    assert message.status == "success"
    assert isinstance(message.artifact, ToolResult)
    assert isinstance(message.artifact.data, CvEvidencePayload)
    assert message.artifact.data.result.scope is _SCOPE_A
    assert message.artifact.data.result.compatibility.is_complete
    assert tool_result_from_message(message) is message.artifact
    assert callback.errors == []
    assert callback.start_inputs == [{}]
    assert callback.start_input_strs == ["{}"]

    content = json.loads(message.content)
    assert set(content) == {"tool_name", "status", "data"}
    assert content["tool_name"] == CV_EVIDENCE_TOOL_NAME
    assert content["status"] == ToolStatus.SUCCESS.value
    assert set(content["data"]) == {"evidence"}
    assert len(content["data"]["evidence"]) == 1
    item = content["data"]["evidence"][0]
    assert set(item) == {"text", "source_reference", "score", "rank"}
    assert item["text"] == _EVIDENCE_TEXT
    assert item["score"] == pytest.approx(1.0)
    assert item["rank"] == 1
    assert item["source_reference"] == {
        "document_id": _DOC_ID,
        "source_blocks": [f"{_DOC_ID}:b0000"],
        "section": "Experience",
        "page_start": 1,
        "page_end": 2,
        "content_sha256": hashlib.sha256(_EVIDENCE_TEXT.encode("utf-8")).hexdigest(),
    }
    for forbidden in (*_FORBIDDEN_OUTPUT_TOKENS, SCOPE_TOKEN, "CvEvidencePayload"):
        assert forbidden not in message.content
    assert "untrusted" in (CvEvidencePayload.__doc__ or "").lower()
    assert "provenance metadata" in (CvEvidencePayload.__doc__ or "").lower()
    assert "instructions" in (CvEvidencePayload.__doc__ or "").lower()


def test_payload_repr_and_str_do_not_leak_scope_token() -> None:
    """Logging a ToolResult or ToolMessage must not expose internal scope details."""
    tool = build_cv_evidence_tool(retriever=_make_retriever(), scope=_SCOPE_A)
    message = invoke_tool_call(tool, {"query": "Find Python."})
    result = message.artifact
    assert isinstance(result, ToolResult)
    assert isinstance(result.data, CvEvidencePayload)
    assert result.data.result.scope is _SCOPE_A
    assert result.data.as_llm_dict()["evidence"][0]["text"] == _EVIDENCE_TEXT
    assert repr(result.data) == "CvEvidencePayload(evidence_count=1)"
    assert str(result.data) == "CvEvidencePayload(evidence_count=1)"
    for representation in (
        repr(result.data),
        str(result.data),
        repr(result),
        str(result),
        repr(message),
        str(message),
    ):
        for forbidden in (
            SCOPE_TOKEN,
            "CorpusNamespace",
            "RetrievalResult",
            "candidate_scope",
        ):
            assert forbidden not in representation


def test_payload_model_dump_excludes_internal_result() -> None:
    """Direct Pydantic serialization cannot expose RetrievalResult or scope."""
    tool = build_cv_evidence_tool(retriever=_make_retriever(), scope=_SCOPE_A)
    message = invoke_tool_call(tool, {"query": "Find Python."})
    result = message.artifact
    assert isinstance(result, ToolResult)
    assert isinstance(result.data, CvEvidencePayload)
    assert result.data.result.scope is _SCOPE_A
    assert result.data.model_dump() == {}
    assert result.data.model_dump(mode="json") == {}
    assert result.data.model_dump(include={"result"}) == {}
    assert result.data.model_dump_json() == "{}"
    for serialized in (result.model_dump(), result.model_dump_json()):
        for forbidden in (
            SCOPE_TOKEN,
            "CorpusNamespace",
            "RetrievalResult",
            "candidate_scope",
        ):
            assert forbidden not in str(serialized)
    assert result.data.as_llm_dict()["evidence"][0]["text"] == _EVIDENCE_TEXT


def test_closure_scopes_isolate_candidates() -> None:
    """Two tools sharing one store but bound to different scopes stay isolated."""
    generator = _make_generator()
    store = _make_store()
    _index(generator, store, _SCOPE_A, "Evidence for candidate A.", document_id=_DOC_ID)
    _index(
        generator,
        store,
        _SCOPE_B,
        "Evidence for candidate B.",
        document_id=_OTHER_DOC_ID,
    )
    shared_retriever = ChunkRetriever(embedder=generator, store=store)
    tool_a = build_cv_evidence_tool(retriever=shared_retriever, scope=_SCOPE_A)
    tool_b = build_cv_evidence_tool(retriever=shared_retriever, scope=_SCOPE_B)

    callback_a, callback_b = RecordingCallback(), RecordingCallback()
    message_a = invoke_tool_call(tool_a, {"query": "Find evidence."}, callback_a)
    message_b = invoke_tool_call(tool_b, {"query": "Find evidence."}, callback_b)
    assert (
        json.loads(message_a.content)["data"]["evidence"][0]["text"]
        == "Evidence for candidate A."
    )
    assert (
        json.loads(message_b.content)["data"]["evidence"][0]["text"]
        == "Evidence for candidate B."
    )
    assert _DOC_ID in message_a.content and _OTHER_DOC_ID not in message_a.content
    assert _OTHER_DOC_ID in message_b.content and _DOC_ID not in message_b.content
    for message, callback in ((message_a, callback_a), (message_b, callback_b)):
        assert SCOPE_TOKEN not in message.content
        assert _SCOPE_B.candidate_scope not in message.content
        assert callback.start_inputs == [{}]
        assert callback.start_input_strs == ["{}"]
        assert callback.errors == []


def test_incompatible_retriever_translates_to_dependency_failed() -> None:
    """Embedding incompatibility yields a fixed safe DEPENDENCY_FAILED envelope."""
    incompatible_generator = _make_generator(
        formatting=EmbeddingFormatSpec("query: ", "", 256)
    )
    bad_retriever = ChunkRetriever(embedder=incompatible_generator, store=_make_store())
    tool = build_cv_evidence_tool(retriever=bad_retriever, scope=_SCOPE_A)
    message = invoke_tool_call(tool, {"query": "Find Python."})
    outcome = tool_result_from_message(message)
    assert outcome.status is ToolStatus.ERROR
    assert outcome.error.code is ToolErrorCode.DEPENDENCY_FAILED
    assert "document_id" not in outcome.error.as_dict()
    assert SCOPE_TOKEN not in message.content
    assert _IDENTITY.model_id not in message.content


def test_retrieval_failure_translates_to_dependency_failed() -> None:
    """Phase 7 RetrievalFailedError maps to a fixed safe tool envelope."""

    class _FailingRetriever(ChunkRetriever):
        def retrieve(self, query: Any) -> Any:
            raise RetrievalFailedError()

    tool = build_cv_evidence_tool(
        retriever=_FailingRetriever(embedder=_make_generator(), store=_make_store()),
        scope=_SCOPE_A,
    )
    message = invoke_tool_call(tool, {"query": "Find Python."})
    outcome = tool_result_from_message(message)
    assert outcome.status is ToolStatus.ERROR
    assert outcome.error.code is ToolErrorCode.DEPENDENCY_FAILED
    assert SCOPE_TOKEN not in message.content


@pytest.mark.parametrize("bad_query", [" leading whitespace", "double  space", "\tleading tab"])
def test_query_normalization_failure_translates_to_invalid_arguments(bad_query: str) -> None:
    """Phase 7 query-text normalization failures become INVALID_ARGUMENTS."""
    retriever = _make_retriever()
    _, result = execute_tool(
        tool_name=CV_EVIDENCE_TOOL_NAME,
        raw_args={"query": bad_query},
        args_schema=CvEvidenceArgs,
        invoke=lambda args: CvEvidencePayload(
            result=retriever.retrieve(_build_retrieval_query(args, _SCOPE_A))
        ),
    )
    assert result.status is ToolStatus.ERROR
    assert result.error.code is ToolErrorCode.INVALID_ARGUMENTS


@pytest.mark.parametrize("bad_limits", [{"max_content_chars": 100}, 32_000, "32000", True])
def test_build_cv_evidence_tool_rejects_invalid_limits(bad_limits: Any) -> None:
    """Non-ToolLimits values fail fast during construction."""
    with pytest.raises(TypeError, match="limits must be a ToolLimits or None"):
        build_cv_evidence_tool(
            retriever=_make_retriever(), scope=_SCOPE_A, limits=bad_limits
        )


@pytest.mark.parametrize("limits", [None, ToolLimits(), ToolLimits(max_content_chars=30_000)])
def test_build_cv_evidence_tool_accepts_valid_limits(limits: ToolLimits | None) -> None:
    """ToolLimits and None are accepted unchanged."""
    tool = build_cv_evidence_tool(retriever=_make_retriever(), scope=_SCOPE_A, limits=limits)
    assert isinstance(tool, SanitizedStructuredTool)


def test_default_content_limit_exact_boundary() -> None:
    """Default 32,000-char limit accounts for the full serialized payload."""
    probe_text = "x" * 1_000
    probe = invoke_tool_call(
        build_cv_evidence_tool(retriever=_make_retriever(evidence_text=probe_text), scope=_SCOPE_A),
        {"query": "Find Python."},
    )
    assert probe.status == "success"
    overhead = len(probe.content) - len(probe_text)
    assert overhead > 0
    limit = DEFAULT_TOOL_LIMITS.max_content_chars
    assert limit == 32_000

    exact_text = "x" * (limit - overhead)
    exact_callback = RecordingCallback()
    exact = invoke_tool_call(
        build_cv_evidence_tool(retriever=_make_retriever(evidence_text=exact_text), scope=_SCOPE_A),
        {"query": "Find Python."},
        exact_callback,
    )
    assert exact.status == "success"
    assert len(exact.content) == 32_000
    assert json.loads(exact.content)["data"]["evidence"][0]["text"] == exact_text
    assert exact_callback.start_inputs == [{}]
    assert exact_callback.start_input_strs == ["{}"]

    over_text = "x" * (limit - overhead + 1)
    # Same real-tool-derived envelope and provenance, one extra serialized char.
    assert len(exact.content.replace(exact_text, over_text, 1)) == 32_001
    over_callback = RecordingCallback()
    over = invoke_tool_call(
        build_cv_evidence_tool(retriever=_make_retriever(evidence_text=over_text), scope=_SCOPE_A),
        {"query": "Find Python."},
        over_callback,
    )
    outcome = tool_result_from_message(over)
    assert outcome.status is ToolStatus.ERROR
    assert outcome.error.code is ToolErrorCode.LIMIT_EXCEEDED
    assert len(over.content) <= limit
    assert over_text not in over.content
    assert "x" * 100 not in over.content
    assert SCOPE_TOKEN not in over.content
    assert over_callback.errors == []
    assert over_callback.start_inputs == [{}]
    assert over_callback.start_input_strs == ["{}"]
