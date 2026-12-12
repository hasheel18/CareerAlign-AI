"""Offline tests for the Phase 3B embedding model interface.

No test loads model weights, accesses Hugging Face, or performs real inference.
The loader is exercised only with stub backend modules installed in sys.modules.
"""

from __future__ import annotations

import subprocess
import sys
import types
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.embedding_evaluation.models import (  # noqa: E402
    CANDIDATE_MODELS,
    ROLES,
    CpuExecutionConfig,
    EmbeddingModel,
    ModelCandidate,
    SentenceTransformerEmbeddingModel,
    get_candidate,
    load_model,
    require_resolved_revision,
    with_resolved_revision,
)

# Deliberately not a commit hash: it is a placeholder for explicit configuration.
SYNTHETIC_REVISION = "synthetic-revision"


def test_candidate_identifiers_are_exactly_the_approved_three() -> None:
    assert [(item.candidate_id, item.model_id) for item in CANDIDATE_MODELS] == [
        ("all-minilm-l6-v2", "sentence-transformers/all-MiniLM-L6-v2"),
        ("e5-small-v2", "intfloat/e5-small-v2"),
        ("bge-small-en-v1.5", "BAAI/bge-small-en-v1.5"),
    ]
    assert len({item.candidate_id for item in CANDIDATE_MODELS}) == 3
    assert len({item.model_id for item in CANDIDATE_MODELS}) == 3


def test_candidate_revisions_are_unresolved_by_default() -> None:
    assert all(item.revision is None for item in CANDIDATE_MODELS)
    assert all(not item.is_revision_resolved for item in CANDIDATE_MODELS)


def test_get_candidate_uses_the_stable_identifier() -> None:
    assert get_candidate("e5-small-v2") is CANDIDATE_MODELS[1]
    with pytest.raises(KeyError, match="unknown candidate_id"):
        get_candidate("missing")


def test_model_candidate_is_immutable() -> None:
    with pytest.raises(FrozenInstanceError):
        CANDIDATE_MODELS[0].model_id = "changed"  # type: ignore[misc]


def test_model_candidate_rejects_blank_identifiers() -> None:
    with pytest.raises(ValueError, match="candidate_id"):
        ModelCandidate("", "some/model")
    with pytest.raises(ValueError, match="model_id"):
        ModelCandidate("key", "   ")


def test_model_candidate_rejects_invalid_revision() -> None:
    with pytest.raises(ValueError, match="revision"):
        ModelCandidate("key", "some/model", revision="")
    with pytest.raises(ValueError, match="revision"):
        ModelCandidate("key", "some/model", revision=123)  # type: ignore[arg-type]


def test_resolved_revision_is_explicit_and_non_mutating() -> None:
    original = CANDIDATE_MODELS[0]
    resolved = with_resolved_revision(original, SYNTHETIC_REVISION)

    assert original.revision is None
    assert resolved.revision == SYNTHETIC_REVISION
    assert resolved.is_revision_resolved
    assert require_resolved_revision(resolved) == SYNTHETIC_REVISION
    with pytest.raises(ValueError, match="revision"):
        with_resolved_revision(original, "  ")


def test_require_resolved_revision_rejects_unresolved_or_invalid_input() -> None:
    with pytest.raises(ValueError, match="unresolved"):
        require_resolved_revision(CANDIDATE_MODELS[0])
    with pytest.raises(TypeError, match="ModelCandidate"):
        require_resolved_revision("not a candidate")  # type: ignore[arg-type]


def test_cpu_execution_config_defaults_and_validation() -> None:
    config = CpuExecutionConfig()
    assert config.device == "cpu"
    assert config.threads is None

    with pytest.raises(ValueError, match="CPU"):
        CpuExecutionConfig(device="cuda")  # type: ignore[arg-type]
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="threads"):
            CpuExecutionConfig(threads=invalid)  # type: ignore[arg-type]


class _ConformingModel:
    """Minimal fake satisfying the neutral embedding interface."""

    def __init__(self) -> None:
        self._candidate = CANDIDATE_MODELS[0]
        self._execution = CpuExecutionConfig()

    @property
    def candidate(self) -> ModelCandidate:
        return self._candidate

    @property
    def execution(self) -> CpuExecutionConfig:
        return self._execution

    def encode(self, texts: Any, *, role: str) -> np.ndarray:
        return np.zeros((len(texts), 3))


class _IncompleteModel:
    """Has identity only; must not satisfy the protocol."""

    candidate = CANDIDATE_MODELS[0]


def test_protocol_accepts_conforming_fake_and_rejects_incomplete() -> None:
    assert ROLES == ("query", "passage")
    assert isinstance(_ConformingModel(), EmbeddingModel)
    assert not isinstance(_IncompleteModel(), EmbeddingModel)
    assert not isinstance(object(), EmbeddingModel)


class _RecordingBackend:
    """Stub backend that records neutral encode arguments."""

    def __init__(self, vectors: np.ndarray | None = None) -> None:
        self.calls: list[tuple[list[str], bool, str]] = []
        self._vectors = vectors

    def encode(
        self,
        texts: list[str],
        *,
        convert_to_numpy: bool,
        device: str,
    ) -> np.ndarray:
        self.calls.append((list(texts), convert_to_numpy, device))
        if self._vectors is not None:
            return self._vectors
        return np.ones((len(texts), 4))


def _adapter(
    backend: _RecordingBackend,
    formatter: Any = None,
) -> SentenceTransformerEmbeddingModel:
    return SentenceTransformerEmbeddingModel(
        CANDIDATE_MODELS[0],
        backend,
        CpuExecutionConfig(),
        formatter,
    )


def test_adapter_exposes_candidate_and_cpu_execution() -> None:
    model = _adapter(_RecordingBackend())
    assert model.candidate is CANDIDATE_MODELS[0]
    assert model.execution.device == "cpu"
    assert isinstance(model, EmbeddingModel)


def test_adapter_distinguishes_query_and_passage_roles() -> None:
    backend = _RecordingBackend()
    model = _adapter(backend, formatter=lambda text, role: f"{role}:{text}")

    query_vectors = model.encode(["find APIs"], role="query")
    passage_vectors = model.encode(["built APIs"], role="passage")

    assert backend.calls == [
        (["query:find APIs"], True, "cpu"),
        (["passage:built APIs"], True, "cpu"),
    ]
    assert query_vectors.shape == (1, 4)
    assert passage_vectors.shape == (1, 4)


def test_adapter_default_formatter_keeps_text_unchanged() -> None:
    backend = _RecordingBackend()
    _adapter(backend).encode(["plain text"], role="query")
    assert backend.calls == [(["plain text"], True, "cpu")]


def test_adapter_rejects_unknown_role() -> None:
    with pytest.raises(ValueError, match="role"):
        _adapter(_RecordingBackend()).encode(["text"], role="document")  # type: ignore[arg-type]


@pytest.mark.parametrize("texts", ["single string", [], ["ok", 3], ["   "]])
def test_adapter_rejects_invalid_texts(texts: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        _adapter(_RecordingBackend()).encode(texts, role="query")


@pytest.mark.parametrize(
    "vectors",
    [
        np.array([1.0, 2.0]),
        np.array([[np.nan, 1.0]]),
        np.array([["x", "y"]]),
    ],
)
def test_adapter_rejects_malformed_backend_output(vectors: np.ndarray) -> None:
    model = _adapter(_RecordingBackend(vectors))
    with pytest.raises(ValueError, match="backend"):
        model.encode(["text"], role="query")


def test_adapter_rejects_invalid_formatter_output() -> None:
    model = _adapter(_RecordingBackend(), formatter=lambda text, role: "")
    with pytest.raises(ValueError, match="formatter"):
        model.encode(["text"], role="query")


def test_adapter_rejects_invalid_constructor_arguments() -> None:
    with pytest.raises(TypeError, match="candidate"):
        SentenceTransformerEmbeddingModel("x", _RecordingBackend(), CpuExecutionConfig())
    with pytest.raises(TypeError, match="execution"):
        SentenceTransformerEmbeddingModel(
            CANDIDATE_MODELS[0], _RecordingBackend(), "cpu"  # type: ignore[arg-type]
        )


def test_module_import_does_not_import_model_backends() -> None:
    code = (
        "import sys; "
        "from experiments.embedding_evaluation import models; "
        "print(sorted(n for n in ('sentence_transformers', 'torch') if n in sys.modules))"
    )
    output = subprocess.check_output(
        [sys.executable, "-c", code],
        cwd=str(_REPOSITORY_ROOT),
        text=True,
    )
    assert output.strip() == "[]"


def test_load_model_refuses_unresolved_revision_before_backend_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)
    with pytest.raises(ValueError, match="unresolved"):
        load_model(CANDIDATE_MODELS[0])
    assert "sentence_transformers" not in sys.modules


def _install_stub_backend(
    monkeypatch: pytest.MonkeyPatch,
    captured: dict[str, Any],
) -> None:
    class FakeSentenceTransformer:
        def __init__(self, model_id: str, **kwargs: Any) -> None:
            captured["model_id"] = model_id
            captured["kwargs"] = kwargs

        def encode(
            self,
            texts: list[str],
            *,
            convert_to_numpy: bool,
            device: str,
        ) -> np.ndarray:
            captured["encode"] = (list(texts), convert_to_numpy, device)
            return np.zeros((len(texts), 3))

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_load_model_builds_cpu_adapter_from_stub_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    _install_stub_backend(monkeypatch, captured)
    candidate = with_resolved_revision(CANDIDATE_MODELS[0], SYNTHETIC_REVISION)

    model = load_model(candidate)

    assert isinstance(model, EmbeddingModel)
    assert model.candidate is candidate
    assert model.execution.device == "cpu"
    assert captured["model_id"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert captured["kwargs"] == {"revision": SYNTHETIC_REVISION, "device": "cpu"}

    result = model.encode(["alpha", "beta"], role="passage")
    assert result.shape == (2, 3)
    assert captured["encode"] == (["alpha", "beta"], True, "cpu")


def test_load_model_applies_cpu_thread_setting_from_stub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    _install_stub_backend(monkeypatch, captured)
    thread_calls: list[int] = []
    torch_module = types.ModuleType("torch")
    torch_module.set_num_threads = thread_calls.append
    monkeypatch.setitem(sys.modules, "torch", torch_module)

    candidate = with_resolved_revision(CANDIDATE_MODELS[2], SYNTHETIC_REVISION)
    model = load_model(candidate, execution=CpuExecutionConfig(threads=2))

    assert thread_calls == [2]
    assert model.execution.threads == 2
    assert captured["kwargs"]["device"] == "cpu"


def test_load_model_rejects_invalid_configuration() -> None:
    with pytest.raises(TypeError, match="ModelCandidate"):
        load_model("not a candidate")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="CpuExecutionConfig"):
        load_model(
            with_resolved_revision(CANDIDATE_MODELS[0], SYNTHETIC_REVISION),
            execution="cpu",  # type: ignore[arg-type]
        )
