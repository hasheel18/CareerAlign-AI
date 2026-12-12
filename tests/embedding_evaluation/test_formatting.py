"""Offline tests for Phase 3B model formatting and tokenizer auditing.

All tokenizers are fakes. No model, tokenizer, or dataset download occurs and
no real inference is performed.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

# pytest's default import mode does not add the repository root to sys.path.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from experiments.embedding_evaluation.formatting import (  # noqa: E402
    BGE_MODEL_ID,
    E5_MODEL_ID,
    FORMAT_SPECS,
    MINILM_MODEL_ID,
    FormatSpec,
    audit,
    audit_texts,
    format_text,
    formatter_for,
    get_spec,
)
from experiments.embedding_evaluation.models import CANDIDATE_MODELS  # noqa: E402


class _WordCounter:
    """Fake tokenizer: whitespace token count with optional forced values."""

    def __init__(self, forced: dict[str, int] | None = None) -> None:
        self.calls: list[str] = []
        self._forced = forced or {}

    def count_tokens(self, text: str) -> int:
        self.calls.append(text)
        return self._forced.get(text, len(text.split()))


def test_specs_cover_exactly_the_three_approved_models() -> None:
    assert set(FORMAT_SPECS) == {MINILM_MODEL_ID, E5_MODEL_ID, BGE_MODEL_ID}
    assert all(spec.source_url.startswith("https://huggingface.co/") for spec in FORMAT_SPECS.values())


def test_verified_input_limits_match_model_cards() -> None:
    assert get_spec(MINILM_MODEL_ID).max_tokens == 256
    assert get_spec(E5_MODEL_ID).max_tokens == 512
    assert get_spec(BGE_MODEL_ID).max_tokens == 512


def test_get_spec_accepts_model_id_and_group1_candidate() -> None:
    assert get_spec(E5_MODEL_ID) is get_spec(CANDIDATE_MODELS[1])
    assert get_spec(BGE_MODEL_ID) is get_spec(CANDIDATE_MODELS[2])
    assert get_spec(MINILM_MODEL_ID) is get_spec(CANDIDATE_MODELS[0])


def test_get_spec_rejects_unknown_and_invalid_models() -> None:
    with pytest.raises(KeyError, match="no formatting spec"):
        get_spec("unknown/model")
    with pytest.raises(TypeError, match="model ID string or ModelCandidate"):
        get_spec(123)  # type: ignore[arg-type]


@pytest.mark.parametrize("role", ["query", "passage"])
def test_minilm_uses_identity_formatting(role: str) -> None:
    assert format_text("Built REST services.", role, spec=get_spec(MINILM_MODEL_ID)) == (
        "Built REST services."
    )


def test_e5_query_prefix_is_exact() -> None:
    result = format_text("find APIs", "query", spec=get_spec(E5_MODEL_ID))
    assert result == "query: find APIs"
    assert result.count("query: ") == 1


def test_e5_passage_prefix_is_exact() -> None:
    result = format_text("built APIs", "passage", spec=get_spec(E5_MODEL_ID))
    assert result == "passage: built APIs"
    assert result.count("passage: ") == 1


def test_bge_query_instruction_is_exact() -> None:
    instruction = "Represent this sentence for searching relevant passages: "
    result = format_text("find APIs", "query", spec=get_spec(BGE_MODEL_ID))
    assert result == instruction + "find APIs"
    assert result.count(instruction) == 1


@pytest.mark.parametrize("model_id", [MINILM_MODEL_ID, BGE_MODEL_ID])
def test_models_without_passage_instruction_are_identity(model_id: str) -> None:
    assert format_text("built APIs", "passage", spec=get_spec(model_id)) == "built APIs"


def test_formatting_is_deterministic_and_repeatable() -> None:
    spec = get_spec(E5_MODEL_ID)
    first = format_text("same text", "query", spec=spec)
    second = format_text("same text", "query", spec=spec)
    assert first == second == "query: same text"
    assert spec.query_prefix == "query: "


def test_formatter_for_is_a_deterministic_callable() -> None:
    formatter = formatter_for(CANDIDATE_MODELS[1])
    assert formatter("alpha", "query") == "query: alpha"
    assert formatter("alpha", "passage") == "passage: alpha"
    assert formatter("alpha", "query") == formatter("alpha", "query")


def test_format_text_rejects_invalid_inputs() -> None:
    spec = get_spec(E5_MODEL_ID)
    with pytest.raises(TypeError, match="spec must be a FormatSpec"):
        format_text("text", "query", spec="not a spec")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="role must be one of"):
        format_text("text", "document", spec=spec)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="text must be a string"):
        format_text(123, "query", spec=spec)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="text must not be empty"):
        format_text("   ", "query", spec=spec)


def test_format_spec_rejects_invalid_values() -> None:
    valid = {
        "model_id": "some/model",
        "query_prefix": "",
        "passage_prefix": "",
        "max_tokens": 8,
        "source_url": "https://example.invalid/model",
    }
    with pytest.raises(ValueError, match="max_tokens"):
        FormatSpec(**{**valid, "max_tokens": 0})
    with pytest.raises(ValueError, match="source_url"):
        FormatSpec(**{**valid, "source_url": ""})


def test_audit_counts_tokens_on_formatted_text() -> None:
    counter = _WordCounter()
    result = audit_texts([("Q1", "alpha beta")], role="query", model=E5_MODEL_ID, tokenizer=counter)

    assert counter.calls == ["query: alpha beta"]
    assert result.entries[0].token_count == 3
    assert result.entries[0].formatted_text == "query: alpha beta"


def test_audit_within_limit_is_clean() -> None:
    counter = _WordCounter()
    result = audit_texts(
        [("Q1", "alpha beta"), ("Q2", "gamma")],
        role="query",
        model=MINILM_MODEL_ID,
        tokenizer=counter,
    )
    assert result.is_clean
    assert result.over_limit_entries == ()
    assert result.max_token_count == 2
    assert result.min_token_count == 1
    assert result.count == 2


def test_audit_at_limit_is_not_over_limit() -> None:
    counter = _WordCounter({"passage: alpha": 512})
    result = audit_texts(
        [("P1", "alpha")],
        role="passage",
        model=E5_MODEL_ID,
        tokenizer=counter,
    )
    assert not result.entries[0].is_over_limit
    assert result.is_clean


def test_audit_reports_over_limit_inputs_without_truncating() -> None:
    counter = _WordCounter({"query: long text": 513})
    result = audit_texts(
        [("Q1", "short"), ("Q2", "long text")],
        role="query",
        model=E5_MODEL_ID,
        tokenizer=counter,
    )

    over = result.over_limit_entries
    assert len(over) == 1
    assert over[0].item_id == "Q2"
    assert over[0].token_count == 513
    assert over[0].max_tokens == 512
    assert over[0].is_over_limit
    assert over[0].would_truncate
    assert over[0].formatted_text == "query: long text"
    assert not result.is_clean
    assert result.max_token_count == 513


def test_audit_preserves_original_dataset_text() -> None:
    original = [("P1", "Built REST services.")]
    counter = _WordCounter()
    result = audit_texts(original, role="passage", model=BGE_MODEL_ID, tokenizer=counter)

    assert original == [("P1", "Built REST services.")]
    assert result.entries[0].original_text == "Built REST services."
    assert result.entries[0].formatted_text == "Built REST services."


@pytest.mark.parametrize("invalid", [-1, True, 1.5, "3", None])
def test_audit_rejects_invalid_tokenizer_counts(invalid: Any) -> None:
    class BadCounter:
        def count_tokens(self, text: str) -> Any:
            return invalid

    with pytest.raises(ValueError, match="invalid count"):
        audit_texts([("Q1", "text")], role="query", model=E5_MODEL_ID, tokenizer=BadCounter())


def test_audit_rejects_missing_tokenizer_interface() -> None:
    with pytest.raises(TypeError, match="count_tokens"):
        audit_texts([("Q1", "text")], role="query", model=E5_MODEL_ID, tokenizer=object())


@pytest.mark.parametrize(
    "items",
    [
        "not pairs",
        [("Q1",)],
        [("Q1", 3)],
        [("", "text")],
        [("Q1", "a"), ("Q1", "b")],
    ],
)
def test_audit_rejects_invalid_items(items: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        audit_texts(items, role="query", model=E5_MODEL_ID, tokenizer=_WordCounter())


def test_audit_empty_items_returns_clean_result() -> None:
    result = audit_texts([], role="query", model=E5_MODEL_ID, tokenizer=_WordCounter())
    assert result.count == 0
    assert result.is_clean
    assert result.max_token_count == 0
    assert result.min_token_count == 0


def test_audit_combines_queries_and_passages() -> None:
    report = audit(
        [("Q1", "alpha")],
        [("P1", "beta")],
        model=E5_MODEL_ID,
        tokenizer=_WordCounter(),
    )
    assert report.model_id == E5_MODEL_ID
    assert report.is_clean
    assert report.queries.entries[0].formatted_text == "query: alpha"
    assert report.passages.entries[0].formatted_text == "passage: beta"
    assert report.as_dict()["queries"]["count"] == 1


def test_importing_formatting_does_not_import_model_backends() -> None:
    code = (
        "import sys; "
        "from experiments.embedding_evaluation import formatting; "
        "print(sorted(n for n in ('sentence_transformers', 'torch', 'huggingface_hub') "
        "if n in sys.modules))"
    )
    output = subprocess.check_output(
        [sys.executable, "-c", code],
        cwd=str(_REPOSITORY_ROOT),
        text=True,
    )
    assert output.strip() == "[]"
