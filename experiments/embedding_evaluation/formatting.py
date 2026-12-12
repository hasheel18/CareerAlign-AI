"""Model-specific input formatting and tokenizer auditing for Phase 3B.

Formatting is keyed by the approved model identifiers from Group 1 and is
purely deterministic: it returns a new string and never mutates dataset text.
Prefixes and input limits come from the official model cards, not guesses.

The tokenizer audit counts tokens on the *formatted* text using an injected
counter. It never truncates: an over-limit input is reported, not shortened.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .models import ROLES, ModelCandidate, Role

MINILM_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
E5_MODEL_ID = "intfloat/e5-small-v2"
BGE_MODEL_ID = "BAAI/bge-small-en-v1.5"

__all__ = [
    "BGE_MODEL_ID",
    "E5_MODEL_ID",
    "FORMAT_SPECS",
    "MINILM_MODEL_ID",
    "FormatSpec",
    "FormattingAudit",
    "TokenAudit",
    "TokenAuditEntry",
    "TokenCounter",
    "audit",
    "audit_texts",
    "format_text",
    "formatter_for",
    "get_spec",
]


@dataclass(frozen=True)
class FormatSpec:
    """Verified formatting rules and input limit for one approved model."""

    model_id: str
    query_prefix: str
    passage_prefix: str
    max_tokens: int
    source_url: str

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(self.query_prefix, str) or not isinstance(self.passage_prefix, str):
            raise ValueError("prefixes must be strings")
        if (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer")
        if not isinstance(self.source_url, str) or not self.source_url.strip():
            raise ValueError("source_url must be a non-empty string")


# MiniLM's card shows raw encode() calls with no instruction and a 256
# word-piece truncation limit. E5 requires "query: "/"passage: " for
# asymmetric retrieval and truncates at 512 tokens. BGE v1.5 recommends the
# query instruction below, adds no instruction to passages, and has a 512
# token sequence length.
FORMAT_SPECS: dict[str, FormatSpec] = {
    MINILM_MODEL_ID: FormatSpec(
        model_id=MINILM_MODEL_ID,
        query_prefix="",
        passage_prefix="",
        max_tokens=256,
        source_url="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2",
    ),
    E5_MODEL_ID: FormatSpec(
        model_id=E5_MODEL_ID,
        query_prefix="query: ",
        passage_prefix="passage: ",
        max_tokens=512,
        source_url="https://huggingface.co/intfloat/e5-small-v2",
    ),
    BGE_MODEL_ID: FormatSpec(
        model_id=BGE_MODEL_ID,
        query_prefix="Represent this sentence for searching relevant passages: ",
        passage_prefix="",
        max_tokens=512,
        source_url="https://huggingface.co/BAAI/bge-small-en-v1.5",
    ),
}


def get_spec(model: str | ModelCandidate) -> FormatSpec:
    """Return the verified spec for a model ID or Group 1 candidate."""
    if isinstance(model, ModelCandidate):
        model_id = model.model_id
    elif isinstance(model, str):
        model_id = model
    else:
        raise TypeError("model must be a model ID string or ModelCandidate")
    try:
        return FORMAT_SPECS[model_id]
    except KeyError:
        raise KeyError(f"no formatting spec for model: {model_id}") from None


def format_text(text: str, role: Role, *, spec: FormatSpec) -> str:
    """Apply the model's exact role-specific prefix to a copy of ``text``."""
    if not isinstance(spec, FormatSpec):
        raise TypeError("spec must be a FormatSpec")
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        raise ValueError("text must not be empty")
    prefix = spec.query_prefix if role == "query" else spec.passage_prefix
    return prefix + text


def formatter_for(model: str | ModelCandidate):
    """Return a deterministic ``(text, role) -> text`` callable for a model."""
    spec = get_spec(model)

    def formatter(text: str, role: Role) -> str:
        return format_text(text, role, spec=spec)

    return formatter


@runtime_checkable
class TokenCounter(Protocol):
    """Injectable token counter; real tokenizers are wrapped by later groups."""

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens for ``text`` without truncating it."""
        ...


@dataclass(frozen=True)
class TokenAuditEntry:
    """Token count for one formatted input, with its original text retained."""

    item_id: str
    role: Role
    original_text: str
    formatted_text: str
    token_count: int
    max_tokens: int

    @property
    def is_over_limit(self) -> bool:
        """Whether the formatted input exceeds the verified model limit."""
        return self.token_count > self.max_tokens

    @property
    def would_truncate(self) -> bool:
        """Whether a real model would truncate this input at inference time."""
        return self.is_over_limit

    def as_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "role": self.role,
            "original_text": self.original_text,
            "formatted_text": self.formatted_text,
            "token_count": self.token_count,
            "max_tokens": self.max_tokens,
            "is_over_limit": self.is_over_limit,
        }


@dataclass(frozen=True)
class TokenAudit:
    """Structured audit result for one role of one model."""

    model_id: str
    role: Role
    max_tokens: int
    entries: tuple[TokenAuditEntry, ...]

    @property
    def count(self) -> int:
        return len(self.entries)

    @property
    def over_limit_entries(self) -> tuple[TokenAuditEntry, ...]:
        return tuple(entry for entry in self.entries if entry.is_over_limit)

    @property
    def max_token_count(self) -> int:
        return max((entry.token_count for entry in self.entries), default=0)

    @property
    def min_token_count(self) -> int:
        return min((entry.token_count for entry in self.entries), default=0)

    @property
    def is_clean(self) -> bool:
        """Whether every formatted input fits within the verified limit."""
        return not self.over_limit_entries

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "role": self.role,
            "max_tokens": self.max_tokens,
            "count": self.count,
            "over_limit_count": len(self.over_limit_entries),
            "max_token_count": self.max_token_count,
            "min_token_count": self.min_token_count,
            "is_clean": self.is_clean,
            "entries": [entry.as_dict() for entry in self.entries],
        }


@dataclass(frozen=True)
class FormattingAudit:
    """Query and passage audits for one model and tokenizer."""

    queries: TokenAudit
    passages: TokenAudit

    @property
    def model_id(self) -> str:
        return self.queries.model_id

    @property
    def is_clean(self) -> bool:
        return self.queries.is_clean and self.passages.is_clean

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "is_clean": self.is_clean,
            "queries": self.queries.as_dict(),
            "passages": self.passages.as_dict(),
        }


def _count_tokens(tokenizer: TokenCounter, text: str, item_id: str) -> int:
    count_tokens = getattr(tokenizer, "count_tokens", None)
    if not callable(count_tokens):
        raise TypeError("tokenizer must provide count_tokens(text) -> int")
    count = count_tokens(text)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"tokenizer returned an invalid count for {item_id}: {count!r}")
    return count


def audit_texts(
    items: Any,
    *,
    role: Role,
    model: str | ModelCandidate,
    tokenizer: TokenCounter,
) -> TokenAudit:
    """Audit formatted token counts for ``(item_id, text)`` pairs."""
    spec = get_spec(model)
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    if isinstance(items, (str, bytes)):
        raise TypeError("items must be a sequence of (item_id, text) pairs")
    entries: list[TokenAuditEntry] = []
    seen_ids: set[str] = set()
    for pair in items:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("each item must be an (item_id, text) pair")
        item_id, text = pair
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("item_id must be a non-empty string")
        if item_id in seen_ids:
            raise ValueError(f"duplicate item_id: {item_id}")
        seen_ids.add(item_id)
        formatted = format_text(text, role, spec=spec)
        entries.append(
            TokenAuditEntry(
                item_id=item_id,
                role=role,
                original_text=text,
                formatted_text=formatted,
                token_count=_count_tokens(tokenizer, formatted, item_id),
                max_tokens=spec.max_tokens,
            )
        )
    return TokenAudit(
        model_id=spec.model_id,
        role=role,
        max_tokens=spec.max_tokens,
        entries=tuple(entries),
    )


def audit(
    queries: Any,
    passages: Any,
    *,
    model: str | ModelCandidate,
    tokenizer: TokenCounter,
) -> FormattingAudit:
    """Audit formatted queries and passages without changing dataset text."""
    return FormattingAudit(
        queries=audit_texts(queries, role="query", model=model, tokenizer=tokenizer),
        passages=audit_texts(passages, role="passage", model=model, tokenizer=tokenizer),
    )
