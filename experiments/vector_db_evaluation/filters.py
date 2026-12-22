"""Metadata filtering over existing Phase 3 passage fields only.

Filtering is a separate evaluation track: it selects an eligible corpus from
dataset metadata and never changes relevance judgments or the original dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from experiments.embedding_evaluation.dataset import CorpusPassage

from .vectors import FrozenVectorSet

FilterField = Literal["category", "source_profile_id"]
FILTER_FIELDS: tuple[FilterField, ...] = ("category", "source_profile_id")

__all__ = ["FILTER_FIELDS", "FieldCondition", "FilterField", "MetadataFilter"]


@dataclass(frozen=True)
class FieldCondition:
    """Equality condition on one filterable metadata field."""

    field: FilterField
    value: str

    def __post_init__(self) -> None:
        if self.field not in FILTER_FIELDS:
            raise ValueError(f"filter field must be one of {FILTER_FIELDS}")
        if not isinstance(self.value, str) or not self.value.strip():
            raise ValueError("filter value must be a non-empty string")

    def as_dict(self) -> dict[str, str]:
        """Return the condition as plain strings."""
        return {"field": self.field, "value": self.value}


@dataclass(frozen=True)
class MetadataFilter:
    """Conjunction of field conditions; an empty filter selects every passage."""

    conditions: tuple[FieldCondition, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.conditions, tuple):
            raise ValueError("conditions must be a tuple")
        seen: set[FilterField] = set()
        for condition in self.conditions:
            if not isinstance(condition, FieldCondition):
                raise ValueError("conditions must contain FieldCondition objects")
            if condition.field in seen:
                raise ValueError(f"duplicate filter field: {condition.field}")
            seen.add(condition.field)

    def matches(self, values: Any) -> bool:
        """Return whether a metadata object satisfies every condition."""
        return all(getattr(values, condition.field) == condition.value for condition in self.conditions)

    def eligible_ids(self, vectors: FrozenVectorSet) -> frozenset[str]:
        """Return passage IDs eligible under this filter from frozen metadata."""
        if not isinstance(vectors, FrozenVectorSet):
            raise TypeError("vectors must be a FrozenVectorSet")
        return frozenset(
            passage_id
            for passage_id, metadata in zip(vectors.passage_ids, vectors.passage_metadata)
            if self.matches(metadata)
        )

    def eligible_ids_from_corpus(self, corpus: tuple[CorpusPassage, ...]) -> frozenset[str]:
        """Return passage IDs eligible under this filter from dataset passages."""
        if not isinstance(corpus, tuple):
            raise TypeError("corpus must be a tuple")
        return frozenset(
            passage.passage_id for passage in corpus if self.matches(passage)
        )

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {"conditions": [item.as_dict() for item in self.conditions]}
