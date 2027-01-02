"""Unit tests for allow-listed retrieval metadata filters."""

from __future__ import annotations

from dataclasses import replace

import pytest

from backend.schemas.ingestion import SourceType
from backend.schemas.retrieval import (
    FilterField,
    MetadataCondition,
    RetrievalFilter,
)

from conftest import DOC_ID, make_chunk, make_metadata


def test_allow_list_contains_only_chunk_metadata_fields() -> None:
    assert {field.value for field in FilterField} == {
        "document_id",
        "source_type",
        "section",
        "chunk_index",
    }
    assert "candidate_scope" not in {field.value for field in FilterField}
    assert "corpus" not in {field.value for field in FilterField}
    assert "embedding" not in {field.value for field in FilterField}

    for forbidden in ("candidate_scope", "corpus", "embedding", "text", "content_sha256"):
        with pytest.raises(ValueError, match="FilterField"):
            MetadataCondition(forbidden, "value")  # type: ignore[arg-type]


def test_condition_validation_and_sanitized_dict() -> None:
    condition = MetadataCondition(FilterField.SECTION, "Experience")
    assert condition.as_dict() == {"field": "section", "value": "Experience"}
    assert MetadataCondition(FilterField.CHUNK_INDEX, 2).as_dict() == {
        "field": "chunk_index",
        "value": 2,
    }
    assert MetadataCondition(FilterField.DOCUMENT_ID, DOC_ID).as_dict()["value"] == DOC_ID
    assert MetadataCondition(FilterField.SOURCE_TYPE, SourceType.CV.value).as_dict()[
        "value"
    ] == "cv"

    assert MetadataCondition(FilterField.SOURCE_TYPE, SourceType.EMPLOYER.value).as_dict()[
        "value"
    ] == "employer"
    with pytest.raises(ValueError):
        MetadataCondition(FilterField.SOURCE_TYPE, "job_description")
    with pytest.raises(ValueError):
        MetadataCondition(FilterField.DOCUMENT_ID, "not-a-doc-id")
    with pytest.raises(ValueError):
        MetadataCondition(FilterField.SECTION, "")
    with pytest.raises(ValueError):
        MetadataCondition(FilterField.SECTION, "bad\nsection")
    with pytest.raises(ValueError):
        MetadataCondition(FilterField.SECTION, True)
    with pytest.raises(ValueError):
        MetadataCondition(FilterField.CHUNK_INDEX, -1)
    with pytest.raises(ValueError):
        MetadataCondition("section", "Experience")  # type: ignore[arg-type]


def test_filter_conjunction_and_duplicate_field_rejection() -> None:
    chunk = make_chunk(chunk_index=2, section="Experience")
    metadata = make_metadata(chunk)
    conditions = (
        MetadataCondition(FilterField.DOCUMENT_ID, DOC_ID),
        MetadataCondition(FilterField.SOURCE_TYPE, "cv"),
        MetadataCondition(FilterField.SECTION, "Experience"),
        MetadataCondition(FilterField.CHUNK_INDEX, 2),
    )
    filter_ = RetrievalFilter(conditions)
    assert filter_.as_dict()["conditions"] == [item.as_dict() for item in conditions]
    assert filter_.matches(metadata) is True
    assert filter_.matches_dict(metadata.as_dict()) is True
    assert filter_.matches(replace(metadata, section="Skills")) is False
    assert filter_.matches_dict({"document_id": "other"}) is False
    assert RetrievalFilter().matches(metadata) is True

    with pytest.raises(ValueError, match="duplicate"):
        RetrievalFilter((conditions[0], MetadataCondition(FilterField.DOCUMENT_ID, DOC_ID)))
    with pytest.raises(ValueError, match="tuple"):
        RetrievalFilter([conditions[0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="MetadataCondition"):
        RetrievalFilter(("bad",))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        filter_.matches("not-metadata")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        filter_.matches_dict("not-a-mapping")  # type: ignore[arg-type]
