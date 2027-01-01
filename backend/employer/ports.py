"""Narrow ports for injectable, safe public employer page collection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .urls import ValidatedUrl

__all__ = ["CollectedPage", "PageFetcher"]


@dataclass(frozen=True)
class CollectedPage:
    """One successfully collected public page, bounded in size and hashed."""

    source_url: str
    content: bytes
    content_type: str
    status_code: int
    content_sha256: str

    def __repr__(self) -> str:
        """Avoid emitting raw page bytes in logs or diagnostics."""
        return (
            f"CollectedPage(source_url={self.source_url!r}, "
            f"byte_length={len(self.content)}, "
            f"content_sha256={self.content_sha256!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()


@runtime_checkable
class PageFetcher(Protocol):
    """Fetch one already validated public URL under safe transport controls."""

    def fetch(self, url: ValidatedUrl) -> CollectedPage: ...
