"""Secure collection of public employer website content."""

from __future__ import annotations

from .errors import EmployerCollectionError, EmployerCollectionErrorCode
from .fetcher import SafeHttpPageFetcher
from .ports import CollectedPage, PageFetcher
from .urls import ValidatedUrl, validate_public_url, validate_redirect_target

__all__ = [
    "CollectedPage",
    "EmployerCollectionError",
    "EmployerCollectionErrorCode",
    "PageFetcher",
    "SafeHttpPageFetcher",
    "ValidatedUrl",
    "validate_public_url",
    "validate_redirect_target",
]
