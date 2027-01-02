"""Strict URL, DNS, and redirect validation for public employer pages.

Validation is fail-closed and SSRF-focused: every DNS answer is checked against
prohibited address ranges, and a single validated IP is returned for connection
pinning by ``SafeHttpPageFetcher``. Domain allowlisting and pre-resolved DNS
answers are server-owned.

DNS and deadline discipline: blocking ``socket.getaddrinfo`` cannot be
interrupted inside a total deadline without leaving an unbounded resolver
operation running. Production collection therefore requires a pre-resolved
``DnsPolicy``; ``validate_public_url`` refuses to combine a deadline with the
blocking system resolver. With ``DnsPolicy``, no DNS syscall occurs during the
deadline and every policy lookup is checked against that absolute deadline.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import time
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from urllib.parse import urljoin, urlsplit, urlunsplit

from .errors import (
    EmployerCollectionError,
    EmployerCollectionErrorCode,
    raise_collection_error,
)

MAX_URL_CHARS = 2_048
MAX_HOST_CHARS = 253
ALLOWED_SCHEMES = frozenset({"http", "https"})
DEFAULT_ALLOWED_PORTS = frozenset({80, 443})
_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_LINK_LOCAL = ipaddress.ip_network("169.254.0.0/16")
_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")
Resolver = Callable[[str], Sequence[str]]

__all__ = [
    "ALLOWED_SCHEMES",
    "DEFAULT_ALLOWED_PORTS",
    "DnsPolicy",
    "MAX_HOST_CHARS",
    "MAX_URL_CHARS",
    "ValidatedUrl",
    "is_domain_allowed",
    "normalize_allowed_domains",
    "validate_public_url",
    "validate_redirect_target",
    "validate_resolved_ips",
]


class _UnsafeUrlError(Exception):
    """Internal-only detail carrier; translated to sanitized collection errors."""


def _reject(detail: str) -> None:
    raise _UnsafeUrlError(detail)


def _has_unsafe_chars(raw: str) -> bool:
    """Reject controls, bidi/format overrides, and whitespace in any URL field."""
    return any(
        ord(char) < 33
        or ord(char) == 127
        or unicodedata.category(char)[0] in {"C", "Z"}
        for char in raw
    )


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise_collection_error(EmployerCollectionErrorCode.TIMEOUT)


@dataclass(frozen=True)
class DnsPolicy:
    """Server-owned, pre-resolved host -> public IP answers.

    ``SafeHttpPageFetcher`` uses only this non-blocking resolver during
    collection so no unbounded ``socket.getaddrinfo`` call can occur inside its
    deadline. ``deadline`` is checked before and after the lookup. ``answers``
    is copied into a read-only mapping of immutable tuples at construction;
    ``expires_at`` is an optional ``time.monotonic()`` deadline checked on every
    resolve. Prohibited-address validation remains at fetch time.
    """

    answers: Mapping[str, Sequence[str]]
    expires_at: float | None = None

    def __post_init__(self) -> None:
        try:
            if not isinstance(self.answers, Mapping):
                raise_collection_error(
                    EmployerCollectionErrorCode.ALLOWLIST_DENIED
                )
            normalized: dict[str, tuple[str, ...]] = {}
            for raw_host, raw_answers in self.answers.items():
                host = _normalize_host(raw_host)
                if host in normalized:
                    raise_collection_error(EmployerCollectionErrorCode.INVALID_URL)
                if isinstance(raw_answers, (str, bytes)) or not isinstance(
                    raw_answers, Sequence
                ):
                    raise_collection_error(
                        EmployerCollectionErrorCode.BLOCKED_ADDRESS
                    )
                # Canonicalize syntax only; prohibited ranges are rejected at
                # fetch time by validate_resolved_ips().
                ips = tuple(str(_parse_pinned_ip(raw)) for raw in raw_answers)
                normalized[host] = ips
            object.__setattr__(self, "answers", MappingProxyType(normalized))
            if self.expires_at is not None:
                if (
                    isinstance(self.expires_at, bool)
                    or not isinstance(self.expires_at, (int, float))
                    or self.expires_at <= 0
                ):
                    raise_collection_error(EmployerCollectionErrorCode.TIMEOUT)
                object.__setattr__(self, "expires_at", float(self.expires_at))
        except _UnsafeUrlError as exc:
            raise_collection_error(EmployerCollectionErrorCode.INVALID_URL, cause=exc)
        except EmployerCollectionError:
            raise
        except Exception as exc:
            raise_collection_error(
                EmployerCollectionErrorCode.ALLOWLIST_DENIED, cause=exc
            )

    def resolve(self, host: str, *, deadline: float | None = None) -> Sequence[str]:
        """Return pre-resolved IP strings for ``host`` (empty if unknown)."""
        _check_deadline(deadline)
        if self.expires_at is not None and time.monotonic() >= self.expires_at:
            raise_collection_error(EmployerCollectionErrorCode.BLOCKED_ADDRESS)
        answers = self.answers.get(host, ())
        _check_deadline(deadline)
        return answers


@dataclass(frozen=True)
class ValidatedUrl:
    """A public URL with an already validated, pinned IP address.

    All invariants are enforced during construction: scheme, IDNA hostname,
    allowed port, canonical URL/host/port consistency, original/url equality,
    and canonical public pinned-IP validity. Construction fails closed on any
    malformed, forged, or inconsistent field.
    """

    original: str
    url: str
    host: str
    port: int
    pinned_ip: str

    def __post_init__(self) -> None:
        try:
            if not all(
                isinstance(value, str)
                for value in (self.original, self.url, self.host, self.pinned_ip)
            ):
                _reject("invalid field type")
            if (
                isinstance(self.port, bool)
                or not isinstance(self.port, int)
                or self.port not in DEFAULT_ALLOWED_PORTS
            ):
                _reject("invalid port")
            joined = self.original + self.url + self.host + self.pinned_ip
            if _has_unsafe_chars(joined):
                _reject("control character")
            if (
                len(self.original) > MAX_URL_CHARS
                or len(self.url) > MAX_URL_CHARS
                or len(self.host) > MAX_HOST_CHARS
                or len(self.pinned_ip) > 64
            ):
                _reject("value too long")
            original_scheme, original_host, original_port, original_canonical = (
                _parse_url_shape(self.original)
            )
            url_scheme, url_host, url_port, url_canonical = _parse_url_shape(self.url)
            if self.url != url_canonical:
                _reject("non-canonical URL")
            if (
                original_scheme != url_scheme
                or original_host != self.host
                or url_host != self.host
                or original_port != self.port
                or url_port != self.port
                or original_canonical != url_canonical
            ):
                _reject("URL, host, port, or original are inconsistent")
        except _UnsafeUrlError as exc:
            raise_collection_error(
                EmployerCollectionErrorCode.INVALID_URL, cause=exc
            )

        ip = _parse_pinned_ip(self.pinned_ip)
        if _is_prohibited_ip(ip):
            raise_collection_error(EmployerCollectionErrorCode.BLOCKED_ADDRESS)


def normalize_allowed_domains(domains: Iterable[str]) -> frozenset[str]:
    """Return IDNA-normalized allowlist entries; leading ``.`` allows subdomains."""
    normalized: set[str] = set()
    try:
        for raw in domains:
            if (
                not isinstance(raw, str)
                or not raw
                or len(raw) > MAX_HOST_CHARS
                or _has_unsafe_chars(raw)
            ):
                _reject("invalid allowlist entry")
            suffix = raw.startswith(".")
            host = raw[1:] if suffix else raw
            if any(char in host for char in (" ", "/", ":", "@", "*", "?", "#")):
                _reject("invalid allowlist entry")
            try:
                ascii_host = host.encode("idna").decode("ascii").lower().rstrip(".")
            except UnicodeError as exc:
                raise_collection_error(
                    EmployerCollectionErrorCode.ALLOWLIST_DENIED, cause=exc
                )
            if not ascii_host or len(ascii_host) > MAX_HOST_CHARS:
                _reject("invalid allowlist entry")
            if not _is_valid_dns_name(ascii_host):
                _reject("invalid allowlist entry")
            normalized.add(("." if suffix else "") + ascii_host)
    except _UnsafeUrlError as exc:
        raise_collection_error(
            EmployerCollectionErrorCode.ALLOWLIST_DENIED, cause=exc
        )
    return frozenset(normalized)


def _is_valid_dns_name(host: str) -> bool:
    return bool(host) and all(_DNS_LABEL.fullmatch(label) for label in host.split("."))


def _is_prohibited_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return whether ``ip`` must never be contacted as a public employer host."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return True
    if isinstance(ip, ipaddress.IPv4Address) and (ip in _CGNAT or ip in _LINK_LOCAL):
        return True
    return False


def _parse_pinned_ip(raw: Any) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Parse a canonical IP string; reject brackets, aliases, and malformed text."""
    try:
        if not isinstance(raw, str) or not raw:
            raise ValueError("not a string")
        ip = ipaddress.ip_address(raw)
        if str(ip) != raw:
            raise ValueError("non-canonical address")
    except ValueError as exc:
        raise_collection_error(
            EmployerCollectionErrorCode.BLOCKED_ADDRESS, cause=exc
        )
    return ip


def validate_resolved_ips(ips: Sequence[str], *, host: str = "") -> str:
    """Validate every DNS answer and return the first safe IP for pinning.

    A mixture of public and prohibited addresses fails closed so DNS rebinding
    or multi-record poisoning cannot route a connection to a private host.
    """
    if not ips:
        raise_collection_error(EmployerCollectionErrorCode.BLOCKED_ADDRESS)
    safe_addresses: list[str] = []
    for raw in ips:
        ip = _parse_pinned_ip(raw)
        if _is_prohibited_ip(ip):
            raise_collection_error(EmployerCollectionErrorCode.BLOCKED_ADDRESS)
        safe_addresses.append(str(ip))
    return safe_addresses[0]


def _system_resolver(host: str) -> Sequence[str]:
    """Resolve A and AAAA records, deduplicating answered IP strings.

    Blocking and not deadline-interruptible; never used by SafeHttpPageFetcher.
    """
    answers = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return tuple(dict.fromkeys(info[4][0] for info in answers))


def _normalize_host(raw_host: str) -> str:
    if not isinstance(raw_host, str) or not raw_host or len(raw_host) > MAX_HOST_CHARS:
        _reject("invalid host")
    if _has_unsafe_chars(raw_host):
        _reject("invalid host")
    host = raw_host.rstrip(".")
    if not host or len(host) > MAX_HOST_CHARS:
        _reject("invalid host")
    try:
        ascii_host = host.encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise_collection_error(
            EmployerCollectionErrorCode.INVALID_URL, cause=exc
        )
    # Reject raw IPv4/IPv6 literals; allowlisted public domain names are required.
    try:
        ipaddress.ip_address(ascii_host.strip("[]"))
    except ValueError:
        pass
    else:
        _reject("IP literals are not allowed")
    if not _is_valid_dns_name(ascii_host):
        _reject("invalid host")
    return ascii_host


def _parse_url_shape(raw: Any) -> tuple[str, str, int, str]:
    """Fully validate a URL representation and return its canonical components."""
    if (
        not isinstance(raw, str)
        or not raw
        or len(raw) > MAX_URL_CHARS
        or _has_unsafe_chars(raw)
    ):
        _reject("invalid URL")
    parsed = urlsplit(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        _reject("unsupported scheme")
    if parsed.username is not None or parsed.password is not None or parsed.fragment:
        _reject("credentials or fragments are not allowed")
    if "#" in raw or "@" in parsed.netloc:
        _reject("credentials or fragments are not allowed")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise_collection_error(
            EmployerCollectionErrorCode.INVALID_URL, cause=exc
        )
    if port not in DEFAULT_ALLOWED_PORTS:
        _reject("unsupported port")
    host = _normalize_host(parsed.hostname)
    canonical = _build_normalized_url(
        scheme, host, port, parsed.path or "/", parsed.query
    )
    return scheme, host, port, canonical


def _build_normalized_url(
    scheme: str, host: str, port: int, path: str, query: str
) -> str:
    netloc = f"[{host}]" if ":" in host else host
    if port != (443 if scheme == "https" else 80):
        netloc = f"{netloc}:{port}"
    return urlunsplit((scheme, netloc, path or "/", query, ""))


def is_domain_allowed(host: str, allowed_domains: frozenset[str]) -> bool:
    """Return whether ``host`` matches the normalized domain allowlist."""
    for entry in allowed_domains:
        if entry.startswith("."):
            if host.endswith(entry) and host != entry[1:]:
                return True
        elif host == entry:
            return True
    return False


def validate_public_url(
    raw: Any,
    *,
    allowed_domains: Iterable[str],
    resolver: Resolver = _system_resolver,
    deadline: float | None = None,
) -> ValidatedUrl:
    """Validate a public employer URL and pin one verified IP address.

    A hard deadline requires a pre-resolved ``DnsPolicy`` resolver so DNS is
    never performed by an uninterruptible blocking syscall inside the deadline.
    """
    _check_deadline(deadline)
    if deadline is not None and resolver is _system_resolver:
        raise_collection_error(EmployerCollectionErrorCode.TIMEOUT)
    allowlist = (
        allowed_domains
        if isinstance(allowed_domains, frozenset)
        else normalize_allowed_domains(allowed_domains)
    )
    try:
        if not isinstance(raw, str) or not raw or len(raw) > MAX_URL_CHARS:
            _reject("invalid URL")
        if _has_unsafe_chars(raw):
            _reject("invalid URL")
        scheme, host, port, canonical = _parse_url_shape(raw)
    except _UnsafeUrlError as exc:
        raise_collection_error(
            EmployerCollectionErrorCode.INVALID_URL, cause=exc
        )

    if not is_domain_allowed(host, allowlist):
        raise_collection_error(EmployerCollectionErrorCode.ALLOWLIST_DENIED)

    try:
        answers = resolver(host)
    except EmployerCollectionError:
        raise
    except Exception as exc:
        raise_collection_error(
            EmployerCollectionErrorCode.BLOCKED_ADDRESS, cause=exc
        )
    _check_deadline(deadline)
    pinned_ip = validate_resolved_ips(answers, host=host)
    return ValidatedUrl(
        original=raw,
        url=canonical,
        host=host,
        port=port,
        pinned_ip=pinned_ip,
    )


def validate_redirect_target(
    location: str,
    current: ValidatedUrl,
    *,
    allowed_domains: Iterable[str],
    resolver: Resolver = _system_resolver,
    deadline: float | None = None,
) -> ValidatedUrl:
    """Resolve and fully revalidate one redirect ``Location`` header.

    HTTPS downgrades are rejected before any further validation or resolution.
    """
    _check_deadline(deadline)
    if (
        not isinstance(location, str)
        or not location
        or len(location) > MAX_URL_CHARS
        or _has_unsafe_chars(location)
    ):
        raise_collection_error(EmployerCollectionErrorCode.INVALID_URL)
    try:
        current_scheme, _current_host, _current_port, _current_canonical = (
            _parse_url_shape(current.url)
        )
        joined = urljoin(current.url, location)
        scheme, _host, _port, _canonical = _parse_url_shape(joined)
    except _UnsafeUrlError as exc:
        raise_collection_error(
            EmployerCollectionErrorCode.INVALID_URL, cause=exc
        )
    if current_scheme == "https" and scheme != "https":
        raise_collection_error(EmployerCollectionErrorCode.INVALID_URL)
    return validate_public_url(
        joined,
        allowed_domains=allowed_domains,
        resolver=resolver,
        deadline=deadline,
    )
