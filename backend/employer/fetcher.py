"""Guarded HTTP collection of public employer pages.

Connection pinning and socket-level deadline enforcement are isolated in
``_PinnedNetworkBackend`` / ``_DeadlineSyncStream`` / ``_PinnedTransport``
because ``httpx 0.29.0`` and ``httpcore 1.0.9`` do not expose a network backend
on ``httpx.HTTPTransport``. These private interfaces are pinned to exact
versions in ``pyproject.toml``; any httpx/httpcore upgrade must re-run
``tests/employer/test_fetcher.py`` (see compatibility contract tests).

Deadline and DNS policy:
- ``SafeHttpPageFetcher`` requires a server-owned, pre-resolved ``DnsPolicy``
  so no blocking ``socket.getaddrinfo`` runs inside the total deadline.
- One absolute ``deadline`` is shared across DNS policy lookups, connection,
  TLS handshake, headers, and every body/redirect hop; every socket syscall is
  bounded by ``min(per-operation timeout, remaining total deadline)``.
- No thread-based DNS cancellation is used, because it would leave an
  unbounded resolver operation running after the caller times out.

Test isolation: production has no redirect-validator, allowed-port, or
loopback bypass hooks. ``tests/employer/conftest.py`` provides an internal
test-only socket router and test CA that map already-validated public pins
onto loopback servers without changing production validation.
"""

from __future__ import annotations

import hashlib
import socket
import ssl
import struct
import time
import zlib
from collections.abc import Iterable, Iterator
from typing import Any

import httpcore
import httpx
from httpcore._backends.base import NetworkBackend, NetworkStream
from httpcore._backends.sync import SyncBackend, SyncStream
from httpx._config import create_ssl_context

from .errors import (
    EmployerCollectionError,
    EmployerCollectionErrorCode,
    raise_collection_error,
)
from .ports import CollectedPage
from .urls import (
    DEFAULT_ALLOWED_PORTS,
    DnsPolicy,
    ValidatedUrl,
    _is_prohibited_ip,
    _normalize_host,
    _parse_pinned_ip,
    is_domain_allowed,
    normalize_allowed_domains,
    validate_public_url,
    validate_redirect_target,
)

CONNECT_TIMEOUT = 5.0
READ_TIMEOUT = 10.0
TOTAL_TIMEOUT = 30.0
MAX_RESPONSE_BYTES = 1024 * 1024
MAX_REDIRECTS = 3
ALLOWED_CONTENT_TYPES = frozenset({"text/html", "application/xhtml+xml"})
ALLOWED_CONTENT_ENCODINGS = frozenset({"identity", "gzip", "deflate"})
_RAW_CHUNK_BYTES = 4_096
_DECODE_CHUNK_BYTES = 4_096

__all__ = [
    "ALLOWED_CONTENT_TYPES",
    "CONNECT_TIMEOUT",
    "MAX_REDIRECTS",
    "MAX_RESPONSE_BYTES",
    "READ_TIMEOUT",
    "TOTAL_TIMEOUT",
    "SafeHttpPageFetcher",
]


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise_collection_error(EmployerCollectionErrorCode.TIMEOUT)


def _contains_ssl_error(exc: BaseException) -> bool:
    """Detect an underlying TLS failure without exposing its diagnostics."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ssl.SSLError):
            return True
        current = current.__cause__ or current.__context__
    return False


class _DeadlineSyncStream(SyncStream):
    """httpcore stream enforcing one absolute wall-clock deadline on all I/O."""

    def __init__(
        self,
        sock: Any,
        *,
        deadline: float,
        read_timeout: float,
        connect_timeout: float,
        expected_host: str,
    ) -> None:
        super().__init__(sock)
        self._deadline = deadline
        self._read_timeout = read_timeout
        self._connect_timeout = connect_timeout
        self._expected_host = expected_host

    def _bounded_timeout(self, timeout: float | None, *, default: float) -> float:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise httpcore.ReadTimeout("total collection deadline exceeded")
        return min(default if timeout is None else timeout, remaining)

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return super().read(
            max_bytes, self._bounded_timeout(timeout, default=self._read_timeout)
        )

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        while buffer:
            bounded = self._bounded_timeout(timeout, default=self._connect_timeout)
            chunk = buffer
            self._sock.settimeout(bounded)
            sent = self._sock.send(chunk)
            buffer = buffer[sent:]

    def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> NetworkStream:
        if (
            server_hostname != self._expected_host
            or ssl_context.verify_mode != ssl.CERT_REQUIRED
        ):
            raise_collection_error(EmployerCollectionErrorCode.TLS_FAILED)
        bounded = self._bounded_timeout(timeout, default=self._connect_timeout)
        try:
            stream = super().start_tls(
                ssl_context,
                server_hostname=server_hostname,
                timeout=bounded,
            )
        except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
            code = (
                EmployerCollectionErrorCode.TLS_FAILED
                if _contains_ssl_error(exc)
                else EmployerCollectionErrorCode.PINNING_FAILED
            )
            raise_collection_error(code, cause=exc)
        return _DeadlineSyncStream(
            stream._sock,
            deadline=self._deadline,
            read_timeout=self._read_timeout,
            connect_timeout=self._connect_timeout,
            expected_host=self._expected_host,
        )


class _PinnedNetworkBackend(NetworkBackend):
    """httpcore backend connecting only to the validated IP and port."""

    def __init__(
        self,
        *,
        pinned_ip: str,
        expected_host: str,
        expected_port: int,
        deadline: float,
        connect_timeout: float,
        read_timeout: float,
    ) -> None:
        try:
            ip = _parse_pinned_ip(pinned_ip)
            if _is_prohibited_ip(ip):
                raise ValueError("prohibited pin")
            host = _normalize_host(expected_host)
            if (
                isinstance(expected_port, bool)
                or not isinstance(expected_port, int)
                or expected_port not in DEFAULT_ALLOWED_PORTS
            ):
                raise ValueError("unsupported expected port")
        except (EmployerCollectionError, ValueError) as exc:
            raise_collection_error(
                EmployerCollectionErrorCode.PINNING_FAILED, cause=exc
            )
        self._pinned_ip = str(ip)
        self._expected_host = host
        self._expected_port = expected_port
        self._deadline = deadline
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._fallback = SyncBackend()

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> NetworkStream:
        if (
            not self._pinned_ip
            or host != self._expected_host
            or port != self._expected_port
        ):
            raise_collection_error(EmployerCollectionErrorCode.PINNING_FAILED)
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise httpcore.ConnectTimeout("total collection deadline exceeded")
        connect_timeout = min(
            self._connect_timeout,
            remaining,
            self._connect_timeout if timeout is None else timeout,
        )
        source_address = None if local_address is None else (local_address, 0)
        try:
            sock = socket.create_connection(
                (self._pinned_ip, port), connect_timeout, source_address=source_address
            )
            for option in socket_options or ():
                sock.setsockopt(*option)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except (socket.timeout, TimeoutError) as exc:
            raise_collection_error(
                EmployerCollectionErrorCode.TIMEOUT, cause=exc
            )
        except OSError as exc:
            raise_collection_error(
                EmployerCollectionErrorCode.PINNING_FAILED, cause=exc
            )
        return _DeadlineSyncStream(
            sock,
            deadline=self._deadline,
            read_timeout=self._read_timeout,
            connect_timeout=self._connect_timeout,
            expected_host=self._expected_host,
        )

    def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> NetworkStream:
        raise_collection_error(EmployerCollectionErrorCode.PINNING_FAILED)

    def sleep(self, seconds: float) -> None:
        remaining = max(0.0, self._deadline - time.monotonic())
        if remaining <= 0:
            raise_collection_error(EmployerCollectionErrorCode.TIMEOUT)
        self._fallback.sleep(min(seconds, remaining))


class _CoreByteStream(httpx.SyncByteStream):
    """Stream an httpcore response without buffering the full body."""

    def __init__(self, response: httpcore.Response) -> None:
        self._response = response
        self._stream = iter(response.stream)

    def __iter__(self) -> Iterator[bytes]:
        yield from self._stream

    def close(self) -> None:
        self._response.close()


class _PinnedTransport(httpx.BaseTransport):
    """httpx transport backed by one pinned httpcore pool with a shared deadline."""

    def __init__(
        self,
        *,
        pinned_ip: str,
        expected_host: str,
        expected_port: int,
        deadline: float,
        connect_timeout: float = CONNECT_TIMEOUT,
        read_timeout: float = READ_TIMEOUT,
    ) -> None:
        self._pinned_ip = pinned_ip
        self._expected_host = expected_host
        self._expected_port = expected_port
        self._deadline = deadline
        self._pool = httpcore.ConnectionPool(
            ssl_context=create_ssl_context(verify=True, trust_env=False),
            network_backend=_PinnedNetworkBackend(
                pinned_ip=pinned_ip,
                expected_host=expected_host,
                expected_port=expected_port,
                deadline=deadline,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
            ),
            retries=0,
        )

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        _check_deadline(self._deadline)
        url = request.url
        port = url.port or (443 if url.scheme == "https" else 80)
        expected_scheme = "https" if self._expected_port == 443 else "http"
        if (
            url.scheme != expected_scheme
            or url.host != self._expected_host
            or port != self._expected_port
        ):
            raise_collection_error(EmployerCollectionErrorCode.PINNING_FAILED)
        core_request = httpcore.Request(
            method=request.method,
            url=httpcore.URL(
                scheme=url.scheme,
                host=url.raw_host,
                port=port,
                target=url.raw_path,
            ),
            headers=request.headers.raw,
            content=request.read(),
            extensions=request.extensions,
        )
        core_response = self._pool.handle_request(core_request)
        return httpx.Response(
            status_code=core_response.status,
            headers=core_response.headers,
            stream=_CoreByteStream(core_response),
            request=request,
            extensions=core_response.extensions,
        )

    def close(self) -> None:
        self._pool.close()


def _parse_content_encoding(raw: str) -> str:
    """Return the single allowed content encoding; reject others."""
    encodings = [
        token.strip().lower() for token in raw.split(",") if token.strip()
    ]
    if len(encodings) > 1:
        raise_collection_error(EmployerCollectionErrorCode.UNSUPPORTED_CONTENT_TYPE)
    encoding = encodings[0] if encodings else "identity"
    if encoding not in ALLOWED_CONTENT_ENCODINGS:
        raise_collection_error(EmployerCollectionErrorCode.UNSUPPORTED_CONTENT_TYPE)
    return encoding


class _BoundedInflate:
    """Incremental zlib inflation capping every single output allocation.

    ``httpx.Response.iter_bytes()`` calls ``zlib.decompressobj.decompress()``
    without ``max_length``, so one compressed read can expand by ~1000x before
    the application checks its size limit. This decoder instead requests at
    most ``_DECODE_CHUNK_BYTES`` per call, processes ``unconsumed_tail`` in a
    bounded loop, and drains buffered output with bounded ``decompress(b"")``
    calls instead of an unbounded ``flush()``.
    """

    def __init__(
        self,
        encoding: str,
        *,
        max_bytes: int,
        deadline: float,
        chunk_size: int = _DECODE_CHUNK_BYTES,
    ) -> None:
        self._max_bytes = max_bytes
        self._deadline = deadline
        self._chunk_size = chunk_size
        self._allow_raw_deflate = encoding == "deflate"
        self._decompressor = zlib.decompressobj(
            zlib.MAX_WBITS | 16 if encoding == "gzip" else zlib.MAX_WBITS
        )
        self._total = 0
        self._started = False
        self.finished = False
        # zlib validates the gzip CRC32 but not the 4-byte ISIZE trailer.
        self._gzip_trailer = bytearray()
        self._check_isize = encoding == "gzip"

    def _emit(self, data: bytes) -> Iterator[bytes]:
        if not data:
            return
        self._total += len(data)
        if self._total > self._max_bytes:
            raise_collection_error(EmployerCollectionErrorCode.RESPONSE_TOO_LARGE)
        yield data

    def feed(self, raw: bytes) -> Iterator[bytes]:
        _check_deadline(self._deadline)
        if self.finished:
            # Trailing bytes or a second concatenated compressed member.
            raise_collection_error(EmployerCollectionErrorCode.PINNING_FAILED)
        if self._check_isize:
            self._gzip_trailer = (bytes(self._gzip_trailer) + raw)[-8:]
        pending = raw
        while True:
            _check_deadline(self._deadline)
            try:
                out = self._decompressor.decompress(pending, self._chunk_size)
            except zlib.error as exc:
                if self._allow_raw_deflate and not self._started:
                    # HTTP "deflate" is sometimes raw deflate without a zlib header.
                    self._allow_raw_deflate = False
                    self._decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                    pending = raw
                    continue
                raise_collection_error(
                    EmployerCollectionErrorCode.PINNING_FAILED, cause=exc
                )
            self._started = True
            yield from self._emit(out)
            next_pending = self._decompressor.unconsumed_tail
            if not next_pending and not out:
                break
            if not out and next_pending == pending:
                raise_collection_error(EmployerCollectionErrorCode.PINNING_FAILED)
            pending = next_pending
        if self._decompressor.eof:
            if self._decompressor.unused_data:
                raise_collection_error(EmployerCollectionErrorCode.PINNING_FAILED)
            self.finished = True

    def finish(self) -> Iterator[bytes]:
        """Drain residual buffered output without an unbounded flush()."""
        while True:
            _check_deadline(self._deadline)
            try:
                out = self._decompressor.decompress(b"", self._chunk_size)
            except zlib.error as exc:
                raise_collection_error(
                    EmployerCollectionErrorCode.PINNING_FAILED, cause=exc
                )
            yield from self._emit(out)
            if not out:
                break
        if not self._decompressor.eof or self._decompressor.unused_data:
            raise_collection_error(EmployerCollectionErrorCode.PINNING_FAILED)
        if self._check_isize and (
            len(self._gzip_trailer) != 8
            or struct.unpack("<I", self._gzip_trailer[4:])[0]
            != self._total & 0xFFFFFFFF
        ):
            raise_collection_error(EmployerCollectionErrorCode.PINNING_FAILED)
        self.finished = True


class SafeHttpPageFetcher:
    """Fetch one validated public employer page under strict SSRF controls."""

    def __init__(
        self,
        *,
        allowed_domains: Iterable[str],
        dns_policy: DnsPolicy,
        connect_timeout: float = CONNECT_TIMEOUT,
        read_timeout: float = READ_TIMEOUT,
        total_timeout: float = TOTAL_TIMEOUT,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        max_redirects: int = MAX_REDIRECTS,
    ) -> None:
        if not isinstance(dns_policy, DnsPolicy):
            raise TypeError("dns_policy must be a DnsPolicy instance")
        self._allowed_domains = normalize_allowed_domains(allowed_domains)
        self._dns_policy = dns_policy
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._total_timeout = total_timeout
        self._max_response_bytes = max_response_bytes
        self._max_redirects = max_redirects

    def validate_url(self, raw: str) -> ValidatedUrl:
        """Validate ``raw`` under this fetcher's exact allowlist and DNS policy.

        Delegates to ``validate_public_url`` with the same server-owned domain
        allowlist and ``DnsPolicy`` used by ``fetch()``. No network request is
        made; ``fetch()`` independently revalidates the returned object and
        applies all redirect, pinning, and deadline protections.
        """
        deadline = time.monotonic() + self._total_timeout
        return validate_public_url(
            raw,
            allowed_domains=self._allowed_domains,
            resolver=self._resolver(deadline),
            deadline=deadline,
        )

    def fetch(self, url: ValidatedUrl) -> CollectedPage:
        """Revalidate ``url``, then fetch using its pinned IP and one shared deadline."""
        deadline = time.monotonic() + self._total_timeout
        current = self._revalidate(url, deadline)
        for _ in range(self._max_redirects + 1):
            _check_deadline(deadline)
            result = self._fetch_once(current, deadline)
            if isinstance(result, CollectedPage):
                return result
            current = self._validate_redirect(result, current, deadline)
        raise_collection_error(EmployerCollectionErrorCode.REDIRECT_LIMIT)

    def _resolver(self, deadline: float):
        def _resolve(host: str) -> list[str]:
            return list(self._dns_policy.resolve(host, deadline=deadline))

        return _resolve

    def _revalidate(self, url: ValidatedUrl, deadline: float) -> ValidatedUrl:
        """Fail closed on forged, mutated, or out-of-policy ValidatedUrl objects."""
        try:
            if (
                type(url) is not ValidatedUrl
                or not is_domain_allowed(url.host, self._allowed_domains)
            ):
                raise_collection_error(EmployerCollectionErrorCode.ALLOWLIST_DENIED)
            resolver = self._resolver(deadline)
            expected = validate_public_url(
                url.url,
                allowed_domains=self._allowed_domains,
                resolver=resolver,
                deadline=deadline,
            )
            from_original = validate_public_url(
                url.original,
                allowed_domains=self._allowed_domains,
                resolver=resolver,
                deadline=deadline,
            )
            # ``original`` may be a non-canonical request URL (for example an
            # uppercase scheme), so compare the canonical security fields of
            # both validations instead of whole-object equality, which would
            # also compare the raw ``original`` text.
            if (
                expected.url != from_original.url
                or expected.host != from_original.host
                or expected.port != from_original.port
                or expected.pinned_ip != from_original.pinned_ip
                or url.url != expected.url
                or url.host != expected.host
                or url.port != expected.port
                or url.pinned_ip != expected.pinned_ip
            ):
                raise_collection_error(EmployerCollectionErrorCode.PINNING_FAILED)
            return expected
        except EmployerCollectionError:
            raise
        except Exception as exc:
            raise_collection_error(
                EmployerCollectionErrorCode.PINNING_FAILED, cause=exc
            )

    def _validate_redirect(
        self, location: str, current: ValidatedUrl, deadline: float
    ) -> ValidatedUrl:
        return self._revalidate(
            validate_redirect_target(
                location,
                current,
                allowed_domains=self._allowed_domains,
                resolver=self._resolver(deadline),
                deadline=deadline,
            ),
            deadline,
        )

    def _fetch_once(self, url: ValidatedUrl, deadline: float) -> CollectedPage | str:
        _check_deadline(deadline)
        transport = _PinnedTransport(
            pinned_ip=url.pinned_ip,
            expected_host=url.host,
            expected_port=url.port,
            deadline=deadline,
            connect_timeout=self._connect_timeout,
            read_timeout=self._read_timeout,
        )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            transport.close()
            raise_collection_error(EmployerCollectionErrorCode.TIMEOUT)
        bounded_connect = min(self._connect_timeout, remaining)
        bounded_read = min(self._read_timeout, remaining)
        timeout = httpx.Timeout(
            connect=bounded_connect,
            read=bounded_read,
            write=bounded_connect,
            pool=bounded_connect,
        )
        try:
            with httpx.Client(
                transport=transport,
                trust_env=False,
                follow_redirects=False,
                verify=True,
                timeout=timeout,
            ) as client:
                with client.stream(
                    "GET",
                    url.url,
                    headers={
                        "Accept": "text/html,application/xhtml+xml;q=0.9",
                        "User-Agent": "CareerAlignAI-Research/0.1",
                    },
                ) as response:
                    if 300 <= response.status_code < 400:
                        location = response.headers.get("location")
                        if location:
                            return location
                        raise_collection_error(
                            EmployerCollectionErrorCode.HTTP_STATUS
                        )
                    if not 200 <= response.status_code < 300:
                        raise_collection_error(
                            EmployerCollectionErrorCode.HTTP_STATUS
                        )
                    content_type = (
                        response.headers.get("content-type", "")
                        .split(";", 1)[0]
                        .strip()
                        .lower()
                    )
                    if content_type not in ALLOWED_CONTENT_TYPES:
                        raise_collection_error(
                            EmployerCollectionErrorCode.UNSUPPORTED_CONTENT_TYPE
                        )
                    encoding = _parse_content_encoding(
                        response.headers.get("content-encoding", "")
                    )
                    content_length = response.headers.get("content-length", "")
                    if content_length.isdigit() and (
                        int(content_length) > self._max_response_bytes
                    ):
                        raise_collection_error(
                            EmployerCollectionErrorCode.RESPONSE_TOO_LARGE
                        )
                    decoder = (
                        _BoundedInflate(
                            encoding,
                            max_bytes=self._max_response_bytes,
                            deadline=deadline,
                        )
                        if encoding != "identity"
                        else None
                    )
                    chunks: list[bytes] = []
                    total = 0
                    raw_total = 0
                    for raw_chunk in response.iter_raw(
                        chunk_size=_RAW_CHUNK_BYTES
                    ):
                        _check_deadline(deadline)
                        raw_total += len(raw_chunk)
                        if raw_total > self._max_response_bytes:
                            raise_collection_error(
                                EmployerCollectionErrorCode.RESPONSE_TOO_LARGE
                            )
                        pieces = (
                            decoder.feed(raw_chunk)
                            if decoder is not None
                            else (raw_chunk,)
                        )
                        for piece in pieces:
                            total += len(piece)
                            if total > self._max_response_bytes:
                                raise_collection_error(
                                    EmployerCollectionErrorCode.RESPONSE_TOO_LARGE
                                )
                            chunks.append(piece)
                    if decoder is not None:
                        for piece in decoder.finish():
                            total += len(piece)
                            if total > self._max_response_bytes:
                                raise_collection_error(
                                    EmployerCollectionErrorCode.RESPONSE_TOO_LARGE
                                )
                            chunks.append(piece)
                    _check_deadline(deadline)
                    content = b"".join(chunks)
                    return CollectedPage(
                        source_url=url.url,
                        content=content,
                        content_type=content_type,
                        status_code=response.status_code,
                        content_sha256=hashlib.sha256(content).hexdigest(),
                    )
        except EmployerCollectionError:
            raise
        except (httpcore.TimeoutException, httpx.TimeoutException, TimeoutError) as exc:
            raise_collection_error(
                EmployerCollectionErrorCode.TIMEOUT, cause=exc
            )
        except (ssl.SSLError, httpx.ConnectError, httpcore.ConnectError) as exc:
            code = (
                EmployerCollectionErrorCode.TLS_FAILED
                if _contains_ssl_error(exc)
                else EmployerCollectionErrorCode.PINNING_FAILED
            )
            raise_collection_error(code, cause=exc)
        except Exception as exc:
            raise_collection_error(
                EmployerCollectionErrorCode.PINNING_FAILED, cause=exc
            )
