"""Deterministic security and transport tests for SafeHttpPageFetcher.

All network targets are already-validated public pinned IPs routed to local
test servers by ``tests/employer/conftest.py``; no production validation is
weakened and no external network access occurs.
"""

from __future__ import annotations

import gc
import gzip
import hashlib
import httpcore
import httpx
import inspect
import os
import pickle
import socket
import ssl
import sys
import time
import traceback
import tracemalloc
import zlib
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from backend.employer import fetcher as fetcher_module  # noqa: E402
from backend.employer.errors import (  # noqa: E402
    EmployerCollectionError,
    EmployerCollectionErrorCode,
)
from backend.employer.fetcher import (  # noqa: E402
    _BoundedInflate,
    _DeadlineSyncStream,
    _DECODE_CHUNK_BYTES,
    _PinnedNetworkBackend,
    _PinnedTransport,
    SafeHttpPageFetcher,
)
from backend.employer.urls import (  # noqa: E402
    DEFAULT_ALLOWED_PORTS,
    DnsPolicy,
    ValidatedUrl,
)
from httpcore._backends.sync import SyncStream  # noqa: E402

from conftest import (  # noqa: E402
    ALLOWLIST,
    PRIMARY_IP,
    REDIRECT_IP,
    install_test_ca,
    make_fetcher,
    make_valid_url,
)


def _backend(
    *,
    pinned_ip: str = PRIMARY_IP,
    expected_host: str = "employer.test",
    expected_port: int = 443,
    deadline: float | None = None,
) -> _PinnedNetworkBackend:
    return _PinnedNetworkBackend(
        pinned_ip=pinned_ip,
        expected_host=expected_host,
        expected_port=expected_port,
        deadline=time.monotonic() + 30 if deadline is None else deadline,
        connect_timeout=5.0,
        read_timeout=10.0,
    )


def _forged_url(**fields: Any) -> ValidatedUrl:
    """Build an object bypassing ValidatedUrl.__post_init__ for attack tests."""
    url = object.__new__(ValidatedUrl)
    for key, value in fields.items():
        object.__setattr__(url, key, value)
    return url


def _compressed_blob(data: bytes, wbits: int) -> bytes:
    compressor = zlib.compressobj(9, zlib.DEFLATED, wbits)
    return compressor.compress(data) + compressor.flush()


# --- Compatibility contract for pinned private interfaces -------------------


def test_pinned_dependency_and_private_interface_compatibility() -> None:
    """升级 requires re-verifying private httpx/httpcore transport contracts.

    SafeHttpPageFetcher depends on private httpcore/httpx interfaces because
    httpx.HTTPTransport exposes no injectable NetworkBackend. Any change to
    httpx==0.29.0 or httpcore==1.0.9 must re-run this contract test and the
    full ``tests/employer`` suite before proceeding.
    """
    assert version("httpx") == "0.29.0"
    assert version("httpcore") == "1.0.9"
    assert issubclass(_PinnedNetworkBackend, httpcore._backends.base.NetworkBackend)
    assert issubclass(_DeadlineSyncStream, SyncStream)
    assert issubclass(_PinnedTransport, httpx.BaseTransport)
    assert hasattr(httpcore, "ConnectionPool")
    assert hasattr(httpx._config, "create_ssl_context")
    assert hasattr(SyncStream, "start_tls")
    assert hasattr(SyncStream, "read")


# --- Pinned backend and transport enforcement -------------------------------


def test_pinned_backend_connects_to_validated_ip_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The actual TCP target is the validated IP, never a newly resolved host."""
    calls: list[Any] = []

    class _FakeSocket:
        def setsockopt(self, *args: Any) -> None:
            return

    def _fake_create_connection(address, timeout=None, source_address=None):
        calls.append((address, timeout, source_address))
        return _FakeSocket()

    monkeypatch.setattr(socket, "create_connection", _fake_create_connection)
    backend = _backend()
    stream = backend.connect_tcp("employer.test", 443, 5.0)
    assert calls == [((PRIMARY_IP, 443), 5.0, None)]
    assert isinstance(stream, SyncStream)

    calls.clear()
    for host, port in (("evil.com", 443), ("employer.test", 80), ("employer.test", 8443)):
        with pytest.raises(EmployerCollectionError) as exc:
            backend.connect_tcp(host, port, 5.0)
        assert exc.value.code is EmployerCollectionErrorCode.PINNING_FAILED
    assert calls == []


def test_pinned_backend_rejects_prohibited_or_malformed_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loopback, private, and non-canonical pins never reach a socket."""
    calls: list[Any] = []
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda address, timeout=None, source_address=None: calls.append(address),
    )
    for pin in ("127.0.0.1", "10.0.0.5", "[93.184.216.34]", "093.184.216.34"):
        with pytest.raises(EmployerCollectionError) as exc:
            _backend(pinned_ip=pin)
        assert exc.value.code is EmployerCollectionErrorCode.PINNING_FAILED
    assert calls == []


def test_pinned_transport_rejects_mismatched_request_host_or_port(
    test_dns_policy: DnsPolicy,
) -> None:
    """No URL port or host may differ from the validated expected values."""
    url = make_valid_url(test_dns_policy, scheme="https")
    transport = _PinnedTransport(
        pinned_ip=url.pinned_ip,
        expected_host=url.host,
        expected_port=url.port,
        deadline=time.monotonic() + 30,
    )
    try:
        for raw in (
            "https://employer.test:8443/",
            "https://employer.test:80/",
            "http://employer.test/",
            "https://evil.test/",
        ):
            with pytest.raises(EmployerCollectionError) as exc:
                transport.handle_request(httpx.Request("GET", raw))
            assert exc.value.code is EmployerCollectionErrorCode.PINNING_FAILED
    finally:
        transport.close()


def test_production_constructor_has_no_security_bypass_hooks() -> None:
    """Ordinary production callers cannot inject ports or redirect validators."""
    params = set(inspect.signature(SafeHttpPageFetcher.__init__).parameters)
    assert params == {
        "self",
        "allowed_domains",
        "dns_policy",
        "connect_timeout",
        "read_timeout",
        "total_timeout",
        "max_response_bytes",
        "max_redirects",
    }
    assert "allowed_ports" not in params
    assert "redirect_validator" not in params
    assert DEFAULT_ALLOWED_PORTS == frozenset({80, 443})
    source = inspect.getsource(SafeHttpPageFetcher._validate_redirect)
    assert "validate_redirect_target(" in source


# --- End-to-end TLS through _PinnedTransport --------------------------------


def test_tls_end_to_end_uses_intended_sni_and_verifies_certificate(
    local_server,
    loopback_router,
    test_dns_policy: DnsPolicy,
    issue_certificate,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TLS SNI uses the validated hostname and verification remains enabled."""
    ca_pem, cert_pem, key_pem = issue_certificate("employer.test")
    local_server.enable_tls(cert_pem, key_pem)
    loopback_router.map(PRIMARY_IP, 443, local_server.port)
    contexts = install_test_ca(monkeypatch, ca_pem)
    local_server.state["routes"]["/secure"] = {"body": b"<html>tls-ok</html>"}

    page = make_fetcher(test_dns_policy).fetch(
        make_valid_url(test_dns_policy, "/secure", scheme="https")
    )
    assert page.content == b"<html>tls-ok</html>"
    assert local_server.state["sni_names"] == ["employer.test"]
    assert contexts and all(ctx.verify_mode == ssl.CERT_REQUIRED for ctx in contexts)


def test_tls_hostname_certificate_mismatch_fails_with_sanitized_tls_failed(
    local_server,
    loopback_router,
    test_dns_policy: DnsPolicy,
    issue_certificate,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A certificate for another hostname fails TLS verification."""
    ca_pem, cert_pem, key_pem = issue_certificate("other.test")
    local_server.enable_tls(cert_pem, key_pem)
    loopback_router.map(PRIMARY_IP, 443, local_server.port)
    install_test_ca(monkeypatch, ca_pem)

    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(test_dns_policy).fetch(
            make_valid_url(test_dns_policy, scheme="https")
        )
    error = exc.value
    assert error.code is EmployerCollectionErrorCode.TLS_FAILED
    assert error.__cause__ is None
    assert error.__context__ is None
    assert error._local_cause is not None
    assert "other.test" not in str(error)
    assert "other.test" not in repr(error)
    assert "other.test" not in str(error.as_dict())
    assert "CERTIFICATE_VERIFY_FAILED" not in str(error)


def test_tls_verification_remains_enabled_without_trusted_ca(
    local_server,
    loopback_router,
    test_dns_policy: DnsPolicy,
    issue_certificate,
) -> None:
    """An untrusted local CA cannot pass certificate verification."""
    _ca_pem, cert_pem, key_pem = issue_certificate("employer.test")
    local_server.enable_tls(cert_pem, key_pem)
    loopback_router.map(PRIMARY_IP, 443, local_server.port)

    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(test_dns_policy).fetch(
            make_valid_url(test_dns_policy, scheme="https")
        )
    assert exc.value.code is EmployerCollectionErrorCode.TLS_FAILED
    assert local_server.state["requests"] == []


def test_tls_stream_rejects_spoofed_sni_and_disabled_verification() -> None:
    """The stream enforces expected SNI and CERT_REQUIRED before wrapping."""
    stream = _DeadlineSyncStream(
        object(),
        deadline=time.monotonic() + 30,
        read_timeout=10.0,
        connect_timeout=5.0,
        expected_host="employer.test",
    )
    context = ssl.create_default_context()
    with pytest.raises(EmployerCollectionError) as wrong_sni:
        stream.start_tls(context, server_hostname="evil.test")
    assert wrong_sni.value.code is EmployerCollectionErrorCode.TLS_FAILED

    no_verify = ssl._create_unverified_context()
    with pytest.raises(EmployerCollectionError) as no_verify_exc:
        stream.start_tls(no_verify, server_hostname="employer.test")
    assert no_verify_exc.value.code is EmployerCollectionErrorCode.TLS_FAILED


# --- Normal collection, content restrictions, proxy isolation ---------------


def test_successful_html_collection_and_safe_repr(
    local_server, loopback_router, test_dns_policy: DnsPolicy
) -> None:
    """A bounded 2xx HTML page is returned with its final URL and SHA-256."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    body = b"<html><head><title>About</title></head><body>Engineering</body></html>"
    local_server.state["routes"]["/about"] = {
        "body": body,
        "content_type": "text/html; charset=utf-8",
    }
    page = make_fetcher(test_dns_policy).fetch(
        make_valid_url(test_dns_policy, "/about")
    )
    assert page.source_url == "http://employer.test/about"
    assert page.status_code == 200
    assert page.content == body
    assert page.content_type == "text/html"
    assert page.content_sha256 == hashlib.sha256(body).hexdigest()
    assert "Engineering" not in repr(page)
    assert "Engineering" not in str(page)
    assert "byte_length=" in repr(page)


def test_proxy_environment_is_ignored(
    local_server,
    loopback_router,
    test_dns_policy: DnsPolicy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Environment proxy variables cannot divert a pinned connection."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    local_server.state["routes"]["/"] = {"body": b"<html>ok</html>"}
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    page = make_fetcher(test_dns_policy).fetch(make_valid_url(test_dns_policy))
    assert page.content == b"<html>ok</html>"


@pytest.mark.parametrize(
    ("route", "expected_code"),
    [
        (
            {"content_type": "application/json", "body": b"{}"},
            EmployerCollectionErrorCode.UNSUPPORTED_CONTENT_TYPE,
        ),
        (
            {"content_type": "text/plain"},
            EmployerCollectionErrorCode.UNSUPPORTED_CONTENT_TYPE,
        ),
        ({"status": 404}, EmployerCollectionErrorCode.HTTP_STATUS),
        (
            {"status": 500, "body": b"secret stack trace"},
            EmployerCollectionErrorCode.HTTP_STATUS,
        ),
        (
            {"status": 302, "headers": {}},
            EmployerCollectionErrorCode.HTTP_STATUS,
        ),
    ],
)
def test_content_type_and_status_restrictions(
    local_server, loopback_router, test_dns_policy: DnsPolicy, route, expected_code
) -> None:
    """Only successful 2xx HTML/XHTML responses are accepted."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    local_server.state["routes"]["/"] = route
    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(test_dns_policy).fetch(make_valid_url(test_dns_policy))
    assert exc.value.code is expected_code
    assert "secret stack trace" not in str(exc.value)


def test_response_size_and_timeout_limits(
    local_server, loopback_router, test_dns_policy: DnsPolicy
) -> None:
    """Oversized or slow responses fail without returning partial content."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    local_server.state["routes"]["/big"] = {"body": b"z" * 4_096}
    with pytest.raises(EmployerCollectionError) as big:
        make_fetcher(test_dns_policy, max_response_bytes=128).fetch(
            make_valid_url(test_dns_policy, "/big")
        )
    assert big.value.code is EmployerCollectionErrorCode.RESPONSE_TOO_LARGE

    local_server.state["routes"]["/slow"] = {"delay": 0.4, "body": b"<html>slow</html>"}
    with pytest.raises(EmployerCollectionError) as slow:
        make_fetcher(test_dns_policy, read_timeout=0.05, total_timeout=0.3).fetch(
            make_valid_url(test_dns_policy, "/slow")
        )
    assert slow.value.code is EmployerCollectionErrorCode.TIMEOUT


# --- Genuine total deadline: DNS, headers, trickle, redirects ---------------


def test_dns_policy_deadline_stops_fetch_before_connecting(
    loopback_router, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DNS lookup inside a total deadline cannot exceed it or open a socket."""

    class _SlowPolicy(DnsPolicy):
        def resolve(self, host: str, *, deadline: float) -> tuple[str, ...]:
            time.sleep(0.05)
            return super().resolve(host, deadline=deadline)

    with pytest.raises(EmployerCollectionError) as exc:
        SafeHttpPageFetcher(
            allowed_domains=ALLOWLIST,
            dns_policy=_SlowPolicy({"employer.test": (PRIMARY_IP,)}),
            total_timeout=0.01,
        ).fetch(
            _forged_url(
                original="https://employer.test/",
                url="https://employer.test/",
                host="employer.test",
                port=443,
                pinned_ip=PRIMARY_IP,
            )
        )
    assert exc.value.code is EmployerCollectionErrorCode.TIMEOUT
    assert exc.value.__cause__ is None
    assert exc.value.__context__ is None
    assert loopback_router.calls == []


def test_slow_trickle_headers_respect_total_deadline(
    local_server, loopback_router, test_dns_policy: DnsPolicy
) -> None:
    """Continuously delivered headers cannot outlive TOTAL_TIMEOUT."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    local_server.state["routes"]["/header-trickle"] = {
        "header_trickle": [(f"X-Pad: {'a' * 64}\r\n".encode(), 0.05)] * 20,
        "skip_body": True,
    }
    started = time.monotonic()
    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(
            test_dns_policy, read_timeout=0.3, total_timeout=0.25
        ).fetch(make_valid_url(test_dns_policy, "/header-trickle"))
    elapsed = time.monotonic() - started
    assert exc.value.code is EmployerCollectionErrorCode.TIMEOUT
    assert elapsed < 0.8


def test_slow_trickle_body_respects_total_deadline(
    local_server, loopback_router, test_dns_policy: DnsPolicy
) -> None:
    """A body delivering data just before read_timeout hits the total deadline."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    local_server.state["routes"]["/trickle"] = {
        "trickle": [(b"x" * 128, 0.08)] * 20,
    }
    started = time.monotonic()
    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(
            test_dns_policy, read_timeout=0.3, total_timeout=0.3
        ).fetch(make_valid_url(test_dns_policy, "/trickle"))
    elapsed = time.monotonic() - started
    assert exc.value.code is EmployerCollectionErrorCode.TIMEOUT
    assert elapsed < 1.0


def test_deadline_applies_across_redirect_hops(
    local_server, loopback_router, test_dns_policy: DnsPolicy
) -> None:
    """The total deadline is not reset on redirect hops."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    for index in range(4):
        local_server.state["routes"][f"/h{index}"] = {
            "status": 302,
            "headers": {"Location": f"/h{index + 1}"},
            "body": b"",
            "delay": 0.06,
        }
    local_server.state["routes"]["/h4"] = {"body": b"<html>done</html>"}
    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(
            test_dns_policy, read_timeout=2.0, total_timeout=0.15
        ).fetch(make_valid_url(test_dns_policy, "/h0"))
    assert exc.value.code is EmployerCollectionErrorCode.TIMEOUT


# --- Decompression size controls and Content-Encoding edge cases ------------


@pytest.mark.parametrize("encoding", ["gzip", "deflate"])
def test_decompression_cannot_bypass_response_size_limit(
    local_server,
    loopback_router,
    test_dns_policy: DnsPolicy,
    encoding: str,
) -> None:
    """Highly compressible bodies exceeding 1 MiB after expansion are blocked."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    local_server.state["routes"]["/bomb"] = {
        "body": b"a" * (2 * 1024 * 1024),
        "content_encoding": encoding,
        "headers": {"Content-Encoding": encoding},
    }
    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(test_dns_policy).fetch(make_valid_url(test_dns_policy, "/bomb"))
    assert exc.value.code is EmployerCollectionErrorCode.RESPONSE_TOO_LARGE


@pytest.mark.parametrize(
    ("encoding", "expected_code"),
    [
        ("identity", None),
        ("GZIP", None),
        ("", None),
        ("br", EmployerCollectionErrorCode.UNSUPPORTED_CONTENT_TYPE),
        ("gzip, gzip", EmployerCollectionErrorCode.UNSUPPORTED_CONTENT_TYPE),
        ("gzip", EmployerCollectionErrorCode.PINNING_FAILED),
    ],
)
def test_content_encoding_edge_cases(
    local_server,
    loopback_router,
    test_dns_policy: DnsPolicy,
    encoding: str,
    expected_code: EmployerCollectionErrorCode | None,
) -> None:
    """Unknown, stacked, and malformed encodings fail closed safely."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    route: dict[str, Any] = {"body": b"<html>ok</html>"}
    if encoding:
        route["headers"] = {"Content-Encoding": encoding}
        if encoding.upper() == "GZIP":
            route["content_encoding"] = "gzip"
    if encoding == "gzip" and expected_code is EmployerCollectionErrorCode.PINNING_FAILED:
        route["skip_encoding"] = True
        route["headers"] = {"Content-Encoding": "gzip"}
        route["body"] = b"not-gzip-data"
    local_server.state["routes"]["/"] = route
    if expected_code is None:
        page = make_fetcher(test_dns_policy).fetch(make_valid_url(test_dns_policy))
        assert page.content == b"<html>ok</html>"
    else:
        with pytest.raises(EmployerCollectionError) as exc:
            make_fetcher(test_dns_policy).fetch(make_valid_url(test_dns_policy))
        assert exc.value.code is expected_code
        assert exc.value.__cause__ is None
        assert exc.value.__context__ is None


# --- Redirect count, distinct pinned pools, downgrade and SSRF rejection ----


def test_exactly_three_redirects_succeed_and_fourth_fails(
    local_server, loopback_router, test_dns_policy: DnsPolicy
) -> None:
    """Three valid redirects succeed; a fourth fails with REDIRECT_LIMIT."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    for index in range(5):
        local_server.state["routes"][f"/r{index}"] = {
            "status": 302,
            "headers": {"Location": f"/r{index + 1}"},
            "body": b"",
        }
    local_server.state["routes"]["/r3"] = {"body": b"<html>after-three</html>"}
    for index in range(4):
        local_server.state["routes"][f"/s{index}"] = {
            "status": 302,
            "headers": {"Location": f"/s{index + 1}"},
            "body": b"",
        }
    local_server.state["routes"]["/s4"] = {"body": b"<html>after-four</html>"}

    page = make_fetcher(test_dns_policy).fetch(make_valid_url(test_dns_policy, "/r0"))
    assert page.source_url == "http://employer.test/r3"
    assert page.content == b"<html>after-three</html>"

    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(test_dns_policy).fetch(make_valid_url(test_dns_policy, "/s0"))
    assert exc.value.code is EmployerCollectionErrorCode.REDIRECT_LIMIT


def test_redirect_to_different_validated_public_ip_creates_new_pinned_pool(
    local_server,
    loopback_router,
    test_dns_policy: DnsPolicy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each redirect hop with a different pinned IP builds its own transport."""
    original_transport = _PinnedTransport
    created: list[_PinnedTransport] = []

    def _recording_transport(*args: Any, **kwargs: Any) -> _PinnedTransport:
        transport = original_transport(*args, **kwargs)
        created.append(transport)
        return transport

    monkeypatch.setattr(fetcher_module, "_PinnedTransport", _recording_transport)
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    loopback_router.map(REDIRECT_IP, 80, local_server.port)
    local_server.state["routes"]["/start"] = {
        "status": 302,
        "headers": {"Location": "http://careers.employer.test/destination"},
        "body": b"",
    }
    local_server.state["routes"]["/destination"] = {
        "body": b"<html>new-pool</html>"
    }

    try:
        page = make_fetcher(test_dns_policy).fetch(
            make_valid_url(test_dns_policy, "/start")
        )
        assert page.source_url == "http://careers.employer.test/destination"
        assert page.content == b"<html>new-pool</html>"
        assert len(created) == 2
        assert created[0]._pinned_ip == PRIMARY_IP
        assert created[1]._pinned_ip == REDIRECT_IP
        assert created[0]._pool is not created[1]._pool
        assert (PRIMARY_IP, 80) in [call[0] for call in loopback_router.calls]
        assert (REDIRECT_IP, 80) in [call[0] for call in loopback_router.calls]
    finally:
        for transport in created:
            transport.close()


@pytest.mark.parametrize(
    ("location", "expected_code"),
    [
        ("http://employer.test/downgrade", EmployerCollectionErrorCode.INVALID_URL),
        (
            "http://169.254.169.254/latest/meta-data/",
            EmployerCollectionErrorCode.INVALID_URL,
        ),
        ("https://10.0.0.5/internal", EmployerCollectionErrorCode.INVALID_URL),
        ("https://evil.example.org/", EmployerCollectionErrorCode.ALLOWLIST_DENIED),
        ("/loop", EmployerCollectionErrorCode.REDIRECT_LIMIT),
    ],
)
def test_redirect_security_rejections(
    local_server,
    loopback_router,
    test_dns_policy: DnsPolicy,
    issue_certificate,
    monkeypatch: pytest.MonkeyPatch,
    location: str,
    expected_code: EmployerCollectionErrorCode,
) -> None:
    """Downgrades, private targets, unlisted domains, and loops fail closed."""
    ca_pem, cert_pem, key_pem = issue_certificate("employer.test")
    local_server.enable_tls(cert_pem, key_pem)
    install_test_ca(monkeypatch, ca_pem)
    loopback_router.map(PRIMARY_IP, 443, local_server.port)
    local_server.state["routes"]["/redirect"] = {
        "status": 302,
        "headers": {"Location": location},
        "body": b"",
    }
    local_server.state["routes"]["/loop"] = {
        "status": 302,
        "headers": {"Location": "/loop"},
        "body": b"",
    }
    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(test_dns_policy).fetch(
            make_valid_url(test_dns_policy, "/redirect", scheme="https")
        )
    assert exc.value.code is expected_code
    assert "169.254.169.254" not in str(exc.value)
    assert "10.0.0.5" not in str(exc.value)


# --- Forged ValidatedUrl replay and exception-chain sanitization ------------


def test_forged_loopback_validated_url_fails_without_connecting(
    loopback_router, test_dns_policy: DnsPolicy
) -> None:
    """The reported loopback SSRF bypass cannot connect at fetch entry."""
    forged = _forged_url(
        original="http://127.0.0.1/admin",
        url="http://127.0.0.1/admin",
        host="127.0.0.1",
        port=80,
        pinned_ip="127.0.0.1",
    )
    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(test_dns_policy).fetch(forged)
    assert exc.value.code is EmployerCollectionErrorCode.ALLOWLIST_DENIED
    assert loopback_router.calls == []

    forged_public_host = _forged_url(
        original="https://employer.test/",
        url="https://employer.test/",
        host="employer.test",
        port=443,
        pinned_ip="127.0.0.1",
    )
    with pytest.raises(EmployerCollectionError) as pin_exc:
        make_fetcher(test_dns_policy).fetch(forged_public_host)
    assert pin_exc.value.code is EmployerCollectionErrorCode.PINNING_FAILED
    assert loopback_router.calls == []


def test_mismatched_port_validated_url_fails_without_connecting(
    loopback_router, test_dns_policy: DnsPolicy
) -> None:
    """A mismatched-port forged or mutated ValidatedUrl fails safely."""
    forged = _forged_url(
        original="https://employer.test:8080/",
        url="https://employer.test:8080/",
        host="employer.test",
        port=8080,
        pinned_ip=PRIMARY_IP,
    )
    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(test_dns_policy).fetch(forged)
    assert exc.value.code in {
        EmployerCollectionErrorCode.INVALID_URL,
        EmployerCollectionErrorCode.PINNING_FAILED,
    }
    assert loopback_router.calls == []

    valid = make_valid_url(test_dns_policy)
    object.__setattr__(valid, "pinned_ip", "127.0.0.1")
    with pytest.raises(EmployerCollectionError) as mutated:
        make_fetcher(test_dns_policy).fetch(valid)
    assert mutated.value.code is EmployerCollectionErrorCode.PINNING_FAILED
    assert loopback_router.calls == []


def test_connection_and_validation_errors_are_sanitized(
    monkeypatch: pytest.MonkeyPatch, test_dns_policy: DnsPolicy
) -> None:
    """Private transport diagnostics stay local; public representations are fixed."""
    marker = "PRIVATE_INTERNAL_IP 10.0.0.5 SECRET_DIAGNOSTIC"

    def _broken(address, timeout=None, source_address=None):
        raise OSError(marker)

    monkeypatch.setattr(socket, "create_connection", _broken)
    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(test_dns_policy).fetch(make_valid_url(test_dns_policy))
    error = exc.value
    assert error.code is EmployerCollectionErrorCode.PINNING_FAILED
    assert error.__cause__ is None
    assert error.__context__ is None
    assert error._local_cause is not None
    assert marker in str(error._local_cause)
    rendered = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    for public in (str(error), repr(error), str(error.as_dict()), str(pickle.dumps(error)), rendered):
        assert "10.0.0.5" not in public
        assert "SECRET_DIAGNOSTIC" not in public
    assert pickle.loads(pickle.dumps(error)).as_dict() == error.as_dict()


# --- Strict bounded decompression -------------------------------------------


@pytest.mark.parametrize(
    ("encoding", "wbits"),
    [
        ("gzip", zlib.MAX_WBITS | 16),
        ("deflate", zlib.MAX_WBITS),
        ("deflate", -zlib.MAX_WBITS),
    ],
)
def test_decompression_memory_is_bounded_during_processing(
    local_server,
    loopback_router,
    test_dns_policy: DnsPolicy,
    encoding: str,
    wbits: int,
) -> None:
    """A 68 MiB highly compressible payload cannot trigger large allocations."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    blob = _compressed_blob(b"\0" * (68 * 1024 * 1024), wbits)
    assert len(blob) >= 65_536
    local_server.state["routes"]["/bomb"] = {
        "body": blob,
        "headers": {"Content-Encoding": encoding},
    }
    gc.collect()
    tracemalloc.start()
    try:
        with pytest.raises(EmployerCollectionError) as exc:
            make_fetcher(test_dns_policy).fetch(
                make_valid_url(test_dns_policy, "/bomb")
            )
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert exc.value.code is EmployerCollectionErrorCode.RESPONSE_TOO_LARGE
    # Previous unbounded path peaked at ~258 MiB for the same 65,536-byte read.
    assert peak < 4 * 1024 * 1024


@pytest.mark.parametrize("encoding", ["gzip", "deflate"])
def test_bounded_inflate_caps_every_decompress_call(
    monkeypatch: pytest.MonkeyPatch, encoding: str
) -> None:
    """Each zlib.decompress call requests at most _DECODE_CHUNK_BYTES output."""
    import backend.employer.fetcher as fetcher_module

    real_decompressobj = zlib.decompressobj
    requested_limits: list[int | None] = []

    class _TrackingDecompressobj:
        def __init__(self, wbits: int) -> None:
            self._inner = real_decompressobj(wbits)

        def decompress(self, data: bytes, max_length: int | None = None) -> bytes:
            requested_limits.append(max_length)
            return self._inner.decompress(data, max_length)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(fetcher_module.zlib, "decompressobj", _TrackingDecompressobj)
    wbits = zlib.MAX_WBITS | 16 if encoding == "gzip" else zlib.MAX_WBITS
    blob = _compressed_blob(b"\0" * (68 * 1024 * 1024), wbits)
    decoder = _BoundedInflate(
        encoding,
        max_bytes=1024 * 1024,
        deadline=time.monotonic() + 30,
    )
    with pytest.raises(EmployerCollectionError) as exc:
        for raw_start in range(0, len(blob), 4096):
            list(decoder.feed(blob[raw_start : raw_start + 4096]))
        list(decoder.finish())
    assert exc.value.code is EmployerCollectionErrorCode.RESPONSE_TOO_LARGE
    assert requested_limits
    assert all(limit == _DECODE_CHUNK_BYTES for limit in requested_limits)


@pytest.mark.parametrize(
    ("encoding", "wbits"),
    [
        ("gzip", zlib.MAX_WBITS | 16),
        ("deflate", zlib.MAX_WBITS),
        ("deflate", -zlib.MAX_WBITS),
    ],
)
def test_unconsumed_tail_and_valid_compressed_bodies(
    local_server,
    loopback_router,
    test_dns_policy: DnsPolicy,
    encoding: str,
    wbits: int,
) -> None:
    """Compressed input spanning many bounded output iterations is fully decoded."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    payload = (b"CareerAlign-" * 20_000)[:240_000]
    blob = _compressed_blob(payload, wbits)
    assert len(blob) < 4096 < len(payload)
    local_server.state["routes"]["/valid"] = {
        "body": blob,
        "headers": {"Content-Encoding": encoding},
    }
    page = make_fetcher(test_dns_policy).fetch(
        make_valid_url(test_dns_policy, "/valid")
    )
    assert page.content == payload
    assert page.content_sha256 == hashlib.sha256(payload).hexdigest()

    # Direct incremental feeding across arbitrary raw split points.
    decoder = _BoundedInflate(
        encoding, max_bytes=1024 * 1024, deadline=time.monotonic() + 30
    )
    pieces: list[bytes] = []
    for offset in range(0, len(blob), 37):
        pieces.extend(decoder.feed(blob[offset : offset + 37]))
    pieces.extend(decoder.finish())
    assert b"".join(pieces) == payload


def test_bounded_inflate_rejects_expired_deadline() -> None:
    """Deadline checks run inside the decompression processing loop."""
    blob = _compressed_blob(b"\0" * (2 * 1024 * 1024), zlib.MAX_WBITS | 16)
    decoder = _BoundedInflate(
        "gzip", max_bytes=1024 * 1024, deadline=time.monotonic() - 1
    )
    with pytest.raises(EmployerCollectionError) as exc:
        list(decoder.feed(blob))
    assert exc.value.code is EmployerCollectionErrorCode.TIMEOUT


def test_raw_gzip_trickle_respects_total_deadline(
    local_server, loopback_router, test_dns_policy: DnsPolicy
) -> None:
    """Slowly delivered compressed bytes remain bounded by the total deadline."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    blob = _compressed_blob(b"a" * 100_000, zlib.MAX_WBITS | 16)
    local_server.state["routes"]["/gzip-trickle"] = {
        "headers": {"Content-Encoding": "gzip"},
        "trickle": [(blob[i : i + 8], 0.08) for i in range(0, len(blob), 8)] * 10,
    }
    started = time.monotonic()
    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(
            test_dns_policy, read_timeout=0.3, total_timeout=0.25
        ).fetch(make_valid_url(test_dns_policy, "/gzip-trickle"))
    assert exc.value.code is EmployerCollectionErrorCode.TIMEOUT
    assert time.monotonic() - started < 1.0


@pytest.mark.parametrize(
    ("encoding", "blob"),
    [
        ("gzip", gzip.compress(b"a" * 20_000)[:-6]),
        ("gzip", gzip.compress(b"one") + gzip.compress(b"two")),
        ("gzip", gzip.compress(b"a" * 20_000)[:-1] + b"\x01"),
        ("deflate", zlib.compress(b"a" * 20_000)[:-4]),
        ("deflate", b"\x78\x9c" + b"corrupt-deflate-body"),
        ("deflate", _compressed_blob(b"one", -zlib.MAX_WBITS)[:-2]),
        (
            "deflate",
            _compressed_blob(b"one", -zlib.MAX_WBITS)
            + _compressed_blob(b"two", -zlib.MAX_WBITS),
        ),
    ],
)
def test_corrupt_truncated_and_concatenated_streams_fail_safely(
    local_server,
    loopback_router,
    test_dns_policy: DnsPolicy,
    encoding: str,
    blob: bytes,
) -> None:
    """Malformed encoded streams fail closed with sanitized errors."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    local_server.state["routes"]["/bad"] = {
        "body": blob,
        "headers": {"Content-Encoding": encoding},
    }
    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(test_dns_policy).fetch(make_valid_url(test_dns_policy, "/bad"))
    assert exc.value.code is EmployerCollectionErrorCode.PINNING_FAILED
    assert exc.value.__cause__ is None
    assert exc.value.__context__ is None
    assert "corrupt" not in str(exc.value)
    assert "corrupt" not in repr(exc.value)


def test_raw_response_limit_is_independent_of_decompression(
    local_server,
    loopback_router,
    test_dns_policy: DnsPolicy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An oversized raw encoded body is rejected before invoking decompression."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    blob = _compressed_blob(os.urandom(2_048), zlib.MAX_WBITS | 16)
    assert len(blob) > 1_024
    local_server.state["routes"]["/raw-big"] = {
        "body": blob,
        "headers": {"Content-Encoding": "gzip"},
    }
    monkeypatch.setattr(
        fetcher_module._BoundedInflate,
        "feed",
        lambda *args, **kwargs: pytest.fail("decoder ran despite raw limit"),
    )
    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(test_dns_policy, max_response_bytes=1_024).fetch(
            make_valid_url(test_dns_policy, "/raw-big")
        )
    assert exc.value.code is EmployerCollectionErrorCode.RESPONSE_TOO_LARGE


def test_non_dns_policy_instance_is_rejected() -> None:
    """SafeHttpPageFetcher requires an actual DnsPolicy instance."""
    with pytest.raises(TypeError):
        SafeHttpPageFetcher(
            allowed_domains=ALLOWLIST,
            dns_policy=object(),  # type: ignore[arg-type]
        )


# --- SafeHttpPageFetcher.validate_url() foundational interface -------------


def test_validate_url_reuses_fetcher_policy_and_feeds_fetch(
    local_server, loopback_router, test_dns_policy: DnsPolicy
) -> None:
    """validate_url() uses the same allowlist/DNS policy as fetch()."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    local_server.state["routes"]["/openings?lang=en"] = {
        "body": b"<html><p>Openings</p></html>"
    }
    fetcher = make_fetcher(test_dns_policy)

    for raw in (
        "http://employer.test/openings?lang=en",
        "HTTP://EMPLOYER.TEST:80/openings?lang=en",
        "http://EMPLOYER.TEST/openings?lang=en",
    ):
        validated = fetcher.validate_url(raw)
        assert validated.url == "http://employer.test/openings?lang=en"
        assert validated.host == "employer.test"
        assert validated.port == 80
        assert validated.pinned_ip == PRIMARY_IP
        page = fetcher.fetch(validated)
        assert page.source_url == "http://employer.test/openings?lang=en"
        assert page.content == b"<html><p>Openings</p></html>"
    assert len(loopback_router.calls) == 3
    assert all(call[0] == (PRIMARY_IP, 80) for call in loopback_router.calls)


@pytest.mark.parametrize(
    ("raw", "expected_code"),
    [
        ("https://evil.com/", EmployerCollectionErrorCode.ALLOWLIST_DENIED),
        ("ftp://employer.test/", EmployerCollectionErrorCode.INVALID_URL),
        ("https://user:pass@employer.test/", EmployerCollectionErrorCode.INVALID_URL),
        ("https://employer.test:8080/", EmployerCollectionErrorCode.INVALID_URL),
        ("https://employer.test/page#frag", EmployerCollectionErrorCode.INVALID_URL),
    ],
)
def test_validate_url_rejects_disallowed_and_invalid_urls(
    test_dns_policy: DnsPolicy, raw: str, expected_code: EmployerCollectionErrorCode
) -> None:
    """Allowlist, scheme, port, credential, and canonicality checks are preserved."""
    with pytest.raises(EmployerCollectionError) as exc:
        make_fetcher(test_dns_policy).validate_url(raw)
    assert exc.value.code is expected_code


def test_validate_url_uses_fetcher_dns_policy_for_private_addresses(
    loopback_router,
) -> None:
    """A DNS policy resolving to loopback or mixed answers still fails closed."""
    for answers in (("127.0.0.1",), (PRIMARY_IP, "10.0.0.5")):
        fetcher = make_fetcher(DnsPolicy({"employer.test": answers}))
        with pytest.raises(EmployerCollectionError) as exc:
            fetcher.validate_url("http://employer.test/")
        assert exc.value.code is EmployerCollectionErrorCode.BLOCKED_ADDRESS
    assert loopback_router.calls == []


def test_fetch_protections_remain_intact_after_validate_url(
    local_server, loopback_router, test_dns_policy: DnsPolicy
) -> None:
    """Redirect and SSRF protections in fetch() are unchanged."""
    loopback_router.map(PRIMARY_IP, 80, local_server.port)
    local_server.state["routes"]["/redirect"] = {
        "status": 302,
        "headers": {"Location": "http://169.254.169.254/latest/meta-data/"},
        "body": b"",
    }
    fetcher = make_fetcher(test_dns_policy)
    validated = fetcher.validate_url("http://employer.test/redirect")
    assert validated.url == "http://employer.test/redirect"
    with pytest.raises(EmployerCollectionError) as exc:
        fetcher.fetch(validated)
    assert exc.value.code is EmployerCollectionErrorCode.INVALID_URL
    assert "169.254.169.254" not in str(exc.value)
    assert (("169.254.169.254", 80), None, None) not in loopback_router.calls


def test_forged_original_and_tampered_fields_remain_rejected(
    loopback_router, test_dns_policy: DnsPolicy
) -> None:
    """Allowing non-canonical originals does not allow a mismatched original."""
    fetcher = make_fetcher(test_dns_policy)
    canonical = fetcher.validate_url("http://employer.test/openings")

    for forged_original, expected_code in (
        ("http://127.0.0.1/admin", EmployerCollectionErrorCode.INVALID_URL),
        ("http://employer.test/other", EmployerCollectionErrorCode.PINNING_FAILED),
        ("http://evil.com/openings", EmployerCollectionErrorCode.ALLOWLIST_DENIED),
    ):
        forged = _forged_url(
            original=forged_original,
            url=canonical.url,
            host=canonical.host,
            port=canonical.port,
            pinned_ip=canonical.pinned_ip,
        )
        with pytest.raises(EmployerCollectionError) as exc:
            fetcher.fetch(forged)
        assert exc.value.code is expected_code

    for field, bad_value in (
        ("pinned_ip", "127.0.0.1"),
        ("port", 8080),
        ("url", "http://employer.test/other"),
    ):
        tampered = _forged_url(
            original=canonical.original,
            url=canonical.url,
            host=canonical.host,
            port=canonical.port,
            pinned_ip=canonical.pinned_ip,
        )
        object.__setattr__(tampered, field, bad_value)
        with pytest.raises(EmployerCollectionError) as exc:
            fetcher.fetch(tampered)
        assert exc.value.code is EmployerCollectionErrorCode.PINNING_FAILED
    assert loopback_router.calls == []
