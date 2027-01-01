"""Internal test-only loopback transport mechanism for employer fetcher tests.

This module is isolated from production code. It never weakens
``ValidatedUrl`` construction or ``SafeHttpPageFetcher`` validation: tests use
real validated public pinned IPs (for example 93.184.216.34), and only the
lowest-level ``socket.create_connection`` call is routed to a local test
server. Unmapped addresses fail closed without touching the network. TLS tests
inject a generated local CA into the real verifying SSL context, keeping
certificate verification and SNI checks intact.
"""

from __future__ import annotations

import gzip
import http.server
import socket
import ssl
import sys
import threading
import time
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from backend.employer.fetcher import SafeHttpPageFetcher  # noqa: E402
from backend.employer.urls import (  # noqa: E402
    DnsPolicy,
    ValidatedUrl,
    validate_public_url,
)

ALLOWLIST = frozenset({"employer.test", "careers.employer.test"})
PRIMARY_IP = "93.184.216.34"
REDIRECT_IP = "8.8.8.8"
LOCAL_IP = "127.0.0.1"


class LoopbackRouter:
    """Map already-validated public pin targets onto local test servers."""

    def __init__(self, original: Callable[..., Any]) -> None:
        self._original = original
        self._routes: dict[tuple[str, int], int] = {}
        self.calls: list[tuple[tuple[str, int], float | None, Any]] = []

    def map(self, pinned_ip: str, pinned_port: int, local_port: int) -> None:
        self._routes[(pinned_ip, pinned_port)] = local_port

    def create_connection(
        self, address: tuple[str, int], timeout: float | None = None, source_address=None
    ) -> Any:
        if tuple(address) not in self._routes:
            raise AssertionError(f"unmapped socket target {address!r}")
        self.calls.append((tuple(address), timeout, source_address))
        return self._original(
            (LOCAL_IP, self._routes[tuple(address)]), timeout, source_address
        )


@pytest.fixture
def loopback_router(monkeypatch: pytest.MonkeyPatch) -> LoopbackRouter:
    """Install the fail-closed loopback socket router for one test."""
    router = LoopbackRouter(socket.create_connection)
    monkeypatch.setattr(socket, "create_connection", router.create_connection)
    return router


@pytest.fixture
def test_dns_policy() -> DnsPolicy:
    """Public-IP DNS answers for test hostnames; production rules unchanged."""
    return DnsPolicy(
        {
            "employer.test": (PRIMARY_IP,),
            "careers.employer.test": (REDIRECT_IP,),
        }
    )


def make_valid_url(
    policy: DnsPolicy,
    path: str = "/",
    *,
    host: str = "employer.test",
    scheme: str = "http",
) -> ValidatedUrl:
    """Construct a production ValidatedUrl against the test DNS policy."""
    return validate_public_url(
        f"{scheme}://{host}{path}", allowed_domains=ALLOWLIST, resolver=policy.resolve
    )


def make_fetcher(
    policy: DnsPolicy, **overrides: Any
) -> SafeHttpPageFetcher:
    """Construct a production fetcher with the test allowlist and DNS policy."""
    options: dict[str, Any] = {
        "allowed_domains": ALLOWLIST,
        "dns_policy": policy,
    }
    options.update(overrides)
    return SafeHttpPageFetcher(**options)


class _TestServer:
    """Deterministic threaded HTTP/HTTPS server with route and trickle control."""

    def __init__(self) -> None:
        self.state: dict[str, Any] = {"routes": {}, "requests": [], "sni_names": []}
        state = self.state

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                state["requests"].append(self.path)
                route = state["routes"].get(self.path, state["routes"].get("*"))
                if route is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                if route.get("delay"):
                    threading.Event().wait(route["delay"])
                if route.get("header_trickle"):
                    self.wfile.write(b"HTTP/1.1 200 OK\r\n")
                    self.wfile.flush()
                    for piece, pause in route["header_trickle"]:
                        self.wfile.write(piece)
                        self.wfile.flush()
                        time.sleep(pause)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    if not route.get("skip_body"):
                        self.wfile.write(route.get("body", b"<html>ok</html>"))
                        self.wfile.flush()
                    return
                status = route.get("status", 200)
                self.send_response(status)
                content_type = route.get("content_type", "text/html; charset=utf-8")
                self.send_header("Content-Type", content_type)
                for key, value in route.get("headers", {}).items():
                    self.send_header(key, value)
                body = self._encoded_body(route)
                if route.get("trickle") is None:
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    if route.get("trickle") is not None:
                        for piece, pause in route["trickle"]:
                            self.wfile.write(piece)
                            self.wfile.flush()
                            time.sleep(pause)
                    else:
                        if body:
                            self.wfile.write(body)
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def _encoded_body(self, route: dict[str, Any]) -> bytes:
                body = route.get("body", b"<html><body>Example</body></html>")
                if route.get("skip_encoding"):
                    return body
                encoding = route.get("content_encoding")
                if encoding == "gzip":
                    return gzip.compress(body)
                if encoding == "deflate":
                    compressor = zlib.compressobj(wbits=-zlib.MAX_WBITS)
                    return compressor.compress(body) + compressor.flush()
                return body

        self._server = http.server.ThreadingHTTPServer((LOCAL_IP, 0), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True
        )
        self._thread.start()

    def enable_tls(
        self, certfile: str, keyfile: str
    ) -> None:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=certfile, keyfile=keyfile)
        context.sni_callback = lambda sock, name, ctx: self.state["sni_names"].append(
            name
        )
        self._server.socket = context.wrap_socket(
            self._server.socket, server_side=True
        )

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


@pytest.fixture
def local_server() -> Iterator[_TestServer]:
    """Serve deterministic HTTP responses on loopback without external network."""
    server = _TestServer()
    try:
        yield server
    finally:
        server.close()


@pytest.fixture
def issue_certificate(tmp_path: Path) -> Callable[[str], tuple[str, str, str]]:
    """Issue local CA-signed test certificates for explicit SAN hostnames."""
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "CareerAlign Test CA")])
    now = datetime.now(timezone.utc)
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=False,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )
    ca_path = tmp_path / "test-ca.pem"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))

    def _issue(hostname: str) -> tuple[str, str, str]:
        key = ec.generate_private_key(ec.SECP256R1())
        cert = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, hostname)]))
            .issuer_name(ca_name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=1))
            .not_valid_after(now + timedelta(hours=1))
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=True,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=False,
                    crl_sign=False,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .add_extension(
                x509.SubjectAlternativeName([x509.DNSName(hostname)]),
                critical=False,
            )
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(
                    ca_key.public_key()
                ),
                critical=False,
            )
            .sign(ca_key, hashes.SHA256())
        )
        cert_path = tmp_path / f"{hostname}.pem"
        key_path = tmp_path / f"{hostname}.key"
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        key_path.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.TraditionalOpenSSL,
                serialization.NoEncryption(),
            )
        )
        return str(ca_path), str(cert_path), str(key_path)

    return _issue


def install_test_ca(
    monkeypatch: pytest.MonkeyPatch, ca_pem: str
) -> list[ssl.SSLContext]:
    """Inject a local CA into the real verifying SSL context (test-only)."""
    import backend.employer.fetcher as fetcher_module

    original = fetcher_module.create_ssl_context
    contexts: list[ssl.SSLContext] = []

    def _trusted_context(*args: Any, **kwargs: Any) -> ssl.SSLContext:
        assert kwargs.get("verify") is True
        assert kwargs.get("trust_env") is False
        context = original(*args, **kwargs)
        assert context.verify_mode == ssl.CERT_REQUIRED
        context.load_verify_locations(cafile=ca_pem)
        contexts.append(context)
        return context

    monkeypatch.setattr(fetcher_module, "create_ssl_context", _trusted_context)
    return contexts
