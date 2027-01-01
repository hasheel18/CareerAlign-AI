"""Deterministic unit tests for public employer URL and DNS validation."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Sequence

import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from backend.employer.errors import (  # noqa: E402
    EmployerCollectionError,
    EmployerCollectionErrorCode,
)
from backend.employer.urls import (  # noqa: E402
    DnsPolicy,
    ValidatedUrl,
    normalize_allowed_domains,
    validate_public_url,
    validate_redirect_target,
    validate_resolved_ips,
)

_ALLOWLIST = frozenset({"example.com", "careers.example.com", ".jobs.example.net"})
_PUBLIC_IP = "93.184.216.34"


def _resolver(*ips: str, host: str = "example.com"):
    def _resolve(candidate: str) -> Sequence[str]:
        assert candidate == host
        return ips

    return _resolve


def test_normalize_allowed_domains_and_subdomain_policy() -> None:
    """Allowlist entries are IDNA-normalized and support explicit subdomains."""
    assert normalize_allowed_domains(["Example.COM", ".Jobs.Example.Net"]) == frozenset(
        {"example.com", ".jobs.example.net"}
    )
    assert normalize_allowed_domains(["xn--bcher-kva.example"]) == frozenset(
        {"xn--bcher-kva.example"}
    )
    for bad in ("*.example.com", "https://example.com", "example.com:443", "", "a b"):
        with pytest.raises(EmployerCollectionError):
            normalize_allowed_domains([bad])


def test_validate_public_url_normalizes_and_pins_validated_ip() -> None:
    """Valid public URLs keep path/query, drop fragments, and pin one checked IP."""
    result = validate_public_url(
        "HTTPS://Careers.Example.COM:443/openings",
        allowed_domains=_ALLOWLIST,
        resolver=_resolver(_PUBLIC_IP, "1.1.1.1", host="careers.example.com"),
    )
    assert result.host == "careers.example.com"
    assert result.port == 443
    assert result.pinned_ip == _PUBLIC_IP
    assert result.url == "https://careers.example.com/openings"

    with_query = validate_public_url(
        "http://example.com/about?lang=en",
        allowed_domains=_ALLOWLIST,
        resolver=_resolver(_PUBLIC_IP),
    )
    assert with_query.port == 80
    assert with_query.url == "http://example.com/about?lang=en"

    idna = validate_public_url(
        "https://xn--bcher-kva.example/about",
        allowed_domains=frozenset({"xn--bcher-kva.example"}),
        resolver=_resolver("8.8.8.8", host="xn--bcher-kva.example"),
    )
    assert idna.host == "xn--bcher-kva.example"


@pytest.mark.parametrize(
    "raw",
    [
        None,
        123,
        "",
        " " + "https://example.com",
        "https://example.com\n",
        "https://" + "a" * 2_100,
        "ftp://example.com",
        "file:///etc/passwd",
        "https://user:pass@example.com",
        "https://example.com#frag",
        "https://example.com:8080",
        "https://example.com:22",
        "https://",
        "https://203.0.113.10",
        "https://[2001:db8::1]",
        "https://example.com\\@evil.com",
    ],
)
def test_invalid_urls_fail_closed(raw: Any) -> None:
    """Unsupported schemes, credentials, fragments, ports, and literals fail."""
    with pytest.raises(EmployerCollectionError) as exc:
        validate_public_url(raw, allowed_domains=_ALLOWLIST, resolver=_resolver(_PUBLIC_IP))
    assert exc.value.code is EmployerCollectionErrorCode.INVALID_URL
    assert _PUBLIC_IP not in str(exc.value)


def test_domain_allowlist_blocks_non_allowlisted_and_lookalike_hosts() -> None:
    """Exact and explicit subdomain entries prevent lookalike domains."""
    for host in ("evil.com", "evil-example.com", "example.org", "a.jobs.example.net.evil.com"):
        with pytest.raises(EmployerCollectionError) as exc:
            validate_public_url(
                f"https://{host}/", allowed_domains=_ALLOWLIST, resolver=_resolver(_PUBLIC_IP)
            )
        assert exc.value.code is EmployerCollectionErrorCode.ALLOWLIST_DENIED
    allowed_sub = validate_public_url(
        "https://eu.jobs.example.net/",
        allowed_domains=_ALLOWLIST,
        resolver=_resolver(_PUBLIC_IP, host="eu.jobs.example.net"),
    )
    assert allowed_sub.host == "eu.jobs.example.net"
    with pytest.raises(EmployerCollectionError) as apex:
        validate_public_url(
            "https://jobs.example.net/",
            allowed_domains=_ALLOWLIST,
            resolver=_resolver(_PUBLIC_IP, host="jobs.example.net"),
        )
    assert apex.value.code is EmployerCollectionErrorCode.ALLOWLIST_DENIED


@pytest.mark.parametrize(
    "ip",
    [
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "127.0.0.1",
        "0.0.0.0",
        "169.254.169.254",
        "169.254.1.1",
        "100.64.0.1",
        "224.0.0.1",
        "240.0.0.1",
        "::1",
        "fc00::1",
        "fe80::1",
        "ff02::1",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
    ],
)
def test_prohibited_ipv4_ipv6_and_metadata_addresses_are_rejected(ip: str) -> None:
    """All private, loopback, reserved, CGNAT, and mapped addresses fail closed."""
    with pytest.raises(EmployerCollectionError) as exc:
        validate_resolved_ips((ip,))
    assert exc.value.code is EmployerCollectionErrorCode.BLOCKED_ADDRESS
    assert ip not in str(exc.value)
    with pytest.raises(EmployerCollectionError):
        validate_public_url(
            "https://example.com/",
            allowed_domains=_ALLOWLIST,
            resolver=_resolver(ip),
        )


def test_mixed_dns_answers_and_resolver_failures_fail_closed() -> None:
    """A mixture of public and prohibited answers never produces a pinned IP."""
    with pytest.raises(EmployerCollectionError) as mixed:
        validate_public_url(
            "https://example.com/",
            allowed_domains=_ALLOWLIST,
            resolver=_resolver(_PUBLIC_IP, "10.0.0.5"),
        )
    assert mixed.value.code is EmployerCollectionErrorCode.BLOCKED_ADDRESS
    assert "10.0.0.5" not in str(mixed.value)

    with pytest.raises(EmployerCollectionError) as empty:
        validate_resolved_ips(())
    assert empty.value.code is EmployerCollectionErrorCode.BLOCKED_ADDRESS

    def _broken(_host: str) -> Sequence[str]:
        raise OSError("private DNS server 10.0.0.53 failed")

    with pytest.raises(EmployerCollectionError) as broken:
        validate_public_url(
            "https://example.com/", allowed_domains=_ALLOWLIST, resolver=_broken
        )
    assert broken.value.code is EmployerCollectionErrorCode.BLOCKED_ADDRESS
    assert "10.0.0.53" not in str(broken.value)


def test_redirect_target_validation_and_private_redirect_rejection() -> None:
    """Redirect targets are fully revalidated against allowlist and DNS policy."""
    current = validate_public_url(
        "https://example.com/",
        allowed_domains=_ALLOWLIST,
        resolver=_resolver(_PUBLIC_IP),
    )
    relative = validate_redirect_target(
        "/about?ref=home",
        current,
        allowed_domains=_ALLOWLIST,
        resolver=_resolver("8.8.4.4"),
    )
    assert relative.url == "https://example.com/about?ref=home"
    assert relative.pinned_ip == "8.8.4.4"

    absolute = validate_redirect_target(
        "https://careers.example.com/jobs",
        current,
        allowed_domains=_ALLOWLIST,
        resolver=_resolver(_PUBLIC_IP, host="careers.example.com"),
    )
    assert absolute.host == "careers.example.com"

    for target in (
        "http://169.254.169.254/latest/meta-data/",
        "https://10.0.0.5/internal",
        "https://evil.com/page",
        "https://admin:secret@careers.example.com/",
    ):
        with pytest.raises(EmployerCollectionError) as exc:
            validate_redirect_target(
                target,
                current,
                allowed_domains=_ALLOWLIST,
                resolver=_resolver("10.0.0.5", _PUBLIC_IP),
            )
        assert exc.value.code in {
            EmployerCollectionErrorCode.INVALID_URL,
            EmployerCollectionErrorCode.ALLOWLIST_DENIED,
            EmployerCollectionErrorCode.BLOCKED_ADDRESS,
        }
        assert "secret" not in str(exc.value)


def test_validated_url_enforces_invariants_at_construction() -> None:
    """ValidatedUrl cannot be constructed with inconsistent or unsafe fields."""
    valid = ValidatedUrl(
        original="HTTPS://Example.COM/openings",
        url="https://example.com/openings",
        host="example.com",
        port=443,
        pinned_ip=_PUBLIC_IP,
    )
    assert valid.port == 443
    assert valid.pinned_ip == _PUBLIC_IP

    forged_cases = [
        # Forged loopback pin or original (reported loopback SSRF bypass shape)
        {
            "original": "http://127.0.0.1/admin",
            "url": "https://example.com/",
            "host": "example.com",
            "port": 443,
            "pinned_ip": _PUBLIC_IP,
        },
        {
            "original": "https://example.com/",
            "url": "https://example.com/",
            "host": "example.com",
            "port": 443,
            "pinned_ip": "127.0.0.1",
        },
        # Mismatched-port bypass shape
        {
            "original": "https://example.com:8080/",
            "url": "https://example.com/",
            "host": "example.com",
            "port": 443,
            "pinned_ip": _PUBLIC_IP,
        },
        {
            "original": "https://example.com/",
            "url": "https://example.com/",
            "host": "example.com",
            "port": 8080,
            "pinned_ip": _PUBLIC_IP,
        },
        # Non-canonical URL, scheme mismatch, credentials, fragment, IP literal
        {
            "original": "https://example.com/",
            "url": "https://EXAMPLE.com/",
            "host": "example.com",
            "port": 443,
            "pinned_ip": _PUBLIC_IP,
        },
        {
            "original": "http://example.com/",
            "url": "https://example.com/",
            "host": "example.com",
            "port": 443,
            "pinned_ip": _PUBLIC_IP,
        },
        {
            "original": "https://admin:secret@example.com/",
            "url": "https://example.com/",
            "host": "example.com",
            "port": 443,
            "pinned_ip": _PUBLIC_IP,
        },
        {
            "original": "https://example.com/#frag",
            "url": "https://example.com/",
            "host": "example.com",
            "port": 443,
            "pinned_ip": _PUBLIC_IP,
        },
        {
            "original": "https://[::1]/",
            "url": "https://example.com/",
            "host": "example.com",
            "port": 443,
            "pinned_ip": _PUBLIC_IP,
        },
        # IDNA normalization, unsafe characters, malformed pin, bool port
        {
            "original": "https://example.com/",
            "url": "https://example.com/",
            "host": "Example.COM",
            "port": 443,
            "pinned_ip": _PUBLIC_IP,
        },
        {
            "original": "https://example.com/\u202e",
            "url": "https://example.com/",
            "host": "example.com",
            "port": 443,
            "pinned_ip": _PUBLIC_IP,
        },
        {
            "original": "https://example.com/",
            "url": "https://example.com/",
            "host": "example.com",
            "port": 443,
            "pinned_ip": "093.184.216.34",
        },
        {
            "original": "https://example.com/",
            "url": "https://example.com/",
            "host": "example.com",
            "port": True,
            "pinned_ip": _PUBLIC_IP,
        },
    ]
    for fields in forged_cases:
        with pytest.raises(EmployerCollectionError) as exc:
            ValidatedUrl(**fields)
        assert exc.value.code in {
            EmployerCollectionErrorCode.INVALID_URL,
            EmployerCollectionErrorCode.BLOCKED_ADDRESS,
        }
        assert "secret" not in str(exc.value)
        assert "127.0.0.1" not in str(exc.value)
        assert exc.value.__cause__ is None


def test_idna_hostname_is_normalized_during_validation() -> None:
    """Unicode hostnames are IDNA-normalized before allowlist and pinning."""
    result = validate_public_url(
        "https://b\u00fccher.example/",
        allowed_domains=frozenset({"xn--bcher-kva.example"}),
        resolver=_resolver("8.8.8.8", host="xn--bcher-kva.example"),
    )
    assert result.host == "xn--bcher-kva.example"
    assert result.url == "https://xn--bcher-kva.example/"


def test_https_to_http_redirect_downgrade_is_rejected() -> None:
    """HTTPS redirects may never downgrade to HTTP."""
    current = validate_public_url(
        "https://example.com/",
        allowed_domains=_ALLOWLIST,
        resolver=_resolver(_PUBLIC_IP),
    )
    for downgrade in (
        "http://example.com/",
        "HTTP://example.com/",
        "http://careers.example.com/jobs",
        "http:example.com/jobs",
    ):
        with pytest.raises(EmployerCollectionError) as exc:
            validate_redirect_target(
                downgrade,
                current,
                allowed_domains=_ALLOWLIST,
                resolver=_resolver(_PUBLIC_IP),
            )
        assert exc.value.code is EmployerCollectionErrorCode.INVALID_URL
        assert exc.value.__cause__ is None

    same_scheme = validate_redirect_target(
        "https://careers.example.com/jobs",
        current,
        allowed_domains=_ALLOWLIST,
        resolver=_resolver(_PUBLIC_IP, host="careers.example.com"),
    )
    assert same_scheme.url.startswith("https://")


def test_dns_policy_deadline_is_bounded_and_blocking_resolver_is_refused() -> None:
    """Hard deadlines use non-blocking pre-resolved DNS only."""
    policy = DnsPolicy({"example.com": (_PUBLIC_IP,)})
    expired = time.monotonic() - 1.0
    with pytest.raises(EmployerCollectionError) as timeout:
        policy.resolve("example.com", deadline=expired)
    assert timeout.value.code is EmployerCollectionErrorCode.TIMEOUT

    with pytest.raises(EmployerCollectionError) as blocked:
        validate_public_url(
            "https://example.com/",
            allowed_domains=_ALLOWLIST,
            deadline=time.monotonic() + 30,
        )
    assert blocked.value.code is EmployerCollectionErrorCode.TIMEOUT

    def _slow(_host: str):
        time.sleep(0.05)
        return (_PUBLIC_IP,)

    with pytest.raises(EmployerCollectionError) as slow:
        validate_public_url(
            "https://example.com/",
            allowed_domains=_ALLOWLIST,
            resolver=_slow,
            deadline=time.monotonic() + 0.01,
        )
    assert slow.value.code is EmployerCollectionErrorCode.TIMEOUT
    assert slow.value.__cause__ is None


def test_url_error_chains_are_sanitized() -> None:
    """Raw parsing exceptions stay local; public serialization is fixed."""
    import pickle

    with pytest.raises(EmployerCollectionError) as exc:
        validate_public_url(
            "https://example.com:not-a-port/",
            allowed_domains=_ALLOWLIST,
            resolver=_resolver(_PUBLIC_IP),
        )
    error = exc.value
    assert error.code is EmployerCollectionErrorCode.INVALID_URL
    assert error.__cause__ is None
    assert error.__context__ is None
    assert error._local_cause is not None
    assert "not-a-port" not in str(error)
    assert "not-a-port" not in repr(error)
    assert "not-a-port" not in str(error.as_dict())
    assert "not-a-port" not in str(pickle.loads(pickle.dumps(error)))
    assert pickle.loads(pickle.dumps(error)).as_dict() == error.as_dict()


def test_dns_policy_answers_are_canonicalized_and_immutable() -> None:
    """Callers cannot mutate hostname-to-IP answers after construction."""
    source = {"Example.COM": ["93.184.216.34"]}
    policy = DnsPolicy(source)
    assert dict(policy.answers) == {"example.com": ("93.184.216.34",)}
    assert policy.resolve("Example.COM") == ()

    source["example.com"] = ["127.0.0.1"]
    source["evil.com"] = ["10.0.0.5"]
    assert dict(policy.answers) == {"example.com": ("93.184.216.34",)}
    assert policy.resolve("example.com") == ("93.184.216.34",)
    with pytest.raises(TypeError):
        policy.answers["example.com"] = ("127.0.0.1",)  # type: ignore[index]

    with pytest.raises(EmployerCollectionError) as bad_key:
        DnsPolicy({"http://example.com": ("93.184.216.34",)})
    assert bad_key.value.code is EmployerCollectionErrorCode.INVALID_URL
    with pytest.raises(EmployerCollectionError) as bad_ip:
        DnsPolicy({"example.com": ("093.184.216.34",)})
    assert bad_ip.value.code is EmployerCollectionErrorCode.BLOCKED_ADDRESS
    with pytest.raises(EmployerCollectionError) as duplicate:
        DnsPolicy({"example.com": ("93.184.216.34",), "EXAMPLE.com": ("8.8.8.8",)})
    assert duplicate.value.code is EmployerCollectionErrorCode.INVALID_URL


def test_dns_policy_expiry_and_fetch_time_prohibited_checks() -> None:
    """Expiry is checked on every resolve; prohibited answers fail at fetch time."""
    valid = DnsPolicy({"example.com": (_PUBLIC_IP,)})
    assert valid.resolve("example.com", deadline=time.monotonic() + 30) == (_PUBLIC_IP,)

    expired_policy = DnsPolicy(
        {"example.com": (_PUBLIC_IP,)}, expires_at=time.monotonic() - 1
    )
    with pytest.raises(EmployerCollectionError) as expired:
        expired_policy.resolve("example.com", deadline=time.monotonic() + 30)
    assert expired.value.code is EmployerCollectionErrorCode.BLOCKED_ADDRESS

    with pytest.raises(EmployerCollectionError) as deadline:
        valid.resolve("example.com", deadline=time.monotonic() - 1)
    assert deadline.value.code is EmployerCollectionErrorCode.TIMEOUT

    # Malformed syntax fails at construction; prohibited addresses remain a
    # fetch-time validation responsibility.
    prohibited = DnsPolicy({"example.com": ("127.0.0.1",)})
    assert prohibited.resolve("example.com") == ("127.0.0.1",)
    with pytest.raises(EmployerCollectionError) as denied:
        validate_public_url(
            "https://example.com/",
            allowed_domains=_ALLOWLIST,
            resolver=prohibited.resolve,
        )
    assert denied.value.code is EmployerCollectionErrorCode.BLOCKED_ADDRESS
