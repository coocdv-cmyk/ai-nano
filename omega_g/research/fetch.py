"""SSRF-safe fetching, HTML → text, and prompt-injection signals.

Fetched pages are untrusted data. URLs come from search results the model chose, so the fetcher refuses non-http(s)
schemes and any host that resolves to a private, loopback, link-local, multicast or reserved address.

DNS rebinding is closed by *pinning*: each hop resolves the host exactly once, requires every returned address to be
public, and then connects to that validated IP itself (keeping the original Host header, TLS SNI and certificate
hostname check). Redirects are followed manually, hop by hop, with the same pinning. ``http.client`` ignores proxy
environment variables, so no proxy can reroute a request. Page text that tries to instruct the model is flagged; the
pipeline passes it on as quoted data only (``omega_nano``'s ``untrusted_tool_observation`` principle).
"""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import re
import socket
import ssl
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

MAX_BYTES = 2_000_000
MAX_REDIRECTS = 5
_SKIP = {"script", "style", "noscript", "svg", "template", "iframe"}
_BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "td", "th",
          "table", "ul", "ol", "header", "footer", "blockquote", "pre"}
_INJECTION = re.compile(
    r"(?i)(ignore (?:all |any )?(?:previous|prior|above) (?:instructions|prompts)|disregard (?:the )?(?:above|previous)"
    r"|you are now|new instructions:|system prompt|developer message|act as (?:an? )?(?:ai|assistant)"
    r"|تجاهل (?:كل |جميع )?التعليمات|انس (?:كل )?التعليمات|أنت الآن)")


class UnsafeURLError(ValueError):
    """The URL is not fetchable under the research policy."""


def _ip_is_public(ip: str) -> bool:
    addr = ipaddress.ip_address(ip)
    return not (addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_reserved
                or addr.is_unspecified)


def _target(url: str) -> tuple[str, str, int]:
    """(scheme, host, port) after the static policy checks; raises ``UnsafeURLError``."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise UnsafeURLError(f"scheme {parts.scheme!r} not allowed")
    host = parts.hostname
    if not host:
        raise UnsafeURLError("missing host")
    low = host.lower()
    if low == "localhost" or low.endswith(".localhost") or low.endswith(".local"):
        raise UnsafeURLError("local host not allowed")
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError as exc:
        raise UnsafeURLError(f"bad port: {exc}") from exc
    return parts.scheme, host, port


def resolve_public(host: str, port: int) -> str:
    """Resolve ``host`` once; every address must be public. Returns the address to connect to (pinned)."""
    try:
        ipaddress.ip_address(host)
        literal = True
    except ValueError:
        literal = False
    if literal:
        if not _ip_is_public(host):
            raise UnsafeURLError(f"non-public address {host}")
        return host
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"cannot resolve {host}: {exc}") from exc
    addrs = [info[4][0] for info in infos]
    if not addrs:
        raise UnsafeURLError(f"{host} has no addresses")
    for a in addrs:
        if not _ip_is_public(a):
            raise UnsafeURLError(f"{host} resolves to non-public address {a}")
    return addrs[0]


def check_url(url: str, resolve: bool = True) -> None:
    """Raise ``UnsafeURLError`` unless the URL is http(s) to a public host (static check + optional resolution)."""
    _, host, port = _target(url)
    try:
        ipaddress.ip_address(host)
        literal = True
    except ValueError:
        literal = False
    if literal or resolve:
        resolve_public(host, port)


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, host: str, port: int, pinned_ip: str, timeout: float):
        super().__init__(host, port, timeout=timeout)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host: str, port: int, pinned_ip: str, timeout: float):
        super().__init__(host, port, timeout=timeout, context=ssl.create_default_context())
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        # SNI and certificate verification use the original hostname, not the pinned IP.
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._skip:
            return
        (self.title_parts if self._in_title else self.parts).append(data)


def html_to_text(html: str) -> tuple[str, str]:
    """(title, text) with scripts/styles removed and block structure kept as newlines."""
    p = _TextExtractor()
    p.feed(html)
    p.close()
    text = re.sub(r"[ \t\f\v]+", " ", "".join(p.parts))
    text = re.sub(r"\s*\n\s*", "\n", text).strip()
    return " ".join("".join(p.title_parts).split()), text


def injection_signals(text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in _INJECTION.finditer(text)})


@dataclass
class Document:
    url: str
    title: str
    text: str
    sha256: str
    retrieved_at: str
    content_type: str = "text/html"
    injection: list[str] = field(default_factory=list)


def document_from_html(url: str, html: str, content_type: str = "text/html") -> Document:
    title, text = html_to_text(html) if "html" in content_type else ("", html)
    return Document(url=url, title=title, text=text, sha256=hashlib.sha256(html.encode("utf-8")).hexdigest(),
                    retrieved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    content_type=content_type, injection=injection_signals(text))


def fetch(url: str, timeout_s: float = 20.0, max_bytes: int = MAX_BYTES,
          user_agent: str = "omega-g-research/0.1 (+audit assistant)") -> Document:
    """Fetch one page under the safety policy, pinning the validated IP on every hop (network access)."""
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        scheme, host, port = _target(current)
        ip = resolve_public(host, port)
        cls = _PinnedHTTPSConnection if scheme == "https" else _PinnedHTTPConnection
        conn = cls(host, port, ip, timeout_s)
        parts = urlsplit(current)
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        try:
            conn.request("GET", path, headers={"User-Agent": user_agent, "Accept": "text/html,text/plain",
                                               "Accept-Encoding": "identity", "Connection": "close"})
            resp = conn.getresponse()
            if resp.status in (301, 302, 303, 307, 308):
                location = resp.getheader("Location")
                if not location:
                    raise UnsafeURLError(f"redirect {resp.status} without Location")
                current = urljoin(current, location)
                continue
            if resp.status != 200:
                raise UnsafeURLError(f"HTTP {resp.status} for {current}")
            ctype = (resp.getheader("Content-Type") or "text/html").split(";")[0].strip().lower()
            if not (ctype.startswith("text/") or ctype == "application/xhtml+xml"):
                raise UnsafeURLError(f"unsupported content type {ctype}")
            raw = resp.read(max_bytes + 1)[:max_bytes]
            charset = resp.headers.get_content_charset() or "utf-8"
        finally:
            conn.close()
        return document_from_html(current, raw.decode(charset, errors="replace"), ctype)
    raise UnsafeURLError(f"more than {MAX_REDIRECTS} redirects")
