"""SSRF-safe fetching, HTML → text, and prompt-injection signals.

Fetched pages are untrusted data. URLs come from search results the model chose, so the fetcher refuses non-http(s)
schemes and any host that resolves to a private, loopback, link-local, multicast or reserved address — including
after redirects. Page text that tries to instruct the model is flagged; the pipeline passes it on as quoted data
only (``omega_nano``'s ``untrusted_tool_observation`` principle).
"""

from __future__ import annotations

import hashlib
import ipaddress
import re
import socket
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urlsplit

MAX_BYTES = 2_000_000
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


def check_url(url: str, resolve: bool = True) -> None:
    """Raise ``UnsafeURLError`` unless the URL is http(s) to a public host."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise UnsafeURLError(f"scheme {parts.scheme!r} not allowed")
    host = parts.hostname
    if not host:
        raise UnsafeURLError("missing host")
    if host.lower() in ("localhost",) or host.lower().endswith(".localhost") or host.lower().endswith(".local"):
        raise UnsafeURLError("local host not allowed")
    try:
        ipaddress.ip_address(host)
        literal = True
    except ValueError:
        literal = False
    if literal:
        if not _ip_is_public(host):
            raise UnsafeURLError(f"non-public address {host}")
        return
    if resolve:
        try:
            infos = socket.getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80))
        except socket.gaierror as exc:
            raise UnsafeURLError(f"cannot resolve {host}: {exc}") from exc
        for info in infos:
            if not _ip_is_public(info[4][0]):
                raise UnsafeURLError(f"{host} resolves to non-public address {info[4][0]}")


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401 - urllib API
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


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
    """Fetch one page under the safety policy (network access; not exercised by the offline tests)."""
    check_url(url)
    opener = urllib.request.build_opener(_SafeRedirect())
    req = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept": "text/html,text/plain"})
    with opener.open(req, timeout=timeout_s) as r:
        ctype = r.headers.get("Content-Type", "text/html").split(";")[0].strip().lower()
        if not (ctype.startswith("text/") or ctype in ("application/xhtml+xml",)):
            raise UnsafeURLError(f"unsupported content type {ctype}")
        raw = r.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raw = raw[:max_bytes]
        charset = r.headers.get_content_charset() or "utf-8"
    return document_from_html(url, raw.decode(charset, errors="replace"), ctype)
