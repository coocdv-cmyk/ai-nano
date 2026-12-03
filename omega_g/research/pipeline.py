"""Research orchestration with pluggable search providers.

The model decides *what* to look for (queries) and *how* to phrase the answer. The pipeline decides what may leave
the machine (privacy gate), what may be fetched (SSRF policy), how much each source counts (tiers, independence)
and whether the final answer is allowed out (grounding gate).

Providers:
- ``StaticSearchProvider`` — an offline corpus (tests, curated regulation packs, air-gapped audits)
- ``SearxngProvider``      — a self-hosted SearXNG metasearch instance (zero cost; JSON output must be enabled in
                             its settings). Network code, not exercised by the offline tests.
"""

from __future__ import annotations

import json
import secrets
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, NamedTuple, Protocol

from .evidence import Evidence, best_passages
from .fetch import Document, document_from_html, fetch
from .grounding import GroundingReport, check_answer
from .privacy import PrivacyPolicy, sanitize
from .sources import classify
from .text import content_tokens


class SearchHit(NamedTuple):
    url: str
    title: str
    snippet: str


class SearchProvider(Protocol):
    def search(self, query: str, k: int) -> list[SearchHit]: ...


class StaticSearchProvider:
    """Lexical search over an in-memory ``{url: (title, html)}`` corpus; also serves as its fetcher."""

    def __init__(self, corpus: dict[str, tuple[str, str]]):
        self.corpus = corpus

    def search(self, query: str, k: int) -> list[SearchHit]:
        q = content_tokens(query)
        scored = []
        for url, (title, html) in self.corpus.items():
            doc = document_from_html(url, html)
            score = len(q & content_tokens(title + " " + doc.text))
            if score:
                scored.append((score, url, title, doc.text[:200]))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [SearchHit(u, t, s) for _, u, t, s in scored[:k]]

    def fetch(self, url: str) -> Document:
        title, html = self.corpus[url]
        doc = document_from_html(url, html)
        doc.title = doc.title or title
        return doc


class SearxngProvider:
    def __init__(self, base_url: str, timeout_s: float = 20.0, language: str = "all"):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.language = language

    def search(self, query: str, k: int) -> list[SearchHit]:
        params = urllib.parse.urlencode({"q": query, "format": "json", "language": self.language})
        with urllib.request.urlopen(f"{self.base_url}/search?{params}", timeout=self.timeout_s) as r:
            data = json.loads(r.read().decode("utf-8"))
        return [SearchHit(x.get("url", ""), x.get("title", ""), x.get("content", ""))
                for x in data.get("results", [])[:k] if x.get("url")]


@dataclass
class ResearchBundle:
    question: str
    evidence: dict[int, Evidence] = field(default_factory=dict)
    blocked_queries: list[tuple[str, str]] = field(default_factory=list)
    sent_queries: list[str] = field(default_factory=list)
    fetch_errors: list[tuple[str, str]] = field(default_factory=list)

    def sources_block(self, nonce: str | None = None) -> str:
        """Numbered evidence for the model's context, clearly marked as untrusted quoted data.

        Page-controlled text (passage, title, URL) can never close the wrapper early: angle brackets are neutralised
        and the wrapper tags carry a per-call random nonce that the page cannot know.
        """
        nonce = nonce or secrets.token_hex(8)
        lines = []
        for ev in self.evidence.values():
            flag = f" [WARNING: page contains instruction-like text {ev.injection}]" if ev.injection else ""
            lines.append(f"{_neutralise(ev.cite())}{_neutralise(flag)}\n"
                         f"<untrusted_source_text nonce=\"{nonce}\">\n{_neutralise(ev.passage)}\n"
                         f"</untrusted_source_text nonce=\"{nonce}\">")
        return "\n\n".join(lines)


def _neutralise(text: str) -> str:
    return text.replace("<", "‹").replace(">", "›")


class ResearchPipeline:
    def __init__(self, provider: SearchProvider, jurisdiction: str, policy: PrivacyPolicy | None = None,
                 fetcher: Callable[[str], Document] | None = None, max_docs: int = 8, per_domain: int = 2,
                 passages_per_doc: int = 2, max_tier: int = 4):
        self.provider = provider
        self.jurisdiction = jurisdiction
        self.policy = policy or PrivacyPolicy()
        self.fetcher = fetcher or getattr(provider, "fetch", None) or fetch
        self.max_docs, self.per_domain, self.passages_per_doc = max_docs, per_domain, passages_per_doc
        self.max_tier = max_tier

    def gather(self, question: str, queries: list[str]) -> ResearchBundle:
        bundle = ResearchBundle(question)
        hits: dict[str, SearchHit] = {}
        for q in queries:
            res = sanitize(q, self.policy)
            if not res.allowed:
                bundle.blocked_queries.append((q, res.reason))
                continue
            bundle.sent_queries.append(res.query)
            for h in self.provider.search(res.query, k=self.max_docs):
                hits.setdefault(h.url, h)
        ranked = sorted(hits.values(), key=lambda h: (classify(h.url, self.jurisdiction).tier,
                                                      not classify(h.url, self.jurisdiction).in_jurisdiction))
        per_domain: dict[str, int] = {}
        next_id = 1
        for h in ranked:
            if len({e.url for e in bundle.evidence.values()}) >= self.max_docs:
                break
            src = classify(h.url, self.jurisdiction)
            if src.tier > self.max_tier or per_domain.get(src.domain, 0) >= self.per_domain:
                continue
            try:
                doc = self.fetcher(h.url)
            except Exception as exc:  # noqa: BLE001 - a failed source is recorded, not fatal
                bundle.fetch_errors.append((h.url, f"{type(exc).__name__}: {exc}"))
                continue
            per_domain[src.domain] = per_domain.get(src.domain, 0) + 1
            for passage, score in best_passages(question + " " + " ".join(queries), doc.text,
                                                k=self.passages_per_doc):
                bundle.evidence[next_id] = Evidence(next_id, h.url, src, passage, score, doc.sha256,
                                                    doc.retrieved_at, doc.title or h.title, doc.injection)
                next_id += 1
        return bundle

    def gate(self, answer: str, bundle: ResearchBundle, tool_outputs: dict[int, str] | None = None) -> GroundingReport:
        return check_answer(answer, bundle.evidence, tool_outputs, bundle.question)
