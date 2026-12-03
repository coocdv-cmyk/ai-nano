"""Evidence passages and a conservative support test.

``supports(claim, passage)`` is deliberately strict and cheap:

1. every number in the claim must appear in the passage (exact, via NPV — rounding allowed, invention not);
2. at least ``min_coverage`` of the claim's content words must appear in the passage;
3. negation must agree (a claim without "not/لا/غير" is not supported by a passage that negates, and vice versa).

Passing this test is *necessary*, not sufficient: lexical overlap cannot prove entailment. The trained model adds a
semantic entailment judgement on top, but it can never override a failure here — the gate only ever removes
claims, it never admits one the cheap checks rejected.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..npv import NumberProvenanceVerifier
from .sources import SourceInfo
from .text import content_tokens, has_negation, sentences

_NPV = NumberProvenanceVerifier(allowed=())  # in evidence matching even 0/1/100 must come from the passage


@dataclass(frozen=True)
class Support:
    ok: bool
    coverage: float
    missing_numbers: tuple[str, ...] = ()
    negation_mismatch: bool = False


def supports(claim: str, passage: str, min_coverage: float = 0.6) -> Support:
    words = content_tokens(claim)
    have = content_tokens(passage)
    coverage = 1.0 if not words else len(words & have) / len(words)
    npv = _NPV.check(claim, [passage])
    missing = tuple(t.text for t in npv.unsupported)
    neg_mismatch = has_negation(claim) != has_negation(passage)
    ok = coverage >= min_coverage and not missing and not neg_mismatch
    return Support(ok, round(coverage, 4), missing, neg_mismatch)


def passages(text: str, window: int = 2) -> list[str]:
    """Overlapping windows of ``window`` sentences (a fact often spans a sentence boundary)."""
    sents = sentences(text)
    if not sents:
        return []
    if len(sents) <= window:
        return [" ".join(sents)]
    return [" ".join(sents[i:i + window]) for i in range(len(sents) - window + 1)]


def best_passages(query: str, text: str, k: int = 3, window: int = 2) -> list[tuple[str, float]]:
    q = content_tokens(query)
    if not q:
        return []
    scored = []
    for p in passages(text, window):
        cov = len(q & content_tokens(p)) / len(q)
        if cov > 0:
            scored.append((p, round(cov, 4)))
    scored.sort(key=lambda x: (-x[1], len(x[0])))
    return scored[:k]


@dataclass
class Evidence:
    id: int
    url: str
    source: SourceInfo
    passage: str
    score: float
    doc_sha256: str
    retrieved_at: str
    title: str = ""
    injection: list[str] = field(default_factory=list)

    def cite(self) -> str:
        return f"[{self.id}] {self.title or self.source.label} — {self.url} (tier {self.source.tier}, retrieved " \
               f"{self.retrieved_at})"
