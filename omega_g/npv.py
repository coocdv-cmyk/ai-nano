"""Number Provenance Verifier (NPV) — EXP-O-PLAN §5-I3.

Rule: every number in a final answer must be traceable to (a) a number in the inputs, (b) a number printed by a tool
that actually ran in the same trace, or (c) an explicit allow-list of constants. A number that is merely the rounded
restatement of a sourced number (``1234.5678`` → ``1,234.57``) is accepted. A percentage matches its fraction
(``15%`` ↔ ``0.15``). Anything else is flagged as *unsupported*: in training it is a reward penalty, at runtime the
answer is rejected and the model is asked to recompute with a tool.

NPV proves provenance, not correctness: a sourced number can still be the wrong one. Correctness is the job of the
task verifier (pytest, MathVerifier, the ledger invariants, the unit checker). The two are complementary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Iterable

from .numbers import NumberToken, extract_numbers

DEFAULT_ALLOWED = frozenset(Decimal(x) for x in ("0", "1", "2", "100"))


def _variants(tok: NumberToken) -> set[Decimal]:
    v = tok.value
    out = {v}
    if tok.is_percent:
        out.add(v / Decimal(100))
    return out


def _source_variants(tok: NumberToken) -> set[Decimal]:
    v = tok.value
    out = {v}
    if tok.is_percent:
        out.add(v / Decimal(100))
    else:
        out.add(v * Decimal(100))  # a source 0.15 supports an answer "15%"
    return out


@dataclass
class NPVResult:
    total: int
    supported: list[NumberToken] = field(default_factory=list)
    unsupported: list[NumberToken] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.unsupported

    @property
    def score(self) -> float:
        """Fraction of answer numbers with provenance (1.0 for an answer without numbers)."""
        return 1.0 if self.total == 0 else len(self.supported) / self.total

    def to_dict(self) -> dict:
        return {"ok": self.ok, "total": self.total, "score": round(self.score, 6),
                "unsupported": [t.text for t in self.unsupported]}


class NumberProvenanceVerifier:
    def __init__(self, allowed: Iterable[Decimal | int | str] = DEFAULT_ALLOWED,
                 rel_tol: Decimal | str = "1e-9", accept_rounding: bool = True):
        self.allowed = {Decimal(str(a)) for a in allowed}
        self.rel_tol = Decimal(str(rel_tol))
        self.accept_rounding = accept_rounding

    def _matches(self, answer: Decimal, source: Decimal, answer_decimals: int) -> bool:
        if answer == source:
            return True
        # Purely relative: an absolute floor would let any tiny value (1.6e-19, 6.6e-34) "match" the allowed 0.
        scale = max(abs(answer), abs(source))
        if abs(answer - source) <= self.rel_tol * scale:
            return True
        if self.accept_rounding and answer_decimals <= 12:
            q = Decimal(1).scaleb(-answer_decimals)
            try:
                if source.quantize(q, rounding=ROUND_HALF_UP) == answer:
                    return True
            except InvalidOperation:  # source too large for this precision: not a rounded restatement
                return False
        return False

    def check(self, answer: str, sources: Iterable[str]) -> NPVResult:
        """Verify ``answer`` against the concatenated ``sources`` (inputs + tool outputs)."""
        pool: set[Decimal] = set(self.allowed)
        for text in sources:
            for tok in extract_numbers(text, ignore_list_markers=False):
                if tok.valid:
                    pool |= _source_variants(tok)
        result = NPVResult(total=0)
        for tok in extract_numbers(answer):
            result.total += 1
            if tok.valid and any(self._matches(v, s, tok.decimals) for v in _variants(tok) for s in pool):
                result.supported.append(tok)
            else:
                result.unsupported.append(tok)
        return result
