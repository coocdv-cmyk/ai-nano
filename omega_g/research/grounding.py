"""Final-answer grounding gate — the last line of defence against hallucination.

Citation syntax the model is trained to emit:

- ``[3]``  web evidence #3 from the research bundle
- ``[T2]`` tool output #2 (a calculation, an engine run, a query on the client's books)

A sentence is *factual* if it contains a number or at least ``factual_min_words`` content words; short connective
sentences ("In summary:") are exempt. Every factual sentence must cite at least one source, and at least one of the
cited sources must pass ``evidence.supports``. The whole answer must also pass NPV against the cited material and
the question. Any failure fails the answer: the runtime then asks the model to repair it or to abstain.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..npv import NumberProvenanceVerifier
from ..numbers import extract_numbers
from .evidence import Evidence, supports
from .text import content_tokens, sentences

_CITE = re.compile(r"\[(T?\d+)\]")


@dataclass
class SentenceCheck:
    sentence: str
    citations: list[str]
    ok: bool
    reason: str = ""


@dataclass
class GroundingReport:
    ok: bool
    checks: list[SentenceCheck] = field(default_factory=list)
    npv_unsupported: list[str] = field(default_factory=list)

    @property
    def failures(self) -> list[SentenceCheck]:
        return [c for c in self.checks if not c.ok]

    def to_dict(self) -> dict:
        return {"ok": self.ok, "failures": [{"sentence": c.sentence, "reason": c.reason} for c in self.failures],
                "npv_unsupported": self.npv_unsupported}


def check_answer(answer: str, evidence: dict[int, Evidence], tool_outputs: dict[int, str] | None = None,
                 question: str = "", min_coverage: float = 0.6, factual_min_words: int = 4) -> GroundingReport:
    tool_outputs = tool_outputs or {}
    checks: list[SentenceCheck] = []
    cited_material: list[str] = [question]
    for sent in sentences(answer):
        cites = _CITE.findall(sent)
        bare = _CITE.sub("", sent).strip()
        has_number = bool(extract_numbers(bare))
        factual = has_number or len(content_tokens(bare)) >= factual_min_words
        if not factual:
            checks.append(SentenceCheck(sent, cites, True, "non-factual"))
            continue
        if not cites:
            checks.append(SentenceCheck(sent, cites, False, "factual sentence without a citation"))
            continue
        reasons, supported = [], False
        for c in cites:
            if c.startswith("T"):
                out = tool_outputs.get(int(c[1:]))
                if out is None:
                    reasons.append(f"{c}: unknown tool output")
                    continue
                cited_material.append(out)
                # A tool citation proves numbers, not prose: every number must come from that output.
                if NumberProvenanceVerifier().check(bare, [out, question]).ok:
                    supported = True
                else:
                    reasons.append(f"{c}: numbers not found in tool output")
            else:
                ev = evidence.get(int(c))
                if ev is None:
                    reasons.append(f"[{c}]: unknown evidence id")
                    continue
                cited_material.append(ev.passage)
                s = supports(bare, ev.passage, min_coverage)
                if s.ok:
                    supported = True
                else:
                    why = []
                    if s.missing_numbers:
                        why.append(f"numbers {list(s.missing_numbers)} absent")
                    if s.negation_mismatch:
                        why.append("negation mismatch")
                    if s.coverage < min_coverage:
                        why.append(f"coverage {s.coverage} < {min_coverage}")
                    reasons.append(f"[{c}]: " + ", ".join(why))
        checks.append(SentenceCheck(sent, cites, supported, "" if supported else "; ".join(reasons)))
    npv = NumberProvenanceVerifier().check(_CITE.sub("", answer), cited_material)
    ok = all(c.ok for c in checks) and npv.ok
    return GroundingReport(ok, checks, [t.text for t in npv.unsupported])
