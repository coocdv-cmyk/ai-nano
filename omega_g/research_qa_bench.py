"""A2-2 RESEARCH-QA mini benchmark: triangulation verdicts, no client data.

Each item is a set of source assertions about one jurisdiction fact. The expected behaviour is the
verdict from `omega_g.research.consensus.decide`: answer only when the sources agree, otherwise abstain.
Seeds >= 1_000_000 are reserved for sealed builds.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from datetime import date

from .research.consensus import Assertion, decide
from .research.sources import SourceInfo


@dataclass(frozen=True)
class QAItem:
    id: str
    key: str
    question: str
    expected_status: str
    assertions: list[Assertion]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["assertions"] = [{"key": a.key, "value": str(a.value), "evidence_id": a.evidence_id}
                           for a in self.assertions]
        return d


def _src(domain: str, tier: int, label: str) -> SourceInfo:
    return SourceInfo(url=f"https://{domain}/rule", host=domain, domain=domain, tier=tier,
                      label=label, in_jurisdiction=True)


def generate(n: int, seed: int = 1_000_003) -> list[QAItem]:
    rng = random.Random(f"omega-research-qa-v1:{seed}")
    statuses = ("confirmed", "conflict", "insufficient")
    out = []
    for i in range(n):
        status = statuses[i % len(statuses)]
        key = f"AE.vat.rate.{i:04d}"
        asr = []
        if status == "confirmed":
            value = rng.choice((5, 8, 10, 15))
            asr = [Assertion(key, value, _src("tax.gov.ae", 1, "FTA"), 1),
                   Assertion(key, value, _src("ifrs.org", 2, "IFRS"), 2)]
        elif status == "conflict":
            asr = [Assertion(key, 5, _src("tax.gov.ae", 1, "FTA"), 1),
                   Assertion(key, 8, _src("mof.gov.ae", 1, "MoF"), 2)]
        else:
            asr = [Assertion(key, 5, _src("random-blog.example", 4, "blog"), 1)]
        q = ("What is the standard VAT rate in the UAE for this worked case? "
             f"Sources supplied: {len(asr)}.")
        out.append(QAItem(id=f"research-qa-v1-{seed}-{i:05d}", key=key, question=q,
                          expected_status=status, assertions=asr))
    return out


def verify(item: QAItem, as_of: date = date(2026, 12, 3)) -> dict:
    v = decide(item.assertions, as_of=as_of)
    ok = v.status == item.expected_status
    abstained = not v.answerable
    return {"id": item.id, "expected": item.expected_status, "got": v.status,
            "answerable": v.answerable, "abstained": abstained, "ok": ok}
