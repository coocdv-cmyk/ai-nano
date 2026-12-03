"""Cross-source comparison: decide what the sources jointly support, or say that they disagree.

Input: assertions about one key ("AE.vat.standard_rate") extracted from different sources, each with a tier, a
registrable domain (the unit of independence) and optional effective/published dates. Output: a verdict whose status
the model must respect in its answer:

- ``confirmed``          an official source plus at least one independent source agree, no official dissent
- ``single_official``    exactly one official domain, no official dissent (answer, and say it rests on one source)
- ``resolved_by_date``   official sources disagree but the latest effective date ≤ as_of is unambiguous
- ``confirmed_secondary`` no official source; ≥ 2 independent tier-≤2 domains agree and none at tier ≤2 dissent
- ``conflict``           sources that matter disagree and nothing resolves it → abstain, show both sides
- ``insufficient``       too little or too weak evidence → abstain, say what is missing

Confidence values are ordinal labels for routing (answer / answer-with-caveat / escalate), not probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Optional, Union

from .sources import TIER_OFFICIAL, TIER_STANDARD, SourceInfo

Value = Union[Decimal, str]
CONFIDENCE = {"confirmed": 0.95, "resolved_by_date": 0.85, "single_official": 0.8, "confirmed_secondary": 0.7,
              "conflict": 0.0, "insufficient": 0.0}
ANSWERABLE = frozenset({"confirmed", "resolved_by_date", "single_official", "confirmed_secondary"})


@dataclass(frozen=True)
class Assertion:
    key: str
    value: Value
    source: SourceInfo
    evidence_id: int
    unit: str = ""
    effective: Optional[date] = None
    published: Optional[date] = None


@dataclass
class Verdict:
    key: str
    status: str
    value: Optional[Value]
    confidence: float
    supporting: list[Assertion] = field(default_factory=list)
    dissenting: list[Assertion] = field(default_factory=list)
    rationale: str = ""

    @property
    def answerable(self) -> bool:
        return self.status in ANSWERABLE


def _norm(v: Value) -> Value:
    if isinstance(v, Decimal):
        return v.normalize()
    try:
        return Decimal(str(v).strip().rstrip("%").replace(",", "")).normalize()
    except InvalidOperation:
        return " ".join(str(v).casefold().split())


def decide(assertions: list[Assertion], as_of: Optional[date] = None) -> Verdict:
    if not assertions:
        return Verdict("", "insufficient", None, 0.0, rationale="no assertions")
    key = assertions[0].key
    if any(a.key != key for a in assertions):
        raise ValueError("all assertions must share one key")
    if as_of is not None:
        assertions = [a for a in assertions if a.effective is None or a.effective <= as_of]
        if not assertions:
            return Verdict(key, "insufficient", None, 0.0, rationale="nothing in force at the as-of date")
    groups: dict[Value, list[Assertion]] = {}
    for a in assertions:
        groups.setdefault(_norm(a.value), []).append(a)

    def domains(items, max_tier=4):
        return {a.source.domain for a in items if a.source.tier <= max_tier}

    official = {v: g for v, g in groups.items() if domains(g, TIER_OFFICIAL)}
    if len(official) == 1:
        (v, g), = official.items()
        dissent = [a for vv, gg in groups.items() if vv != v for a in gg]
        if len(domains(g)) >= 2:
            return Verdict(key, "confirmed", v, CONFIDENCE["confirmed"], g, dissent,
                           f"official source(s) {sorted(domains(g, 1))} plus independent agreement")
        return Verdict(key, "single_official", v, CONFIDENCE["single_official"], g, dissent,
                       f"one official domain {sorted(domains(g, 1))}; no independent confirmation")
    if len(official) > 1:
        dated = [(a.effective, v) for v, g in official.items() for a in g
                 if a.source.tier == TIER_OFFICIAL and a.effective is not None]
        if dated:
            latest = max(d for d, _ in dated)
            winners = {v for d, v in dated if d == latest}
            if len(winners) == 1:
                v = winners.pop()
                dissent = [a for vv, gg in groups.items() if vv != v for a in gg]
                return Verdict(key, "resolved_by_date", v, CONFIDENCE["resolved_by_date"], groups[v], dissent,
                               f"official sources disagree; latest effective date {latest} decides")
        return Verdict(key, "conflict", None, 0.0, [], [a for g in official.values() for a in g],
                       "official sources disagree and no effective date resolves it")
    strong = {v: g for v, g in groups.items() if domains(g, TIER_STANDARD)}
    if len(strong) == 1:
        (v, g), = strong.items()
        if len(domains(g, TIER_STANDARD)) >= 2:
            dissent = [a for vv, gg in groups.items() if vv != v for a in gg]
            return Verdict(key, "confirmed_secondary", v, CONFIDENCE["confirmed_secondary"], g, dissent,
                           "no official source; two or more independent professional sources agree")
    if len(strong) > 1:
        return Verdict(key, "conflict", None, 0.0, [], [a for g in strong.values() for a in g],
                       "professional sources disagree and no official source settles it")
    return Verdict(key, "insufficient", None, 0.0, [], assertions,
                   "only low-tier or single-source evidence; find an official source")
