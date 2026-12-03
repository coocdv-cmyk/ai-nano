"""Forensic data analytics: Benford first-digit test and journal-entry tests.

Benford conformity uses the mean absolute deviation with Nigrini's first-digit bands (≤0.006 close, ≤0.012
acceptable, ≤0.015 marginal, above that nonconformity). Results on fewer than ~300 amounts are reported with a
warning; a nonconforming result is a reason to look, never a finding on its own.

Journal-entry tests flag entries for the auditor; weekend days are a parameter because they differ by country and by
entity (take them from the jurisdiction pack, then confirm with the client).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Iterable

BENFORD_FIRST = {d: math.log10(1 + 1 / d) for d in range(1, 10)}
MAD_BANDS = ((0.006, "close conformity"), (0.012, "acceptable conformity"), (0.015, "marginally acceptable"))


def first_digit(x: Decimal) -> int | None:
    x = abs(x)
    if x == 0:
        return None
    s = format(x.normalize(), "E")  # "1.2345E+3"
    return int(s[0])


@dataclass
class BenfordResult:
    n: int
    observed: dict[int, float]
    expected: dict[int, float]
    chi_square: float
    mad: float
    conformity: str
    warning: str = ""


def benford(amounts: Iterable[Decimal], min_amount: Decimal = Decimal("10")) -> BenfordResult:
    digits = [first_digit(a) for a in amounts if abs(a) >= min_amount]
    digits = [d for d in digits if d]
    n = len(digits)
    if n == 0:
        raise ValueError("no amounts at or above min_amount")
    counts = Counter(digits)
    observed = {d: counts.get(d, 0) / n for d in range(1, 10)}
    chi = sum((counts.get(d, 0) - n * p) ** 2 / (n * p) for d, p in BENFORD_FIRST.items())
    mad = sum(abs(observed[d] - BENFORD_FIRST[d]) for d in range(1, 10)) / 9
    label = next((name for limit, name in MAD_BANDS if mad <= limit), "nonconformity")
    warn = "fewer than 300 amounts: treat the result as indicative only" if n < 300 else ""
    return BenfordResult(n, observed, dict(BENFORD_FIRST), round(chi, 4), round(mad, 6), label, warn)


@dataclass(frozen=True)
class JournalEntry:
    id: str
    posted: date
    account: str
    amount: Decimal
    user: str
    manual: bool = True
    description: str = ""


@dataclass
class JETResult:
    flags: dict[str, list[str]] = field(default_factory=dict)  # entry id -> reasons

    def flagged(self, reason_prefix: str) -> list[str]:
        return sorted(i for i, rs in self.flags.items() if any(r.startswith(reason_prefix) for r in rs))


def journal_entry_tests(entries: list[JournalEntry], period_end: date, weekend_days: tuple[int, ...],
                        approval_limit: Decimal | None = None, below_limit_pct: Decimal = Decimal("5"),
                        round_unit: Decimal = Decimal("1000"), period_end_days: int = 5,
                        rare_user_max_entries: int = 2) -> JETResult:
    """``weekend_days`` uses ``date.weekday()`` numbering (Monday=0 … Sunday=6)."""
    res = JETResult()

    def flag(e: JournalEntry, reason: str) -> None:
        res.flags.setdefault(e.id, []).append(reason)

    per_user = Counter(e.user for e in entries)
    seen: dict[tuple, str] = {}
    for e in entries:
        if e.posted.weekday() in weekend_days:
            flag(e, "weekend posting")
        if e.amount != 0 and abs(e.amount) % round_unit == 0:
            flag(e, f"round amount (multiple of {round_unit})")
        if approval_limit is not None:
            floor = approval_limit * (1 - below_limit_pct / 100)
            if floor <= abs(e.amount) < approval_limit:
                flag(e, f"just below approval limit {approval_limit}")
        if 0 <= (period_end - e.posted).days < period_end_days:
            flag(e, "period-end posting")
        if e.manual and per_user[e.user] <= rare_user_max_entries:
            flag(e, f"manual entry by infrequent user {e.user}")
        key = (e.posted, e.account, e.amount)
        if key in seen:
            flag(e, f"possible duplicate of {seen[key]}")
        else:
            seen[key] = e.id
    return res
