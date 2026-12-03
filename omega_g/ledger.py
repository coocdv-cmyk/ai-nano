"""OMEGA-LEDGER: a deterministic double-entry accounting engine with checkable invariants (EXP-O-PLAN §5-I4).

The model never computes money in its head. It emits journal entries or calls these functions, and the engine both
computes and *audits*: every entry balances, the trial balance agrees, and the accounting equation holds. All
amounts are ``Decimal`` quantised to the currency precision with an explicit rounding policy.

Tax rates are always parameters. Nothing here encodes a jurisdiction's rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Iterable

ACCOUNT_TYPES = ("asset", "liability", "equity", "revenue", "expense")
DEBIT_NORMAL = {"asset", "expense"}


class LedgerError(ValueError):
    """An entry or a report violates an accounting invariant."""


def money(x, places: int = 2) -> Decimal:
    """Quantise to ``places`` decimals with ROUND_HALF_UP (the documented default policy)."""
    return Decimal(str(x)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Line:
    account: str
    debit: Decimal = Decimal("0")
    credit: Decimal = Decimal("0")


@dataclass(frozen=True)
class JournalEntry:
    id: str
    date: str
    memo: str
    lines: tuple[Line, ...]

    @property
    def total_debit(self) -> Decimal:
        return sum((ln.debit for ln in self.lines), Decimal("0"))

    @property
    def total_credit(self) -> Decimal:
        return sum((ln.credit for ln in self.lines), Decimal("0"))


def entry(id: str, date: str, memo: str, lines: Iterable[tuple[str, object, object]], places: int = 2) -> JournalEntry:
    """Build an entry from ``(account, debit, credit)`` triples."""
    return JournalEntry(id, date, memo, tuple(Line(a, money(d, places), money(c, places)) for a, d, c in lines))


def entry_violations(e: JournalEntry, accounts: dict[str, str] | None = None) -> list[str]:
    """Every invariant an entry breaks (empty list = valid)."""
    problems = []
    if len(e.lines) < 2:
        problems.append(f"{e.id}: an entry needs at least two lines")
    for ln in e.lines:
        if ln.debit < 0 or ln.credit < 0:
            problems.append(f"{e.id}: negative amount on {ln.account}")
        if (ln.debit > 0) == (ln.credit > 0):
            problems.append(f"{e.id}: line on {ln.account} must have exactly one of debit/credit")
        if accounts is not None and ln.account not in accounts:
            problems.append(f"{e.id}: unknown account {ln.account!r}")
    if e.total_debit != e.total_credit:
        problems.append(f"{e.id}: unbalanced (debit {e.total_debit} != credit {e.total_credit})")
    return problems


@dataclass
class Ledger:
    accounts: dict[str, str] = field(default_factory=dict)  # name -> type
    entries: list[JournalEntry] = field(default_factory=list)
    places: int = 2

    def open(self, name: str, kind: str) -> None:
        if kind not in ACCOUNT_TYPES:
            raise LedgerError(f"unknown account type {kind!r}")
        if name in self.accounts:
            raise LedgerError(f"account {name!r} already exists")
        self.accounts[name] = kind

    def post(self, e: JournalEntry) -> None:
        problems = entry_violations(e, self.accounts)
        if problems:
            raise LedgerError("; ".join(problems))
        self.entries.append(e)

    def balance(self, name: str) -> Decimal:
        """Balance on the account's normal side (positive = normal)."""
        dr = sum((ln.debit for e in self.entries for ln in e.lines if ln.account == name), Decimal("0"))
        cr = sum((ln.credit for e in self.entries for ln in e.lines if ln.account == name), Decimal("0"))
        return dr - cr if self.accounts[name] in DEBIT_NORMAL else cr - dr

    def trial_balance(self) -> dict:
        rows, total_dr, total_cr = {}, Decimal("0"), Decimal("0")
        for name, kind in self.accounts.items():
            b = self.balance(name)
            debit_side = (kind in DEBIT_NORMAL) == (b >= 0)
            amount = abs(b)
            rows[name] = {"debit": amount if debit_side else Decimal("0"),
                          "credit": Decimal("0") if debit_side else amount}
            total_dr += rows[name]["debit"]
            total_cr += rows[name]["credit"]
        return {"rows": rows, "total_debit": total_dr, "total_credit": total_cr}

    def totals_by_type(self) -> dict[str, Decimal]:
        out = {k: Decimal("0") for k in ACCOUNT_TYPES}
        for name, kind in self.accounts.items():
            out[kind] += self.balance(name)
        return out

    def net_income(self) -> Decimal:
        t = self.totals_by_type()
        return t["revenue"] - t["expense"]

    def audit(self) -> list[str]:
        """All invariant violations across the ledger (empty list = clean books)."""
        problems = [p for e in self.entries for p in entry_violations(e, self.accounts)]
        tb = self.trial_balance()
        if tb["total_debit"] != tb["total_credit"]:
            problems.append(f"trial balance off: {tb['total_debit']} != {tb['total_credit']}")
        t = self.totals_by_type()
        if t["asset"] != t["liability"] + t["equity"] + t["revenue"] - t["expense"]:
            problems.append("accounting equation violated: assets != liabilities + equity + net income")
        return problems


# ---- tax ---------------------------------------------------------------------------------------------------------

def tax_on_net(net, rate, places: int = 2) -> Decimal:
    """Tax amount on a net (tax-exclusive) amount; ``rate`` is a fraction such as ``0.14``."""
    return money(Decimal(str(net)) * Decimal(str(rate)), places)


def gross_from_net(net, rate, places: int = 2) -> Decimal:
    return money(Decimal(str(net)) + tax_on_net(net, rate, places), places)


def net_from_gross(gross, rate, places: int = 2) -> Decimal:
    return money(Decimal(str(gross)) / (Decimal(1) + Decimal(str(rate))), places)


# ---- depreciation ------------------------------------------------------------------------------------------------

def straight_line(cost, salvage, years: int, places: int = 2) -> list[Decimal]:
    """Annual charges; the final year absorbs rounding so the schedule sums to ``cost - salvage`` exactly."""
    cost, salvage = money(cost, places), money(salvage, places)
    if years <= 0 or salvage > cost:
        raise LedgerError("need years > 0 and salvage <= cost")
    base = cost - salvage
    each = money(base / years, places)
    sched = [each] * (years - 1)
    sched.append(base - sum(sched, Decimal("0")))
    return sched


def declining_balance(cost, salvage, years: int, rate, places: int = 2) -> list[Decimal]:
    """Declining-balance charges at ``rate``; the final year depreciates down to salvage exactly."""
    cost, salvage, rate = money(cost, places), money(salvage, places), Decimal(str(rate))
    if years <= 0 or salvage > cost or not (0 < rate < 1):
        raise LedgerError("need years > 0, salvage <= cost and 0 < rate < 1")
    book, sched = cost, []
    for year in range(1, years + 1):
        charge = book - salvage if year == years else min(money(book * rate, places), book - salvage)
        sched.append(charge)
        book -= charge
    return sched


# ---- bank reconciliation -----------------------------------------------------------------------------------------

def reconcile(book_balance, bank_balance, deposits_in_transit=(), outstanding_checks=(), bank_charges=(),
              bank_interest=(), places: int = 2) -> dict:
    """Adjusted book and bank balances; ``difference`` must be zero for reconciled books."""
    s = lambda xs: sum((money(x, places) for x in xs), Decimal("0"))  # noqa: E731
    adj_bank = money(bank_balance, places) + s(deposits_in_transit) - s(outstanding_checks)
    adj_book = money(book_balance, places) - s(bank_charges) + s(bank_interest)
    return {"adjusted_bank": adj_bank, "adjusted_book": adj_book, "difference": adj_bank - adj_book}
