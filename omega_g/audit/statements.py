"""Trial balance + caption mapping → financial statements, with invariants that make errors loud.

Checks (all must pass before the model may describe the statements):
- the trial balance balances (Σ debit = Σ credit);
- every account is mapped to exactly one known caption (unmapped accounts are listed, never dropped);
- statement of financial position: assets = liabilities + equity + current-period profit (pre-closing TB);
- the totals of the statements reconcile to the trial balance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from ..ledger import money
from .classify import CAPTIONS

BS_SECTIONS = ("current_assets", "noncurrent_assets", "current_liabilities", "noncurrent_liabilities", "equity")


@dataclass(frozen=True)
class TBRow:
    code: str
    name: str
    debit: Decimal
    credit: Decimal

    @property
    def net_debit(self) -> Decimal:
        return self.debit - self.credit


def tb_row(code: str, name: str, debit=0, credit=0) -> TBRow:
    return TBRow(code, name, money(debit), money(credit))


@dataclass
class Statements:
    captions: dict[str, Decimal] = field(default_factory=dict)  # caption -> amount on its normal side
    sections: dict[str, Decimal] = field(default_factory=dict)
    lines: dict[str, Decimal] = field(default_factory=dict)  # subtotals: gross profit, PBT, net profit, totals
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def build(rows: list[TBRow], mapping: dict[str, str]) -> Statements:
    st = Statements()
    total_dr = sum((r.debit for r in rows), Decimal("0"))
    total_cr = sum((r.credit for r in rows), Decimal("0"))
    if total_dr != total_cr:
        st.problems.append(f"trial balance does not balance: debit {total_dr} != credit {total_cr}")
    codes = [r.code for r in rows]
    if len(codes) != len(set(codes)):
        st.problems.append("duplicate account codes in trial balance")
    for r in rows:
        cap = mapping.get(r.code)
        if cap is None:
            st.problems.append(f"unmapped account {r.code} {r.name!r}")
            continue
        if cap not in CAPTIONS:
            st.problems.append(f"account {r.code} mapped to unknown caption {cap!r}")
            continue
        normal = CAPTIONS[cap][2]
        amount = r.net_debit if normal == "D" else -r.net_debit
        st.captions[cap] = st.captions.get(cap, Decimal("0")) + amount
    for cap, amount in st.captions.items():
        section = CAPTIONS[cap][1]
        st.sections[section] = st.sections.get(section, Decimal("0")) + amount
    g = lambda k: st.sections.get(k, Decimal("0"))  # noqa: E731
    gross = g("revenue") - g("cost_of_sales")
    operating = gross - g("operating_expenses")
    pbt = operating - g("finance_costs") + g("other_income")
    net = pbt - g("tax")
    assets = g("current_assets") + g("noncurrent_assets")
    liabilities = g("current_liabilities") + g("noncurrent_liabilities")
    st.lines.update({"gross_profit": gross, "operating_profit": operating, "profit_before_tax": pbt,
                     "net_profit": net, "total_assets": assets, "total_liabilities": liabilities,
                     "total_equity_before_profit": g("equity")})
    if not any(p.startswith("unmapped") or "unknown caption" in p for p in st.problems):
        if assets != liabilities + g("equity") + net:
            st.problems.append(f"balance sheet does not balance: assets {assets} != liabilities {liabilities} + "
                               f"equity {g('equity')} + profit {net}")
    return st
