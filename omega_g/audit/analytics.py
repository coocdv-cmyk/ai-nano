"""Financial analysis the model explains but never computes by hand: ratios, variances, materiality.

Every function returns numbers *and* the formula used, so the narrative can cite the tool output (``[T#]``) and the
grounding gate can check that each number in the report came from here.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Optional

from .statements import Statements


def _q(x: Decimal, places: int = 4) -> Decimal:
    return x.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Ratio:
    name: str
    value: Optional[Decimal]
    formula: str
    note: str = ""


def _div(name: str, num: Decimal, den: Decimal, formula: str, scale: Decimal = Decimal(1)) -> Ratio:
    if den == 0:
        return Ratio(name, None, formula, "denominator is zero")
    return Ratio(name, _q(num / den * scale), formula)


def ratios(fs: Statements, days: int = 365) -> dict[str, Ratio]:
    c, s, ln = fs.captions, fs.sections, fs.lines
    z = Decimal("0")
    ca, cl = s.get("current_assets", z), s.get("current_liabilities", z)
    inv, cash = c.get("inventories", z), c.get("cash_and_equivalents", z)
    rec, pay = c.get("trade_receivables", z), c.get("trade_payables", z)
    revenue, cos = s.get("revenue", z), s.get("cost_of_sales", z)
    debt = c.get("borrowings", z) + c.get("lease_liabilities", z)
    equity = s.get("equity", z) + ln.get("net_profit", z)
    assets = ln.get("total_assets", z)
    ebit = ln.get("operating_profit", z)
    d = Decimal(days)
    out = [
        _div("current_ratio", ca, cl, "current assets / current liabilities"),
        _div("quick_ratio", ca - inv, cl, "(current assets - inventories) / current liabilities"),
        _div("cash_ratio", cash, cl, "cash and equivalents / current liabilities"),
        _div("debt_to_equity", debt, equity, "(borrowings + lease liabilities) / equity incl. current profit"),
        _div("liabilities_to_assets", ln.get("total_liabilities", z), assets, "total liabilities / total assets"),
        _div("interest_cover", ebit, c.get("finance_costs", z), "operating profit / finance costs"),
        _div("gross_margin_pct", ln.get("gross_profit", z), revenue, "gross profit / revenue x 100", Decimal(100)),
        _div("operating_margin_pct", ebit, revenue, "operating profit / revenue x 100", Decimal(100)),
        _div("net_margin_pct", ln.get("net_profit", z), revenue, "net profit / revenue x 100", Decimal(100)),
        _div("return_on_assets_pct", ln.get("net_profit", z), assets, "net profit / total assets x 100", Decimal(100)),
        _div("return_on_equity_pct", ln.get("net_profit", z), equity, "net profit / equity x 100", Decimal(100)),
        _div("asset_turnover", revenue, assets, "revenue / total assets"),
        _div("receivable_days", rec, revenue, f"trade receivables / revenue x {days}", d),
        _div("payable_days", pay, cos, f"trade payables / cost of sales x {days}", d),
        _div("inventory_days", inv, cos, f"inventories / cost of sales x {days}", d),
    ]
    return {r.name: r for r in out}


@dataclass(frozen=True)
class Variance:
    item: str
    current: Decimal
    prior: Decimal
    change: Decimal
    change_pct: Optional[Decimal]
    flagged: bool


def variances(current: dict[str, Decimal], prior: dict[str, Decimal], pct_threshold: Decimal = Decimal("10"),
              abs_threshold: Decimal = Decimal("0")) -> list[Variance]:
    """Analytical procedures: flag items whose change exceeds both the % and the absolute threshold."""
    out = []
    for item in sorted(set(current) | set(prior)):
        cur, pri = current.get(item, Decimal("0")), prior.get(item, Decimal("0"))
        change = cur - pri
        pct = None if pri == 0 else _q(change / abs(pri) * 100, 2)
        flagged = abs(change) > abs_threshold and (pct is None or abs(pct) >= pct_threshold)
        out.append(Variance(item, cur, pri, change, pct, flagged and change != 0))
    return out


@dataclass(frozen=True)
class Materiality:
    benchmark: str
    benchmark_amount: Decimal
    percentage: Decimal
    overall: Decimal
    performance: Decimal
    clearly_trivial: Decimal


# Commonly cited practice ranges; the firm's methodology, not this table, decides the percentage used.
COMMON_RANGES = {"profit_before_tax": ("5", "10"), "revenue": ("0.5", "2"), "total_assets": ("1", "2"),
                 "equity": ("1", "5")}


def materiality(benchmark: str, amount: Decimal, percentage: Decimal, performance_pct: Decimal = Decimal("75"),
                trivial_pct: Decimal = Decimal("5"), places: int = 2) -> Materiality:
    if amount <= 0 or percentage <= 0:
        raise ValueError("benchmark amount and percentage must be positive")
    overall = _q(abs(amount) * percentage / 100, places)
    return Materiality(benchmark, amount, percentage, overall, _q(overall * performance_pct / 100, places),
                       _q(overall * trivial_pct / 100, places))
