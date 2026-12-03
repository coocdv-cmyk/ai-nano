from datetime import date, timedelta
from decimal import Decimal

import pytest

from omega_g.audit.analytics import materiality, ratios, variances
from omega_g.audit.classify import CAPTIONS, ClassificationMemory, classify
from omega_g.audit.forensics import JournalEntry, benford, first_digit, journal_entry_tests
from omega_g.audit.statements import build, tb_row
from omega_g.jurisdictions import PACKS, ROLLOUT, STATUSES, fact, unverified, weekend_days


# ---- classification ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name,expected", [
    ("Cash at bank - Emirates NBD", "cash_and_equivalents"),
    ("النقدية بالبنوك", "cash_and_equivalents"),
    ("Accounts receivable - trade", "trade_receivables"),
    ("ذمم مدينة تجارية", "trade_receivables"),
    ("Accumulated depreciation - motor vehicles", "ppe"),
    ("مجمع إهلاك السيارات", "ppe"),
    ("Provision for end of service benefits", "end_of_service_benefits"),
    ("مكافأة نهاية الخدمة", "end_of_service_benefits"),
    ("Output VAT", "vat_payable"),
    ("ضريبة المدخلات", "vat_receivable"),
    ("Bank charges", "finance_costs"),
    ("Sales - local", "revenue"),
    ("رواتب وأجور", "employee_costs"),
])
def test_keyword_classification_en_ar(name, expected):
    c = classify(name)
    assert c.caption == expected and not c.abstained, c


def test_ambiguous_or_unknown_accounts_abstain():
    assert classify("Salaries payable").abstained  # payable vs salaries: send to model/auditor
    assert classify("Suspense account XYZ").abstained
    assert classify("حساب معلق").caption is None


def test_balance_side_check_lowers_confidence():
    normal = classify("Trade receivables", Decimal("1000"))
    odd = classify("Trade receivables or payables", Decimal("-1000"))
    assert normal.caption == "trade_receivables" and odd.caption != "trade_receivables"


def test_auditor_memory_teaches_immediately(tmp_path):
    mem = ClassificationMemory()
    assert classify("Salaries payable").abstained
    mem.add("Salaries payable", "accruals_other_payables")
    got = classify("Salaries payable - December", memory=mem)
    assert got.caption == "accruals_other_payables" and "memory" in got.reasons[0]
    mem.save(tmp_path / "mem.json")
    assert ClassificationMemory.load(tmp_path / "mem.json").entries == mem.entries
    with pytest.raises(ValueError):
        mem.add("x", "not_a_caption")


# ---- statements ----------------------------------------------------------------------------------------------------

def _tb():
    rows = [tb_row("1000", "Cash at bank", debit=120000), tb_row("1100", "Trade receivables", debit=80000),
            tb_row("1200", "Inventory", debit=50000), tb_row("1500", "Equipment", debit=100000),
            tb_row("1510", "Accumulated depreciation - equipment", credit=20000),
            tb_row("2000", "Trade payables", credit=60000), tb_row("2100", "Bank loan", credit=90000),
            tb_row("3000", "Share capital", credit=100000), tb_row("3100", "Retained earnings", credit=30000),
            tb_row("4000", "Sales", credit=400000), tb_row("5000", "Cost of sales", debit=250000),
            tb_row("6000", "Salaries", debit=60000), tb_row("6100", "Rent", debit=24000),
            tb_row("6200", "Depreciation expense", debit=10000), tb_row("7000", "Interest expense", debit=6000)]
    mapping = {"1000": "cash_and_equivalents", "1100": "trade_receivables", "1200": "inventories", "1500": "ppe",
               "1510": "ppe", "2000": "trade_payables", "2100": "borrowings", "3000": "share_capital",
               "3100": "retained_earnings", "4000": "revenue", "5000": "cost_of_sales", "6000": "employee_costs",
               "6100": "general_admin", "6200": "depreciation_amortisation", "7000": "finance_costs"}
    return rows, mapping


def test_statements_build_and_balance():
    rows, mapping = _tb()
    fs = build(rows, mapping)
    assert fs.ok, fs.problems
    assert fs.captions["ppe"] == Decimal("80000.00")
    assert fs.lines["gross_profit"] == Decimal("150000.00") and fs.lines["net_profit"] == Decimal("50000.00")
    assert fs.lines["total_assets"] == Decimal("330000.00")  # 120k + 80k + 50k + (100k - 20k)


def test_statement_invariants_catch_errors():
    rows, mapping = _tb()
    del mapping["7000"]
    assert any("unmapped" in p for p in build(rows, mapping).problems)
    rows2, mapping2 = _tb()
    rows2[0] = tb_row("1000", "Cash at bank", debit=120001)
    assert any("does not balance" in p for p in build(rows2, mapping2).problems)
    rows3, mapping3 = _tb()
    mapping3["5000"] = "inventories"  # misclassification shifts profit but keeps the TB balanced
    fs3 = build(rows3, mapping3)
    assert fs3.ok and fs3.lines["gross_profit"] == Decimal("400000.00")  # analytics must catch what invariants cannot


# ---- analytics -----------------------------------------------------------------------------------------------------

def test_ratios_variances_and_materiality():
    rows, mapping = _tb()
    r = ratios(build(rows, mapping))
    assert r["current_ratio"].value == Decimal("4.1667")  # 250000 / 60000
    assert r["gross_margin_pct"].value == Decimal("37.5000")
    assert r["interest_cover"].value == Decimal("9.3333")  # 56000 / 6000
    assert r["debt_to_equity"].value == Decimal("0.5000")  # 90000 / (130000 + 50000)
    assert "/" in r["receivable_days"].formula
    v = {x.item: x for x in variances({"revenue": Decimal(400000), "rent": Decimal(24000)},
                                      {"revenue": Decimal(380000), "rent": Decimal(12000)},
                                      pct_threshold=Decimal(10), abs_threshold=Decimal(5000))}
    assert v["rent"].flagged and v["rent"].change_pct == Decimal("100.00") and not v["revenue"].flagged
    m = materiality("profit_before_tax", Decimal("50000"), Decimal("5"))
    assert (m.overall, m.performance, m.clearly_trivial) == (Decimal("2500.00"), Decimal("1875.00"), Decimal("125.00"))


# ---- forensics -----------------------------------------------------------------------------------------------------

def test_benford_on_conforming_and_fabricated_data():
    assert first_digit(Decimal("0.0456")) == 4 and first_digit(Decimal("700")) == 7
    natural = [Decimal(format(1.07 ** k, ".6e")) for k in range(1, 1200)]  # geometric growth
    assert benford(natural).conformity in ("close conformity", "acceptable conformity")
    fabricated = [Decimal(500 + (k % 400)) for k in range(1000)]  # first digits 5-8 only
    assert benford(fabricated).conformity == "nonconformity"
    assert "fewer than 300" in benford(natural[:100]).warning


def test_journal_entry_tests_with_uae_weekend():
    pe = date(2026, 12, 31)
    sat = date(2026, 11, 14)
    assert sat.weekday() == 5
    entries = [JournalEntry("J1", sat, "6100", Decimal("7300.50"), "ali"),
               JournalEntry("J2", date(2026, 11, 10), "6100", Decimal("50000"), "ali"),
               JournalEntry("J3", date(2026, 11, 11), "4000", Decimal("98500"), "sara"),
               JournalEntry("J4", pe - timedelta(days=1), "4000", Decimal("1234.56"), "sara"),
               JournalEntry("J5", date(2026, 11, 10), "6100", Decimal("50000"), "ali"),
               JournalEntry("J6", date(2026, 11, 12), "5000", Decimal("777.77"), "temp_user")]
    for i in range(5):
        entries.append(JournalEntry(f"K{i}", date(2026, 11, 2 + i), "5000", Decimal("111.11"), "sara"))
    res = journal_entry_tests(entries, pe, weekend_days("AE"), approval_limit=Decimal("100000"))
    assert res.flagged("weekend") == ["J1"]
    assert set(res.flagged("round amount")) == {"J2", "J5"}
    assert res.flagged("just below") == ["J3"]
    assert res.flagged("period-end") == ["J4"]
    assert res.flagged("possible duplicate") == ["J5"]
    assert res.flagged("manual entry by infrequent user") == ["J6"]


# ---- jurisdictions -------------------------------------------------------------------------------------------------

def test_jurisdiction_packs_follow_the_rollout_and_track_verification():
    assert ROLLOUT == ("AE", "SA", "EG") and set(PACKS) == set(ROLLOUT)
    for pack in PACKS.values():
        for f in pack.values():
            assert f.status in STATUSES
            if f.status != "to_verify":
                assert f.source_url.startswith("https://") and f.retrieved
    assert fact("AE", "ct.rate").value == "9%" and fact("AE", "ct.rate").status == "verified_official"
    assert "vat.standard_rate" in unverified("AE")  # not confirmed yet: must be researched live
    assert weekend_days("AE") == (5, 6) and weekend_days("SA") == (4, 5)
    assert all(c in CAPTIONS for c in ("vat_payable", "corporate_tax_payable", "end_of_service_benefits"))
