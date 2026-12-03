from decimal import Decimal

import pytest

from omega_g import ledger as L
from omega_g.ledger_tasks import FAMILIES, generate, verify_answer


def _books() -> L.Ledger:
    led = L.Ledger()
    for name, kind in {"cash": "asset", "inventory": "asset", "payables": "liability", "capital": "equity",
                       "sales": "revenue", "rent": "expense"}.items():
        led.open(name, kind)
    return led


def test_balanced_books_pass_every_invariant():
    led = _books()
    led.post(L.entry("e1", "2026-01-01", "invest", [("cash", 50000, 0), ("capital", 0, 50000)]))
    led.post(L.entry("e2", "2026-01-02", "buy", [("inventory", 1200.50, 0), ("payables", 0, 1200.50)]))
    led.post(L.entry("e3", "2026-01-03", "sell", [("cash", 800, 0), ("sales", 0, 800)]))
    led.post(L.entry("e4", "2026-01-04", "rent", [("rent", 300, 0), ("cash", 0, 300)]))
    assert led.audit() == []
    tb = led.trial_balance()
    assert tb["total_debit"] == tb["total_credit"] == Decimal("52000.50")
    assert led.net_income() == Decimal("500.00")


def test_unbalanced_and_malformed_entries_are_refused():
    led = _books()
    with pytest.raises(L.LedgerError, match="unbalanced"):
        led.post(L.entry("bad", "2026-01-01", "x", [("cash", 100, 0), ("capital", 0, 99)]))
    with pytest.raises(L.LedgerError, match="exactly one"):
        led.post(L.entry("bad2", "2026-01-01", "x", [("cash", 100, 100), ("capital", 0, 0)]))
    with pytest.raises(L.LedgerError, match="unknown account"):
        led.post(L.entry("bad3", "2026-01-01", "x", [("bank", 1, 0), ("capital", 0, 1)]))


def test_tax_rounding_policy_is_half_up():
    assert L.tax_on_net("0.05", "0.1") == Decimal("0.01")  # 0.005 -> 0.01
    assert L.gross_from_net("2450.00", "0.14") == Decimal("2793.00")
    assert L.net_from_gross("2793.00", "0.14") == Decimal("2450.00")


def test_depreciation_schedules_sum_exactly():
    sl = L.straight_line(10000, 1000, 7)
    assert sum(sl) == Decimal("9000.00") and len(sl) == 7
    db = L.declining_balance(10000, 1000, 5, "0.4")
    assert sum(db) == Decimal("9000.00") and db[0] == Decimal("4000.00")


def test_reconciliation_difference_is_zero_when_books_agree():
    r = L.reconcile(book_balance="10155.00", bank_balance="10000.00", deposits_in_transit=["500"],
                    outstanding_checks=["300"], bank_charges=["25"], bank_interest=["70"])
    assert r["difference"] == Decimal("0.00") and r["adjusted_bank"] == Decimal("10200.00")


def test_ledger_generator_is_deterministic_and_self_consistent():
    a, b = generate(32, seed=3), generate(32, seed=3)
    assert [t.to_dict() for t in a] == [t.to_dict() for t in b]
    assert {t.family for t in a} == set(FAMILIES)
    assert {t.lang for t in a} == {"en", "ar"}
    for t in a:
        assert verify_answer(t, f"The answer is {t.answer}")
    assert not any("E+" in t.question for t in generate(64, seed=5))  # "40%", never "4E+1%"


def test_ledger_verifier_reads_arabic_digits_and_rejects_wrong_amounts():
    t = next(x for x in generate(8, seed=11) if x.answer_kind == "money")
    arabic = t.answer.translate(str.maketrans("0123456789.", "٠١٢٣٤٥٦٧٨٩٫"))
    assert verify_answer(t, f"الإجابة: {arabic}")
    wrong = str(Decimal(t.answer) + Decimal("0.01"))
    assert not verify_answer(t, wrong)
    audit = next(x for x in generate(16, seed=11) if x.answer_kind == "entry_id")
    assert verify_answer(audit, f"Entry {audit.answer} is unbalanced")
    assert not verify_answer(audit, "J1 and J2")
