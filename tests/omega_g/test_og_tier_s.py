from decimal import Decimal

from omega_g import bench_tier_s as B
from omega_g import ledger_tasks


def test_value_extracts_last_number_with_arabic_digits():
    assert B._value("الإجمالي ٢٨١٧٫٥٠") == Decimal("2817.50")
    assert B._value("no numbers here") is None


def test_run_ledger_scores_with_omega_verifier_and_reports_interval(monkeypatch):
    tasks = ledger_tasks.generate(2, seed=1, langs=("en",))
    answers = iter([t.answer for t in tasks])
    monkeypatch.setattr(B, "chat", lambda *a, **k: {"answer": next(answers), "wall_ms": 1.0, "usage": {}})
    rep = B.run_ledger("http://unused", 2, 1, langs=("en",))
    assert rep["n"] == 2 and rep["correct"] == 2
    assert rep["interval"]["rate"] == 1.0 and rep["interval"]["ci_low"] <= 1.0
    assert all(row["correct"] for row in rep["rows"])
