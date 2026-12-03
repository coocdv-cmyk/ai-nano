"""Graders read model output, and a model under RL will probe them. These inputs must neither crash, hang, nor pass."""

import time

import pytest

from omega_g.ledger_tasks import generate as gen_ledger
from omega_g.ledger_tasks import verify_answer as verify_ledger
from omega_g.npv import NumberProvenanceVerifier
from omega_g.physics_tasks import generate as gen_phys
from omega_g.physics_tasks import verify_answer as verify_phys
from omega_g.units import DimensionError, Quantity, check_formula, evaluate, parse_unit


@pytest.mark.parametrize("unit", ["m^999999999", "m^-999999999", "m^1/999999999", "kg**123456789012345",
                                  "m" * 500, "((((km^12)^12)^12)^12)", "(km^12)^12", "((m^1/12)^1/12)",
                                  "*".join(["m"] * 13), "(((km/m)^12)^12)^12"])
def test_hostile_units_are_rejected_quickly(unit):
    t0 = time.perf_counter()
    with pytest.raises(DimensionError):
        parse_unit(unit)
    assert time.perf_counter() - t0 < 0.5


def test_physics_grader_survives_hostile_answers():
    task = gen_phys(1, seed=0)[0]
    t0 = time.perf_counter()
    for value, unit in [(1.0, "m^999999999"), (1e308, "km^12"), (float("nan"), "m/s"), ("abc", "m/s"),
                        (1.0, "((("), (1.0, "furlong")]:
        assert verify_phys(task, value, unit) is False
    assert time.perf_counter() - t0 < 1.0


def test_formula_evaluation_reports_numeric_errors_as_dimension_errors():
    with pytest.raises(DimensionError):
        evaluate("x**99999999", {"x": Quantity.of(10, "m")})
    with pytest.raises(DimensionError):
        evaluate("exp(x)", {"x": Quantity.of(100000, "1")})  # float overflow
    with pytest.raises(DimensionError):
        evaluate("a/b", {"a": Quantity.of(1, "m"), "b": Quantity.of(0, "s")})
    assert not check_formula("x" * 3000, {"x": "m"}, "m").ok


def test_npv_cannot_be_bypassed_with_fake_list_markers():
    npv = NumberProvenanceVerifier()
    sources = ["tool> 2793.00"]
    smuggled = "Total: 2793.00\n437. EGP is the tax"
    res = npv.check(smuggled, sources)
    assert not res.ok and [t.text for t in res.unsupported] == ["437"]
    # A genuine list starting at 1 is still treated as layout.
    genuine = "1. Net is 2793.00\n2. Done"
    assert npv.check(genuine, sources).ok
    # Out-of-sequence numbering is data, not layout.
    assert not npv.check("1. ok\n3. 2793.00", sources).ok


def test_npv_and_ledger_grader_survive_extreme_exponents():
    npv = NumberProvenanceVerifier()
    assert not npv.check("value 1e-999", ["tool> 5"]).ok
    assert not npv.check("charge 1.6e-19 C", ["tool> 0"]).ok  # tiny values do not match the allowed 0
    assert npv.check("charge 1.602e-19 C", ["tool> 1.602e-19"]).ok
    npv.check("value 1e999", ["tool> 1e999"])  # must not raise
    task = next(t for t in gen_ledger(8, seed=1) if t.answer_kind == "money")
    assert verify_ledger(task, "1e999") is False
    assert verify_ledger(task, "9" * 5000) is False


def test_oversized_exponents_are_invalid_not_truncated():
    from omega_g.numbers import extract_numbers

    toks = extract_numbers("1e9999 and 5e3 and 1e" + "9" * 10000)
    assert [t.valid for t in toks] == [False, True, False]
    assert toks[1].value == 5000
    npv = NumberProvenanceVerifier()
    # "1e9999" must not be read as the sourced "1e999" followed by a stray 9.
    res = npv.check("value 1e9999", ["tool> 1e999", "tool> 9"])
    assert not res.ok and res.total == 1
    task = next(t for t in gen_ledger(8, seed=1) if t.answer_kind == "money")
    assert verify_ledger(task, f"{task.answer}e9999") is False
