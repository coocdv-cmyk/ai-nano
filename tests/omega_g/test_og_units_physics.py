import pytest

from omega_g.physics_tasks import FAMILIES, generate, verify_answer
from omega_g.units import DimensionError, Quantity, check_formula, convert, evaluate, parse_unit


def test_derived_units_reduce_to_si_dimensions():
    assert parse_unit("N").dims == parse_unit("kg*m/s^2").dims == parse_unit("kg m s^-2").dims
    assert parse_unit("J").dims == parse_unit("N·m").dims == parse_unit("W*s").dims
    assert parse_unit("J/(kg*K)").dims == parse_unit("m^2/(s^2*K)").dims
    assert parse_unit("Hz").dims == parse_unit("1/s").dims
    assert parse_unit("ohm").dims == parse_unit("V/A").dims


def test_conversions_are_exact_where_factors_are_exact():
    assert convert(36, "km/h", "m/s") == pytest.approx(10.0)
    assert convert(1, "kWh", "J") == pytest.approx(3.6e6)
    assert convert(500, "mL", "L") == pytest.approx(0.5)
    assert convert(1, "atm", "kPa") == pytest.approx(101.325)


def test_incompatible_operations_raise():
    with pytest.raises(DimensionError):
        Quantity.of(1, "m") + Quantity.of(1, "s")
    with pytest.raises(DimensionError):
        Quantity.of(1, "m").to("kg")
    with pytest.raises(DimensionError):
        parse_unit("furlong")


def test_formula_checker_catches_dimensional_errors():
    assert check_formula("m*a", {"m": "kg", "a": "m/s^2"}, "N").ok
    assert check_formula("0.5*m*v^2", {"m": "kg", "v": "m/s"}, "J").ok
    assert check_formula("sqrt(2*g0*h)", {"h": "m"}, "m/s").ok
    bad = check_formula("d*t", {"d": "m", "t": "s"}, "m/s")
    assert not bad.ok and bad.error == "dimension mismatch"
    assert not check_formula("sin(x)", {"x": "m"}, "1").ok
    assert check_formula("sin(theta)", {"theta": "rad"}, "1").ok
    assert not check_formula("u + a", {"u": "m/s", "a": "m/s^2"}, "m/s").ok


def test_evaluate_with_constants():
    v = evaluate("sqrt(2*g0*h)", {"h": Quantity.of(20, "m")})
    assert v.to("m/s") == pytest.approx((2 * 9.80665 * 20) ** 0.5)


def test_physics_generator_is_deterministic_bilingual_and_self_verifying():
    a, b = generate(32, seed=7), generate(32, seed=7)
    assert [t.to_dict() for t in a] == [t.to_dict() for t in b]
    assert {t.family for t in a} == set(FAMILIES)
    assert {t.lang for t in a} == {"en", "ar"}
    for t in a:
        assert verify_answer(t, t.answer, t.answer_unit)
        assert not verify_answer(t, t.answer * 1.01, t.answer_unit)


def test_physics_verifier_accepts_equivalent_units_and_rejects_wrong_dimensions():
    t = next(x for x in generate(16, seed=1) if x.family == "kinetic_energy")
    assert verify_answer(t, t.answer * 1000, "J")
    assert not verify_answer(t, t.answer, "kW")
