"""Dimensional analysis and unit conversion — the physics verifier (EXP-O-PLAN §5-I14).

Three jobs, all exact where the unit factors are exact (``Fraction``):

1. ``parse_unit("J/(kg*K)")`` → a ``Unit`` with an SI scale factor and a 7-component dimension vector.
2. ``Quantity`` arithmetic that refuses to add metres to seconds and converts ``36 km/h`` to ``10 m/s``.
3. ``check_formula("m*a", {"m": "kg", "a": "m/s^2"}, "N")`` — a formula is dimensionally valid or it is wrong,
   before a single number is computed. Transcendental functions demand dimensionless arguments.

Offset scales (°C, °F) are not multiplicative units and are deliberately absent; convert with
``celsius_to_kelvin`` first. Zero dependencies.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

BASE = ("m", "kg", "s", "A", "K", "mol", "cd")
Dims = tuple  # tuple[Fraction, ...] of length 7
ZERO: Dims = tuple(Fraction(0) for _ in BASE)
Number = Union[int, float, Fraction]

# Graders parse model-written units and formulas. Without bounds, "m^999999999" makes Fraction exponentiation run
# for minutes (a reward-hacking denial of service). Capping each exponent is not enough — "((km^12)^12)^12" stays
# within it — so every Unit and Quantity *result* is bounded too: each dimension within ±MAX_EXPONENT with a small
# denominator, and the exact scale factor within MAX_FACTOR_BITS.
MAX_EXPONENT = 12
MAX_DENOMINATOR = 12
MAX_FACTOR_BITS = 4096
MAX_EXPR_CHARS = 2000


class DimensionError(ValueError):
    """Raised when an operation mixes incompatible dimensions or a unit cannot be parsed."""


def _dims(**powers: int) -> Dims:
    return tuple(Fraction(powers.get(b, 0)) for b in BASE)


def _f(x: str | int) -> Fraction:
    return Fraction(x)


def _check_dims(dims: Dims) -> None:
    for d in dims:
        if abs(d) > MAX_EXPONENT or d.denominator > MAX_DENOMINATOR:
            raise DimensionError(f"dimension exponent {d} outside the allowed range")


@dataclass(frozen=True)
class Unit:
    factor: Fraction  # SI value of one of this unit
    dims: Dims

    def __post_init__(self) -> None:
        _check_dims(self.dims)
        if max(self.factor.numerator.bit_length(), self.factor.denominator.bit_length()) > MAX_FACTOR_BITS:
            raise DimensionError("unit scale factor too large")

    def __mul__(self, other: "Unit") -> "Unit":
        return Unit(self.factor * other.factor, tuple(a + b for a, b in zip(self.dims, other.dims)))

    def __truediv__(self, other: "Unit") -> "Unit":
        return Unit(self.factor / other.factor, tuple(a - b for a, b in zip(self.dims, other.dims)))

    def __pow__(self, p: Number) -> "Unit":
        p = _bounded_exponent(p)
        if p.denominator == 1:
            factor = self.factor ** int(p)
        else:
            factor = Fraction(float(self.factor) ** float(p))
        return Unit(factor, tuple(a * p for a in self.dims))

    @property
    def dimensionless(self) -> bool:
        return self.dims == ZERO


def _bounded_exponent(p: Number) -> Fraction:
    p = Fraction(p)
    if abs(p) > MAX_EXPONENT or p.denominator > MAX_DENOMINATOR:
        raise DimensionError(f"exponent {p} outside the allowed range (|p| <= {MAX_EXPONENT}, "
                             f"denominator <= {MAX_DENOMINATOR})")
    return p


_M, _KG, _S, _A, _K = _dims(m=1), _dims(kg=1), _dims(s=1), _dims(A=1), _dims(K=1)


def _u(factor, dims: Dims) -> Unit:
    return Unit(Fraction(factor), dims)


def _build_registry() -> dict[str, Unit]:
    r: dict[str, Unit] = {}
    one = _u(1, ZERO)
    r.update({"1": one, "rad": one, "sr": one, "deg": _u(Fraction(math.pi) / 180, ZERO)})
    # base units
    r.update({"m": _u(1, _M), "kg": _u(1, _KG), "s": _u(1, _S), "A": _u(1, _A), "K": _u(1, _K),
              "mol": _u(1, _dims(mol=1)), "cd": _u(1, _dims(cd=1))})
    # length / mass / time / current
    for name, f in {"km": 1000, "cm": _f("1/100"), "mm": _f("1/1000"), "um": _f("1/1000000"),
                    "µm": _f("1/1000000"), "nm": _f("1/1000000000"), "in": _f("0.0254"), "ft": _f("0.3048"),
                    "mi": _f("1609.344")}.items():
        r[name] = _u(f, _M)
    for name, f in {"g": _f("1/1000"), "mg": _f("1/1000000"), "t": 1000}.items():
        r[name] = _u(f, _KG)
    for name, f in {"ms": _f("1/1000"), "min": 60, "h": 3600, "day": 86400}.items():
        r[name] = _u(f, _S)
    r["mA"] = _u(_f("1/1000"), _A)
    # derived SI
    N = r["kg"] * r["m"] / r["s"] ** 2
    J = N * r["m"]
    W = J / r["s"]
    Pa = N / r["m"] ** 2
    C = r["A"] * r["s"]
    V = W / r["A"]
    r.update({"N": N, "kN": _u(1000, N.dims), "J": J, "kJ": _u(1000, J.dims), "MJ": _u(10 ** 6, J.dims),
              "Wh": _u(3600, J.dims), "kWh": _u(3_600_000, J.dims), "eV": _u(_f("1.602176634e-19"), J.dims),
              "cal": _u(_f("4.184"), J.dims), "kcal": _u(4184, J.dims),
              "W": W, "kW": _u(1000, W.dims), "MW": _u(10 ** 6, W.dims),
              "Pa": Pa, "kPa": _u(1000, Pa.dims), "MPa": _u(10 ** 6, Pa.dims), "bar": _u(100_000, Pa.dims),
              "atm": _u(101_325, Pa.dims), "Hz": one / r["s"], "C": C, "V": V, "ohm": V / r["A"],
              "Ω": V / r["A"], "F": C / V, "T": _u(1, _dims(kg=1, s=-2, A=-1)),
              "L": _u(_f("1/1000"), _dims(m=3)), "mL": _u(_f("1/1000000"), _dims(m=3))})
    return r


UNITS: dict[str, Unit] = _build_registry()

_TOKEN = re.compile(r"\s*(?:(?P<num>-?\d+(?:/\d+)?)|(?P<name>[A-Za-zµΩ]+)|(?P<op>\*\*|[*·/^()]))")


def parse_unit(text: str) -> Unit:
    """Parse ``"kg*m/s^2"``, ``"J/(kg*K)"``, ``"m s^-1"`` (space = multiplication) or ``"1"``."""
    text = text.strip()
    if not text:
        return UNITS["1"]
    if len(text) > 200:
        raise DimensionError("unit expression too long")
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise DimensionError(f"cannot parse unit {text!r} at {text[pos:]!r}")
        kind = m.lastgroup
        tokens.append((kind, m.group(kind)))
        pos = m.end()
    tokens.append(("end", ""))
    i = 0

    def peek() -> tuple[str, str]:
        return tokens[i]

    def take() -> tuple[str, str]:
        nonlocal i
        tok = tokens[i]
        i += 1
        return tok

    def atom() -> Unit:
        kind, val = take()
        if kind == "op" and val == "(":
            u = expr()
            if take() != ("op", ")"):
                raise DimensionError(f"unbalanced parentheses in {text!r}")
            return u
        if kind == "num" and val == "1":
            return UNITS["1"]
        if kind == "name":
            if val in UNITS:
                return UNITS[val]
            raise DimensionError(f"unknown unit {val!r} in {text!r}")
        raise DimensionError(f"unexpected {val!r} in {text!r}")

    def power() -> Unit:
        u = atom()
        kind, val = peek()
        if kind == "op" and val in ("^", "**"):
            take()
            k2, v2 = take()
            if k2 != "num" or len(v2) > 8:
                raise DimensionError(f"exponent must be a short number in {text!r}")
            return u ** _bounded_exponent(Fraction(v2))
        return u

    def expr() -> Unit:
        u = power()
        while True:
            kind, val = peek()
            if kind == "op" and val in ("*", "·"):
                take()
                u = u * power()
            elif kind == "op" and val == "/":
                take()
                u = u / power()
            elif kind in ("name",) or (kind == "op" and val == "("):
                u = u * power()  # implicit multiplication: "N m", "m s^-1"
            else:
                return u

    result = expr()
    if peek()[0] != "end":
        raise DimensionError(f"trailing input in unit {text!r}")
    return result


def format_dims(dims: Dims) -> str:
    parts = []
    for b, p in zip(BASE, dims):
        if p == 0:
            continue
        parts.append(b if p == 1 else f"{b}^{p}")
    return "·".join(parts) if parts else "1"


@dataclass(frozen=True)
class Quantity:
    """A value stored in SI base units together with its dimensions."""

    si: float
    dims: Dims

    def __post_init__(self) -> None:
        _check_dims(self.dims)

    @classmethod
    def of(cls, value: Number, unit: str | Unit) -> "Quantity":
        u = parse_unit(unit) if isinstance(unit, str) else unit
        return cls(float(Fraction(value) * u.factor) if not isinstance(value, float) else value * float(u.factor),
                   u.dims)

    def to(self, unit: str | Unit) -> float:
        u = parse_unit(unit) if isinstance(unit, str) else unit
        if u.dims != self.dims:
            raise DimensionError(f"cannot convert {format_dims(self.dims)} to {format_dims(u.dims)}")
        return self.si / float(u.factor)

    def _same(self, other: "Quantity", op: str) -> None:
        if self.dims != other.dims:
            raise DimensionError(f"cannot {op} {format_dims(self.dims)} and {format_dims(other.dims)}")

    def __add__(self, other: "Quantity") -> "Quantity":
        other = _as_q(other)
        self._same(other, "add")
        return Quantity(self.si + other.si, self.dims)

    def __sub__(self, other: "Quantity") -> "Quantity":
        other = _as_q(other)
        self._same(other, "subtract")
        return Quantity(self.si - other.si, self.dims)

    def __mul__(self, other) -> "Quantity":
        other = _as_q(other)
        return Quantity(self.si * other.si, tuple(a + b for a, b in zip(self.dims, other.dims)))

    __rmul__ = __mul__

    def __truediv__(self, other) -> "Quantity":
        other = _as_q(other)
        return Quantity(self.si / other.si, tuple(a - b for a, b in zip(self.dims, other.dims)))

    def __rtruediv__(self, other) -> "Quantity":
        return _as_q(other) / self

    def __pow__(self, p: Number) -> "Quantity":
        p = Fraction(p).limit_denominator(MAX_DENOMINATOR)
        if self.dims != ZERO:
            p = _bounded_exponent(p)
        return Quantity(self.si ** float(p), tuple(a * p for a in self.dims))

    def __neg__(self) -> "Quantity":
        return Quantity(-self.si, self.dims)

    def isclose(self, other: "Quantity", rel_tol: float = 1e-9, abs_tol: float = 0.0) -> bool:
        return self.dims == other.dims and math.isclose(self.si, other.si, rel_tol=rel_tol, abs_tol=abs_tol)


def _as_q(x) -> Quantity:
    if isinstance(x, Quantity):
        return x
    return Quantity(float(x), ZERO)


def convert(value: Number, from_unit: str, to_unit: str) -> float:
    return Quantity.of(value, from_unit).to(to_unit)


def celsius_to_kelvin(c: Number) -> float:
    return float(c) + 273.15


CONSTANTS: dict[str, Quantity] = {
    "pi": Quantity(math.pi, ZERO),
    "g0": Quantity.of(Fraction("9.80665"), "m/s^2"),
    "c0": Quantity.of(299_792_458, "m/s"),
    "G": Quantity.of(Fraction("6.67430e-11"), "m^3/(kg*s^2)"),
    "h_planck": Quantity.of(Fraction("6.62607015e-34"), "J*s"),
    "k_B": Quantity.of(Fraction("1.380649e-23"), "J/K"),
    "N_A": Quantity.of(Fraction("6.02214076e23"), "1/mol"),
    "e_charge": Quantity.of(Fraction("1.602176634e-19"), "C"),
}

_DIMLESS_FUNCS = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin, "acos": math.acos,
                  "atan": math.atan, "exp": math.exp, "log": math.log, "ln": math.log, "log10": math.log10}


def evaluate(expr: str, env: dict[str, Quantity]) -> Quantity:
    """Evaluate a formula over quantities; raises ``DimensionError`` on any dimensional inconsistency.

    Numeric failures (overflow, domain errors, division by zero) are also reported as ``DimensionError`` so that a
    grader never crashes or hangs on model-written input.
    """
    if len(expr) > MAX_EXPR_CHARS:
        raise DimensionError("formula too long")
    tree = ast.parse(expr.replace("^", "**"), mode="eval")

    def ev(node: ast.AST) -> Quantity:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return Quantity(float(node.value), ZERO)
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in CONSTANTS:
                return CONSTANTS[node.id]
            raise DimensionError(f"unknown symbol {node.id!r}")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                exp = ev(node.right)
                if exp.dims != ZERO:
                    raise DimensionError("exponent must be dimensionless")
                return ev(node.left) ** Fraction(exp.si).limit_denominator(MAX_DENOMINATOR)
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 \
                and not node.keywords:
            name = node.func.id
            arg = ev(node.args[0])
            if name == "sqrt":
                return arg ** Fraction(1, 2)
            if name == "abs":
                return Quantity(abs(arg.si), arg.dims)
            if name in _DIMLESS_FUNCS:
                if arg.dims != ZERO:
                    raise DimensionError(f"{name}() needs a dimensionless argument, got {format_dims(arg.dims)}")
                return Quantity(_DIMLESS_FUNCS[name](arg.si), ZERO)
        raise DimensionError(f"unsupported expression: {ast.dump(node)[:80]}")

    try:
        return ev(tree)
    except (OverflowError, ValueError, ZeroDivisionError) as exc:
        if isinstance(exc, DimensionError):
            raise
        raise DimensionError(f"numeric error: {exc}") from exc


@dataclass(frozen=True)
class FormulaCheck:
    ok: bool
    got: str
    expected: str
    error: str = ""


def check_formula(expr: str, symbol_units: dict[str, str], expected_unit: str) -> FormulaCheck:
    """Is ``expr`` dimensionally valid and does it produce ``expected_unit``'s dimensions?"""
    expected = parse_unit(expected_unit)
    env = {name: Quantity.of(1, unit) for name, unit in symbol_units.items()}
    try:
        got = evaluate(expr, env)
    except DimensionError as exc:
        return FormulaCheck(False, "?", format_dims(expected.dims), str(exc))
    except (SyntaxError, ValueError, ZeroDivisionError) as exc:
        return FormulaCheck(False, "?", format_dims(expected.dims), f"invalid formula: {exc}")
    ok = got.dims == expected.dims
    return FormulaCheck(ok, format_dims(got.dims), format_dims(expected.dims),
                        "" if ok else "dimension mismatch")
