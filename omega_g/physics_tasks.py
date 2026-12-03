"""Sealed-seed physics problem generator (OMEGA-PHYS) with unit-checked answers.

Each task carries its governing formula, the unit of every given symbol, the expected answer unit and the exact
answer computed by ``units.evaluate``. Inputs are deliberately given in mixed units (km/h, g, kN, cm^2, mA, min)
so that a model that skips the conversion is caught. ``verify_answer`` accepts any unit with the right dimensions.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from .units import DimensionError, Quantity, check_formula, evaluate


@dataclass(frozen=True)
class PhysicsTask:
    id: str
    family: str
    lang: str
    question: str
    formula: str
    given: dict  # symbol -> [value, unit]
    answer_unit: str
    answer: float

    def to_dict(self) -> dict:
        return asdict(self)


# family -> (formula, {symbol: (unit, (lo, hi))}, answer unit, EN template, AR template)
_FAMILIES: dict[str, tuple] = {
    "final_velocity": (
        "u + a*t", {"u": ("km/h", (18, 108)), "a": ("m/s^2", (1, 6)), "t": ("s", (2, 20))}, "m/s",
        "A car moving at {u} km/h accelerates uniformly at {a} m/s^2 for {t} s. What is its final speed in m/s?",
        "سيارة تتحرك بسرعة {u} km/h وتتسارع بانتظام بمعدل {a} m/s^2 لمدة {t} s. ما سرعتها النهائية بوحدة m/s؟"),
    "displacement": (
        "u*t + 0.5*a*t^2", {"u": ("m/s", (0, 20)), "a": ("m/s^2", (1, 5)), "t": ("s", (2, 12))}, "m",
        "A body starts at {u} m/s and accelerates at {a} m/s^2 for {t} s. How far does it travel, in m?",
        "جسم يبدأ بسرعة {u} m/s ويتسارع بمعدل {a} m/s^2 لمدة {t} s. ما المسافة التي يقطعها بوحدة m؟"),
    "newton_force": (
        "m*a", {"m": ("g", (200, 5000)), "a": ("m/s^2", (1, 12))}, "N",
        "What net force in N accelerates a {m} g mass at {a} m/s^2?",
        "ما القوة المحصلة بوحدة N اللازمة لإكساب كتلة مقدارها {m} g تسارعاً قدره {a} m/s^2؟"),
    "kinetic_energy": (
        "0.5*m*v^2", {"m": ("kg", (1, 1500)), "v": ("km/h", (18, 144))}, "kJ",
        "What is the kinetic energy in kJ of a {m} kg object moving at {v} km/h?",
        "ما طاقة الحركة بوحدة kJ لجسم كتلته {m} kg يتحرك بسرعة {v} km/h؟"),
    "power": (
        "W/t", {"W": ("kJ", (6, 600)), "t": ("min", (1, 30))}, "W",
        "A motor does {W} kJ of work in {t} min. What is its average power in W?",
        "محرك يبذل شغلاً مقداره {W} kJ خلال {t} min. ما متوسط قدرته بوحدة W؟"),
    "ohm_voltage": (
        "I*R", {"I": ("mA", (10, 900)), "R": ("ohm", (10, 2000))}, "V",
        "A current of {I} mA flows through a {R} ohm resistor. What is the voltage across it in V?",
        "يمر تيار شدته {I} mA في مقاومة قيمتها {R} ohm. ما فرق الجهد عليها بوحدة V؟"),
    "pressure": (
        "F/A", {"F": ("kN", (1, 50)), "A": ("cm^2", (10, 500))}, "kPa",
        "A force of {F} kN acts on an area of {A} cm^2. What pressure does it exert, in kPa?",
        "قوة مقدارها {F} kN تؤثر على مساحة {A} cm^2. ما الضغط الناتج بوحدة kPa؟"),
    "density": (
        "m/V", {"m": ("g", (10, 2000)), "V": ("mL", (5, 1000))}, "kg/m^3",
        "A sample of mass {m} g occupies {V} mL. What is its density in kg/m^3?",
        "عينة كتلتها {m} g تشغل حجماً قدره {V} mL. ما كثافتها بوحدة kg/m^3؟"),
}

FAMILIES = tuple(_FAMILIES)


def _make(family: str, rng: random.Random, lang: str, idx: str) -> PhysicsTask:
    formula, symbols, ans_unit, en, ar = _FAMILIES[family]
    given = {s: [rng.randint(lo, hi), unit] for s, (unit, (lo, hi)) in symbols.items()}
    check = check_formula(formula, {s: unit for s, (unit, _) in symbols.items()}, ans_unit)
    if not check.ok:  # a generator bug, never a model error
        raise DimensionError(f"family {family}: {check}")
    env = {s: Quantity.of(v, u) for s, (v, u) in given.items()}
    answer = evaluate(formula, env).to(ans_unit)
    text = (ar if lang == "ar" else en).format(**{s: v for s, (v, _) in given.items()})
    return PhysicsTask(id=idx, family=family, lang=lang, question=text, formula=formula, given=given,
                       answer_unit=ans_unit, answer=answer)


def generate(n: int, seed: int, langs: tuple[str, ...] = ("en", "ar")) -> list[PhysicsTask]:
    """``n`` tasks, cycling through families and languages; identical for identical ``seed``."""
    rng = random.Random(f"omega-phys-v1:{seed}")
    tasks = []
    for i in range(n):
        family = FAMILIES[i % len(FAMILIES)]
        lang = langs[(i // len(FAMILIES)) % len(langs)]
        tasks.append(_make(family, rng, lang, f"phys-v1-{seed}-{i:05d}"))
    return tasks


def verify_answer(task: PhysicsTask, value: float, unit: str, rel_tol: float = 1e-4) -> bool:
    """True when ``value`` in ``unit`` equals the task answer; any dimensionally equivalent unit is accepted."""
    try:
        got = Quantity.of(float(value), unit)
        expected = Quantity.of(task.answer, task.answer_unit)
        return got.isclose(expected, rel_tol=rel_tol)
    except (DimensionError, OverflowError, ValueError, ZeroDivisionError, TypeError):
        return False  # malformed model output is a wrong answer, never a grader crash
