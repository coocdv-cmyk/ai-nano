"""Bilingual number extraction.

Normalises Arabic-Indic (٠-٩) and Eastern Arabic-Indic (۰-۹) digits, the Arabic decimal separator (٫), the
Arabic thousands separator (٬) and the Arabic percent sign (٪), then extracts every number with its span.
Values are exact ``Decimal`` objects so that money and measurements are never rounded by float conversion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Optional

_DIGITS = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_DIGITS.update({ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")})
_DIGITS.update({ord("٫"): ".", ord("٬"): ",", ord("٪"): "%", ord("−"): "-"})

# A number may not start inside a word ("x2", "H2O", "عدد2") and a sign only counts after a non-word char.
_NUMBER_RE = re.compile(
    r"(?<![\w.])"
    r"(?P<sign>[-+])?"
    r"(?P<int>\d{1,3}(?:,\d{3})+(?!\d)|\d+)?"
    r"(?P<frac>\.\d+)?"
    r"(?P<exp>[eE][-+]?\d+)?"
    r"(?P<pct>\s?%)?"
)
# Exponents are read in full and then range-checked: truncating "1e9999" to "1e999" would make the grader read a
# different number than the model wrote (a parser differential a policy under RL could exploit).
MAX_ABS_EXPONENT = 300
_LIST_MARKER_RE = re.compile(r"^\s*(\d{1,3})[.)]\s+\S")


def normalize_digits(text: str) -> str:
    """Map Arabic digits and separators to ASCII; every other character is preserved."""
    return text.translate(_DIGITS)


@dataclass(frozen=True)
class NumberToken:
    text: str
    value: Optional[Decimal]  # None when the token is out of the supported range (``valid`` is False)
    is_percent: bool
    start: int
    end: int

    @property
    def valid(self) -> bool:
        return self.value is not None

    @property
    def decimals(self) -> int:
        """Digits after the decimal point as written (used to accept rounded restatements)."""
        if self.value is None:
            return 0
        exp = self.value.as_tuple().exponent
        return max(0, -exp) if isinstance(exp, int) else 0


def _list_marker_offsets(norm: str) -> set[int]:
    """Offsets of genuine list markers only: a run of lines numbered 1, 2, 3, ... in order, each with content.

    A grader must not let a model hide a number by putting it at the start of a line ("437. EGP is the tax"), so a
    leading number counts as layout only when it belongs to a well-formed sequence starting at 1.
    """
    skip: set[int] = set()
    expected, offset = 1, 0
    for line in norm.splitlines(keepends=True):
        m = _LIST_MARKER_RE.match(line)
        if m and int(m.group(1)) == expected:
            skip.add(offset + m.start(1))
            expected += 1
        elif m and int(m.group(1)) == 1:
            skip.add(offset + m.start(1))  # a new list restarts at 1
            expected = 2
        offset += len(line)
    return skip


def extract_numbers(text: str, ignore_list_markers: bool = True) -> list[NumberToken]:
    """All numbers in ``text`` in order of appearance.

    With ``ignore_list_markers`` the markers of a well-formed numbered list ("1. ", "2) ", ... in sequence) are
    skipped because they are layout, not data. Exponents are limited to three digits so that a grader never builds
    a ``Decimal`` it cannot quantise.

    A token whose exponent is outside ±``MAX_ABS_EXPONENT`` is still returned, with ``value=None``: consumers must
    treat it as unsupported / wrong, never skip it and never read a truncated value.
    """
    norm = normalize_digits(text)
    skip = _list_marker_offsets(norm) if ignore_list_markers else set()
    out: list[NumberToken] = []
    for m in _NUMBER_RE.finditer(norm):
        if not (m.group("int") or m.group("frac")):
            continue
        start = m.start("int") if m.group("int") else m.start("frac")
        if m.group("sign"):
            start = m.start("sign")
        if start in skip or (m.group("int") and m.start("int") in skip):
            continue
        raw = (m.group("sign") or "") + (m.group("int") or "0").replace(",", "") + (m.group("frac") or "") \
            + (m.group("exp") or "")
        exp_digits = (m.group("exp") or "e0")[1:].lstrip("+-").lstrip("0") or "0"
        # Length check first: int() refuses strings of thousands of digits (Python >= 3.10.7).
        if len(exp_digits) > 4 or int(exp_digits) > MAX_ABS_EXPONENT:
            value: Optional[Decimal] = None
        else:
            try:
                value = Decimal(raw)
            except InvalidOperation:
                value = None
        out.append(NumberToken(text=m.group(0).strip(), value=value, is_percent=bool(m.group("pct")),
                               start=start, end=m.end()))
    return out
