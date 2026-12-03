"""Bilingual number extraction.

Normalises Arabic-Indic (٠-٩) and Eastern Arabic-Indic (۰-۹) digits, the Arabic decimal separator (٫), the
Arabic thousands separator (٬) and the Arabic percent sign (٪), then extracts every number with its span.
Values are exact ``Decimal`` objects so that money and measurements are never rounded by float conversion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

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
_LIST_MARKER_RE = re.compile(r"^\s*\d{1,3}[.)]\s")


def normalize_digits(text: str) -> str:
    """Map Arabic digits and separators to ASCII; every other character is preserved."""
    return text.translate(_DIGITS)


@dataclass(frozen=True)
class NumberToken:
    text: str
    value: Decimal
    is_percent: bool
    start: int
    end: int

    @property
    def decimals(self) -> int:
        """Digits after the decimal point as written (used to accept rounded restatements)."""
        exp = self.value.as_tuple().exponent
        return max(0, -exp) if isinstance(exp, int) else 0


def extract_numbers(text: str, ignore_list_markers: bool = True) -> list[NumberToken]:
    """All numbers in ``text`` in order of appearance.

    List markers at the start of a line ("1. ", "2) ") are skipped by default because they are layout, not data.
    """
    norm = normalize_digits(text)
    skip: set[int] = set()
    if ignore_list_markers:
        offset = 0
        for line in norm.splitlines(keepends=True):
            m = _LIST_MARKER_RE.match(line)
            if m:
                skip.add(offset + len(line) - len(line.lstrip()))
            offset += len(line)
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
        try:
            value = Decimal(raw)
        except InvalidOperation:
            continue
        out.append(NumberToken(text=m.group(0).strip(), value=value, is_percent=bool(m.group("pct")),
                               start=start, end=m.end()))
    return out
