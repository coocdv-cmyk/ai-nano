import math
from decimal import Decimal

import pytest

from omega_g.numbers import extract_numbers, normalize_digits
from omega_g.npv import NumberProvenanceVerifier
from omega_g.stats import (clopper_pearson, error_reduction, mcnemar_exact, sample_size_two_proportions, summarize,
                           wilson)


def test_clopper_pearson_matches_closed_forms_from_the_plan():
    lo, hi = clopper_pearson(6, 6)
    assert hi == 1.0 and lo == pytest.approx(0.025 ** (1 / 6), abs=1e-6)  # 0.5407
    lo, hi = clopper_pearson(0, 12)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 12), abs=1e-6)  # 0.2646


def test_clopper_pearson_interior_and_wilson_contain_the_rate():
    lo, hi = clopper_pearson(30, 100)
    assert lo < 0.30 < hi and lo == pytest.approx(0.2124, abs=2e-3) and hi == pytest.approx(0.3998, abs=2e-3)
    wlo, whi = wilson(30, 100)
    assert wlo < 0.30 < whi


def test_mcnemar_and_sample_size():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 * 0.5 ** 10)
    assert 380 <= sample_size_two_proportions(0.5, 0.6) <= 395


def test_error_reduction_is_the_honest_multiplier():
    assert error_reduction(60, 100, 96, 100) == pytest.approx(10.0)
    assert math.isinf(error_reduction(60, 100, 100, 100))
    assert summarize(6, 6)["ci_low"] == pytest.approx(0.5407, abs=1e-4)


def test_arabic_digits_and_separators_are_normalised():
    assert normalize_digits("١٢٣٫٥ و ۴۵٪") == "123.5 و 45%"
    vals = [t.value for t in extract_numbers("الإجمالي ١٬٢٣٤٫٥٠ جنيه و 15% ضريبة")]
    assert vals == [Decimal("1234.50"), Decimal("15")]


def test_extraction_skips_identifiers_dates_signs_and_list_markers():
    toks = extract_numbers("1. Use H2O and x2.\n2) total -5 and 10 - 3 on 2026-12-03, 1,234.5 or .75")
    vals = [t.value for t in toks]
    assert Decimal("2") not in vals[:1]
    assert vals == [Decimal("-5"), Decimal("10"), Decimal("3"), Decimal("2026"), Decimal("12"), Decimal("03"),
                    Decimal("1234.5"), Decimal(".75")]


def test_npv_accepts_sourced_rounded_and_percent_numbers():
    npv = NumberProvenanceVerifier()
    sources = ["net = 2450.00, rate = 0.14", "tool> 2793.0000000001"]
    res = npv.check("الإجمالي ٢٧٩٣ والضريبة 14% على 2,450.00", sources)
    assert res.ok, res.to_dict()
    assert res.total == 3


def test_npv_flags_numbers_without_provenance():
    res = NumberProvenanceVerifier().check("The total is 2795.50 EGP.", ["net 2450, rate 0.14", "tool> 2793.00"])
    assert not res.ok and [t.text for t in res.unsupported] == ["2795.50"]
    assert res.score == 0.0
    assert NumberProvenanceVerifier().check("no numbers here", []).score == 1.0
