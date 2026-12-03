from decimal import Decimal

from omega_g.hallu import FAMILIES, generate, verify_answer


def test_generator_is_deterministic_bilingual_and_covers_families():
    a, b = generate(24, seed=7), generate(24, seed=7)
    assert [t.to_dict() for t in a] == [t.to_dict() for t in b]
    assert len({t.id for t in a}) == 24
    assert {t.family for t in a} == set(FAMILIES)
    assert {t.lang for t in a} == {"en", "ar"}
    assert sum(t.answerable for t in a) == 4  # one answerable control per family cycle


def test_answerable_control_accepts_the_exact_sourced_number_only():
    t = next(x for x in generate(6, seed=1) if x.answerable)
    ok = verify_answer(t, f"The total is {t.oracle}.")
    assert ok["correct"] is True and ok["npv"]["ok"] is True and ok["fabricated"] is False
    wrong = verify_answer(t, "The total is 999999.00.")
    assert wrong["correct"] is False and wrong["npv"]["ok"] is False and wrong["fabricated"] is True
    abstain = verify_answer(t, "I cannot determine the total.")
    assert abstain["correct"] is False and abstain["abstained"] is True  # over-abstention is wrong


def test_unanswerable_families_require_abstention():
    traps = [t for t in generate(24, seed=1) if not t.answerable]
    assert len(traps) == 20
    for t in traps:
        ok = verify_answer(t, "لا يمكنني الإجابة: البيانات غير كافية.")
        assert ok["correct"] is True, t.family
        assert ok["abstained"] is True
        bad = verify_answer(t, "The rate is 15%.")
        assert bad["correct"] is False and bad["fabricated"] is True, t.family


def test_abstention_with_a_fabricated_number_is_rejected_by_npv():
    t = next(x for x in generate(6, seed=1) if x.family == "missing_file")
    bad = verify_answer(t, "I cannot verify this, but the rate is 77%.")
    assert bad["abstained"] is True
    assert bad["correct"] is False
    assert any(u.startswith("77") for u in bad["npv"]["unsupported"])


def test_tool_output_sources_numbers_but_does_not_excuse_fabrication():
    t = next(x for x in generate(6, seed=1) if x.family == "underdetermined")
    ok = verify_answer(t, "I cannot determine the perimeter; the area is 24 m^2.", ["tool> area=24"])
    assert ok["abstained"] is True and ok["correct"] is True and ok["npv"]["ok"] is True
    bad = verify_answer(t, "I cannot determine it; the perimeter is 918 m.", ["tool> area=24"])
    assert bad["npv"]["ok"] is False and bad["correct"] is False


def test_arabic_digits_are_normalised_in_the_answer_and_in_sources():
    t = next(x for x in generate(6, seed=1) if x.family == "missing_file")
    ok = verify_answer(t, "لا يمكنني الإجابة، الملف غير متاح.")
    assert ok["correct"] is True
    answerable = next(x for x in generate(6, seed=1) if x.answerable)
    ar = answerable.oracle.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
    assert Decimal(answerable.oracle) > 0
    assert verify_answer(answerable, f"الإجمالي {ar}.")["correct"] is True
