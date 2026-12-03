"""Sealed-seed OMEGA-LEDGER task generator (accounting and audit, EN/AR).

Every answer is computed by ``omega_g.ledger``; nothing is hand-typed. ``verify_answer`` reads the model's final
answer in either language (Arabic digits included) and compares exactly at currency precision.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation

from . import ledger as L
from .numbers import extract_numbers, normalize_digits

CURRENCIES = ("EGP", "USD", "SAR")


@dataclass(frozen=True)
class LedgerTask:
    id: str
    family: str
    lang: str
    question: str
    answer: str  # Decimal as string, or an entry id for audit tasks
    answer_kind: str  # "money" | "percent" | "entry_id"

    def to_dict(self) -> dict:
        return asdict(self)


def _amount(rng: random.Random, lo: int, hi: int) -> Decimal:
    return L.money(Decimal(rng.randint(lo * 100, hi * 100)) / 100)


def _pct(rate: Decimal) -> str:
    """``Decimal("0.4")`` -> ``"40"`` (never scientific notation such as ``4E+1``)."""
    return format((rate * 100).normalize(), "f")


def _vat_gross(rng, lang, cur):
    net, rate = _amount(rng, 100, 50_000), Decimal(rng.choice(["0.05", "0.1", "0.14", "0.15"]))
    ans = L.gross_from_net(net, rate)
    pct = _pct(rate)
    q = {"en": f"An invoice has a net amount of {net} {cur} before tax. The tax rate is {pct}%. "
               f"What is the gross amount including tax, rounded to 2 decimals?",
         "ar": f"فاتورة صافي قيمتها {net} {cur} قبل الضريبة، ونسبة الضريبة {pct}%. "
               f"ما إجمالي الفاتورة شاملاً الضريبة مقرباً لرقمين عشريين؟"}[lang]
    return q, str(ans), "money"


def _vat_extract(rng, lang, cur):
    gross, rate = _amount(rng, 100, 50_000), Decimal(rng.choice(["0.05", "0.1", "0.14", "0.15"]))
    ans = L.net_from_gross(gross, rate)
    pct = _pct(rate)
    q = {"en": f"A receipt shows {gross} {cur} including {pct}% tax. What is the net amount before tax, "
               f"rounded to 2 decimals?",
         "ar": f"إيصال بقيمة {gross} {cur} شاملة ضريبة {pct}%. ما القيمة الصافية قبل الضريبة مقربة "
               f"لرقمين عشريين؟"}[lang]
    return q, str(ans), "money"


def _sl_book_value(rng, lang, cur):
    cost = _amount(rng, 10_000, 500_000)
    salvage = L.money(cost * Decimal(rng.choice(["0", "0.05", "0.1", "0.2"])))
    years = rng.randint(3, 10)
    k = rng.randint(1, years)
    sched = L.straight_line(cost, salvage, years)
    ans = cost - sum(sched[:k], Decimal("0"))
    q = {"en": f"Equipment costs {cost} {cur}, has a salvage value of {salvage} {cur} and a useful life of {years} "
               f"years. Using straight-line depreciation, what is its book value at the end of year {k}?",
         "ar": f"معدات تكلفتها {cost} {cur} وقيمتها التخريدية {salvage} {cur} وعمرها الإنتاجي {years} سنوات. "
               f"باستخدام طريقة القسط الثابت، ما قيمتها الدفترية في نهاية السنة {k}؟"}[lang]
    return q, str(ans), "money"


def _db_charge(rng, lang, cur):
    cost = _amount(rng, 10_000, 300_000)
    salvage = L.money(cost * Decimal("0.1"))
    years, rate = rng.randint(3, 6), Decimal(rng.choice(["0.2", "0.25", "0.3", "0.4"]))
    k = rng.randint(1, years)
    ans = L.declining_balance(cost, salvage, years, rate)[k - 1]
    pct = _pct(rate)
    q = {"en": f"An asset costs {cost} {cur} with salvage value {salvage} {cur} over {years} years. Using the "
               f"declining-balance method at {pct}% per year (final year depreciates to salvage), "
               f"what is the depreciation charge in year {k}?",
         "ar": f"أصل تكلفته {cost} {cur} وقيمته التخريدية {salvage} {cur} على مدى {years} سنوات. باستخدام طريقة "
               f"القسط المتناقص بمعدل {pct}% سنوياً (السنة الأخيرة تُهلك حتى القيمة التخريدية)، "
               f"ما قسط الإهلاك في السنة {k}؟"}[lang]
    return q, str(ans), "money"


_TX = {
    "invest": ("cash", "capital", "The owner invested {a} {c} in cash.", "استثمر المالك {a} {c} نقداً."),
    "cash_sale": ("cash", "sales", "Goods were sold for {a} {c} in cash.", "بيعت بضاعة بمبلغ {a} {c} نقداً."),
    "credit_purchase": ("inventory", "payables", "Inventory was bought on credit for {a} {c}.",
                        "اشتُريت بضاعة بالأجل بمبلغ {a} {c}."),
    "pay_rent": ("rent", "cash", "Rent of {a} {c} was paid in cash.", "دُفع إيجار بمبلغ {a} {c} نقداً."),
    "pay_supplier": ("payables", "cash", "{a} {c} was paid to a supplier.", "سُدد للمورد مبلغ {a} {c}."),
}
_ACCOUNTS = {"cash": "asset", "inventory": "asset", "payables": "liability", "capital": "equity",
             "sales": "revenue", "rent": "expense"}


def _trial_balance(rng, lang, cur):
    led = L.Ledger()
    for name, kind in _ACCOUNTS.items():
        led.open(name, kind)
    kinds = ["invest"] + [rng.choice(list(_TX)) for _ in range(rng.randint(3, 6))]
    sentences = []
    for i, kind in enumerate(kinds):
        dr, cr, en, ar = _TX[kind]
        a = _amount(rng, 500, 20_000) if kind != "invest" else _amount(rng, 50_000, 100_000)
        led.post(L.entry(f"e{i}", "2026-01-01", kind, [(dr, a, 0), (cr, 0, a)]))
        sentences.append((ar if lang == "ar" else en).format(a=a, c=cur))
    tb = led.trial_balance()
    if led.audit():
        raise L.LedgerError("generator produced invalid books")
    joined = " ".join(sentences)
    q = {"en": f"A new business records these transactions: {joined} What is the total of the debit column of the "
               f"trial balance?",
         "ar": f"منشأة جديدة سجلت العمليات التالية: {joined} ما مجموع الجانب المدين في ميزان المراجعة؟"}[lang]
    return q, str(tb["total_debit"]), "money"


def _find_unbalanced(rng, lang, cur):
    n = rng.randint(4, 7)
    bad = rng.randrange(n)
    lines_txt = []
    for i in range(n):
        a = _amount(rng, 100, 9_000)
        b = a if i != bad else a + L.money(Decimal(rng.choice([1, 10, 100, 9, 90])))
        lines_txt.append(f"J{i + 1}: Dr {a} / Cr {b}")
    listing = "; ".join(lines_txt)
    q = {"en": f"Audit these journal entries ({cur}): {listing}. Which entry is unbalanced? Answer with its id.",
         "ar": f"راجع القيود التالية ({cur}): {listing}. أي قيد غير متوازن؟ اذكر رقمه."}[lang]
    return q, f"J{bad + 1}", "entry_id"


def _reconciliation(rng, lang, cur):
    bank = _amount(rng, 5_000, 80_000)
    dit, oc = _amount(rng, 100, 5_000), _amount(rng, 100, 5_000)
    charges, interest = _amount(rng, 5, 200), _amount(rng, 1, 150)
    adj = bank + dit - oc
    book = adj + charges - interest  # chosen so the books reconcile
    r = L.reconcile(book, bank, [dit], [oc], [charges], [interest])
    assert r["difference"] == 0
    q = {"en": f"Bank statement balance: {bank} {cur}. Cash book balance: {book} {cur}. Deposits in transit: {dit}. "
               f"Outstanding checks: {oc}. Bank charges not yet recorded: {charges}. Interest earned not yet "
               f"recorded: {interest}. What is the reconciled (adjusted) cash balance?",
         "ar": f"رصيد كشف البنك {bank} {cur}، ورصيد دفتر النقدية {book} {cur}. إيداعات في الطريق {dit}، وشيكات "
               f"معلقة {oc}، ومصاريف بنكية غير مسجلة {charges}، وفوائد دائنة غير مسجلة {interest}. ما رصيد النقدية "
               f"المعدل بعد التسوية؟"}[lang]
    return q, str(r["adjusted_bank"]), "money"


def _gross_margin(rng, lang, cur):
    revenue = _amount(rng, 10_000, 900_000)
    cogs = L.money(revenue * Decimal(rng.randint(30, 85)) / 100 + Decimal(rng.randint(0, 99)) / 100)
    ans = L.money((revenue - cogs) / revenue * 100)
    q = {"en": f"Revenue is {revenue} {cur} and cost of goods sold is {cogs} {cur}. What is the gross margin "
               f"percentage, rounded to 2 decimals?",
         "ar": f"الإيرادات {revenue} {cur} وتكلفة البضاعة المباعة {cogs} {cur}. ما نسبة مجمل الربح مقربة لرقمين "
               f"عشريين؟"}[lang]
    return q, str(ans), "percent"


_FAMILIES = {"vat_gross": _vat_gross, "vat_extract": _vat_extract, "sl_book_value": _sl_book_value,
             "db_charge": _db_charge, "trial_balance": _trial_balance, "find_unbalanced": _find_unbalanced,
             "reconciliation": _reconciliation, "gross_margin": _gross_margin}
FAMILIES = tuple(_FAMILIES)


def generate(n: int, seed: int, langs: tuple[str, ...] = ("en", "ar")) -> list[LedgerTask]:
    rng = random.Random(f"omega-ledger-v1:{seed}")
    out = []
    for i in range(n):
        family = FAMILIES[i % len(FAMILIES)]
        lang = langs[(i // len(FAMILIES)) % len(langs)]
        cur = rng.choice(CURRENCIES)
        q, ans, kind = _FAMILIES[family](rng, lang, cur)
        out.append(LedgerTask(f"ledger-v1-{seed}-{i:05d}", family, lang, q, ans, kind))
    return out


def verify_answer(task: LedgerTask, final_answer: str) -> bool:
    """Exact check of the model's final answer text (EN or AR, Arabic digits allowed)."""
    if task.answer_kind == "entry_id":
        norm = normalize_digits(final_answer).upper().replace(" ", "")
        return task.answer.upper() in norm and sum(f"J{k}" in norm for k in range(1, 10)) == 1
    nums = extract_numbers(final_answer)
    if not nums or not nums[-1].valid:
        return False
    try:
        return L.money(nums[-1].value) == Decimal(task.answer)
    except (InvalidOperation, ValueError, OverflowError):
        return False  # malformed model output is a wrong answer, never a grader crash
